// SDK policy client. The existing control owner retains all hardware I/O,
// balancing, mode selection, stop and return responsibilities.
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <poll.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#include <kpl/humanoid_sharedmemory/SharedMemoryDataType.hpp>
#pragma pack()

namespace k2_policy {
static_assert(sizeof(AllMotorsCmdData)==708 && sizeof(AllMotorsStateData)==568 &&
              sizeof(ImuData)==36 && __BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__);
struct Receipt {
  int64_t index;
  uint64_t accepted_ns;
  AllMotorsCmdData applied;
};
struct Sample {
  uint64_t joints_ns,imu_ns;
  AllMotorsStateData joints;
  ImuData imu;
};
struct Proposal {
  int64_t index;
  uint64_t expires_ns;
  AllMotorsCmdData target;
};
enum class Status { Observing, Proposed, Returned, Fault };
struct Result {
  Status status;
  std::optional<Proposal> proposal;
};
inline uint64_t monotonic_ns(){
  timespec ts{};
  if(clock_gettime(CLOCK_MONOTONIC,&ts)) return 0;
  return uint64_t(ts.tv_sec)*1000000000ULL+uint64_t(ts.tv_nsec);
}

// Takes ownership of a private SOCK_SEQPACKET fd connected to mode9_worker.
// No command is available on errors, before handover or at end of motion.
class Client {
  int fd_;
  uint64_t seq_=0;
  bool ready_=false;
  static constexpr uint64_t budget=14000000;
  template<class T> static T get(const uint8_t* p){
    T x{};
    std::memcpy(&x,p,sizeof(T));
    return x;
  }
  Result finish(Status s){
    stop();
    return {s,std::nullopt};
  }
public:
  explicit Client(int fd):fd_(fd){}
  Client(const Client&)=delete;
  Client& operator=(const Client&)=delete;
  ~Client(){stop();}
  void stop(){
    if(fd_>=0){shutdown(fd_,SHUT_RDWR);close(fd_);fd_=-1;}
    ready_=false;
  }
  bool ready(){
    if(fd_<0 || ready_) return ready_;
    pollfd src{fd_,POLLIN,0};
    std::array<uint8_t,36> msg{};
    ready_=poll(&src,1,25000)==1 && (src.revents&POLLIN) &&
      recv(fd_,msg.data(),msg.size(),MSG_DONTWAIT|MSG_TRUNC)==36 &&
      std::memcmp(msg.data(),"RDY1",4)==0;
    if(!ready_) stop();
    return ready_;
  }
  Result step(const Sample& s,const Receipt& a){
    const uint64_t ts=s.joints_ns<s.imu_ns?s.joints_ns:s.imu_ns;
    uint64_t now=monotonic_ns();
    if(!ready_ || !ts || !now || s.joints_ns>now || s.imu_ns>now ||
       now-ts>=budget || a.index!=(seq_<25?-1:static_cast<int64_t>(seq_)-25))
      return finish(Status::Fault);
    std::array<uint8_t,1356> msg{};
    std::memcpy(msg.data(),"K2H1",4);
    std::memcpy(msg.data()+4,&seq_,8);
    std::memcpy(msg.data()+12,&a.index,8);
    std::memcpy(msg.data()+20,&a.accepted_ns,8);
    std::memcpy(msg.data()+28,&s.joints_ns,8);
    std::memcpy(msg.data()+36,&s.imu_ns,8);
    std::memcpy(msg.data()+44,&a.applied,708);
    std::memcpy(msg.data()+752,&s.joints,568);
    std::memcpy(msg.data()+1320,&s.imu,36);
    if(send(fd_,msg.data(),msg.size(),MSG_DONTWAIT|MSG_NOSIGNAL)!=ssize_t(msg.size()))
      return finish(Status::Fault);
    now=monotonic_ns();
    if(!now || now>=ts+budget) return finish(Status::Fault);
    timespec wait{0,static_cast<long>(ts+budget-now)};
    pollfd src{fd_,POLLIN,0};
    if(ppoll(&src,1,&wait,nullptr)!=1 || !(src.revents&POLLIN)) return finish(Status::Fault);
    const auto n=recv(fd_,msg.data(),msg.size(),MSG_DONTWAIT|MSG_TRUNC);
    const uint8_t* data=msg.data();
    now=monotonic_ns();
    if(n<36 || !now || now>=ts+budget || get<uint64_t>(data+4)!=seq_)
      return finish(Status::Fault);
    if(seq_<24){
      if(n!=36 || std::memcmp(data,"OBS1",4)) return finish(Status::Fault);
      ++seq_;
      return {Status::Observing,std::nullopt};
    }
    if(n==36 && seq_>24 && !std::memcmp(data,"END1",4)) return finish(Status::Returned);
    const auto index=get<int64_t>(data+12);
    const auto made=get<uint64_t>(data+20);
    const auto until=get<uint64_t>(data+28);
    if(n!=744 || std::memcmp(data,"PD91",4) || index!=static_cast<int64_t>(seq_)-24 ||
        made<ts || made>now || until!=ts+budget || now>=until)
      return finish(Status::Fault);
    Proposal p{index,until,{}};
    std::memcpy(&p.target,data+36,708);
    // Only positions may differ from the already accepted hold, never mode,
    // velocity, gain, feedforward or head control word.
    AllMotorsCmdData audit{};
    std::memcpy(&audit,&p.target,708);
    auto* bytes=reinterpret_cast<uint8_t*>(&audit);
    const auto* prior=reinterpret_cast<const uint8_t*>(&a.applied);
    for(int j=0;j<30;j++){
      const int offset=j<28 ? j*24+8 : (j==28?676:692);
      const double pos=j<28?get<float>(bytes+offset):get<double>(bytes+offset);
      const double before=j<28?get<float>(prior+offset):get<double>(prior+offset);
      if(!std::isfinite(pos) || !std::isfinite(before) ||
         std::abs(pos-before)>(seq_==24?0.:.035001)) return finish(Status::Fault);
      std::memcpy(bytes+offset,prior+offset,j<28?4:8);
    }
    if(std::memcmp(&audit,&a.applied,708)) return finish(Status::Fault);
    ++seq_;
    return {Status::Proposed,p};
  }
};
}
