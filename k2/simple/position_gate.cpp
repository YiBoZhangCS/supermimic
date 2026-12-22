// K2 SIMPLE commissioning only. No EtherCAT master, mode change or torque commands.
// Uses the installed command layout and the same named mutexes as SDK sem_flag=0.
// No IPC creation, unlink, permission change, or reinitialization.
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <grp.h>
#include <poll.h>
#include <semaphore.h>
#include <signal.h>
#include <stdexcept>
#include <sys/ipc.h>
#include <sys/prctl.h>
#include <sys/shm.h>
#include <time.h>
#include <unistd.h>
#include <kpl/humanoid_sharedmemory/SharedMemoryDataType.hpp>
#pragma pack()

namespace {
using Command = AllMotorsCmdData;
using State = AllMotorsStateData;
using Goal = std::array<double, 5>;  // paired knee, left shoulder/elbow, right shoulder/elbow
static_assert(sizeof(Command)==708 && sizeof(State)==568 && sizeof(ImuData)==36);
static_assert(sizeof(Goal)==40 && offsetof(Command, allArmMotorsCmdData)==288);
constexpr double home[] = {
 .01,0,-.12,.24,-.12,-.01, .01,0,-.12,.24,-.12,-.01,
 .052,.16,0,.1,0,0,0, .052,.16,0,.1,0,0,0, 0,0};
constexpr double limits[] = {.040,.075,.060,.075,.060};
constexpr double rates[] = {.045,.090,.075,.090,.075};
void check(bool ok,const char* msg) { if(!ok) throw std::runtime_error(msg); }
int64_t now() {
  timespec ts{};
  check(clock_gettime(CLOCK_MONOTONIC,&ts)==0,"clock");
  return int64_t(ts.tv_sec)*1000000000+ts.tv_nsec;
}
MotorCmdData& motor(Command& c,int i) {
  if(i<12) return c.allLegMotorsCmdData.hipKneeAnkleMotorsCmd[i];
  if(i<26) return c.allArmMotorsCmdData.armMotorsCmd[i-12];
  return c.allWaistMotorsCmdData.waistMotorsCmd[i-26];
}
const MotorStateData& axis(const State& s,int i) {
  if(i<12) return s.allLegMotorsStateData.hipKneeAnkleMotorState[i];
  if(i<26) return s.allArmMotorsStateData.armMotorState[i-12];
  return s.allWaistMotorsStateData.waistMotorState[i-26];
}
void feedback(Command& target,const State& s,const ImuData& imu,double tolerance) {
  for(int i=0;i<28;i++) {
    auto& q=axis(s,i);
    check(std::isfinite(q.position) && std::abs(q.speed)<.45 &&
          std::isfinite(q.torque),"invalid or fast feedback");
#ifdef K2_ARM_PAIR
    if(i!=12 && i!=15 && i!=19 && i!=22)
      check(std::abs(q.position-motor(target,i).position)<.003,"stationary joint deviation");
#endif
    check(std::abs(q.position-motor(target,i).position)<tolerance,"joint tracking error");
  }
  for(auto& h:s.allHeadMotorsStateData.headMotorState)
    check(std::abs(h.position)<1.0,"head moved");
  const auto& a=imu.imuAcceleration;
  const auto& g=imu.imuAngularVelocity;
  const auto& r=imu.imuQuaternion;
  check(std::abs(a.x)<1.6 && std::abs(a.y)<1.6 && a.z>8.1 && a.z<11.5 &&
        std::abs(r.x)<.08 && std::abs(r.y)<.08 && std::isfinite(r.z) &&
        std::abs(g.x)<.4 && std::abs(g.y)<.4 && std::abs(g.z)<.4,"IMU outside commissioning envelope");
}
void entry(Command& base) {
  for(int i=0;i<28;i++) {
    const auto& c=motor(base,i);
    check(c.motorRunningMode==8.f && std::abs(c.position-home[i])<.003,
          "requires initial SIMPLE position hold");
  }
  const auto& h=base.allHeadMotorsCmdData.headMotorCmd;
  check(h.controlWord==3 && h.yawPos==0 && h.pitchPos==0 &&
        h.yawSpeed==500 && h.pitchSpeed==500,"unexpected head command");
}
Command project(const Command& base,const Goal& old,const Goal& req,double dt) {
  check(dt>=.009 && dt<=.031,"command interval");
  for(int i=0;i<5;i++){
    check(req[i]>=0 && req[i]<=limits[i],"position bound");
    check(std::abs(req[i]-old[i])<=rates[i]*std::min(dt,.02)+1e-8,"step bound");
  }
  Command out=base;
#ifdef K2_ARM_PAIR
  constexpr double pair_caps[]={0,.045,.035,.045,.035};
  for(int i=0;i<5;i++) check(req[i]<=pair_caps[i],"arm-only bound");
#else
  for(int leg:{0,6}){
    motor(out,leg+2).position-=float(.5*req[0]);
    motor(out,leg+3).position+=float(req[0]);
    motor(out,leg+4).position-=float(.5*req[0]);
  }
#endif
  int j=1;
  for(int i:{12,15,19,22}) motor(out,i).position+=float(req[j++]);
#ifdef K2_ARM_PAIR
  Command audit=base;
  for(int i:{12,15,19,22}) motor(audit,i).position=motor(out,i).position;
  check(std::memcmp(&audit,&out,sizeof(out))==0,"unexpected non-arm command");
#endif
  return out;
}

#ifndef K2_GATE_TEST
void receive(void* dest,size_t n) {
  auto p=static_cast<unsigned char*>(dest);
  while(n){
    pollfd f{STDIN_FILENO,POLLIN,0};
    check(poll(&f,1,100)==1 && f.revents==POLLIN,"session lost or idle");
    auto k=read(STDIN_FILENO,p,n);
    check(k>0,"closed input");
    p+=k; n-=size_t(k);
  }
}
void send_bytes(const void* src,size_t n){
  check(write(STDOUT_FILENO,src,n)==ssize_t(n),"response pipe");
}
volatile sig_atomic_t interrupted=0;
template<class T> void loop(T (&seg)[3]){
  Command base{},previous{},current{};
  seg[0].copy(base);
  entry(base);
  previous=base;
  State s{},old_state{};
  ImuData imu{},old_imu{};
  Goal goal{};
  const auto begin=now();
  int64_t last=0,stamp=0;
  unsigned samples=0,writes=0,discards=0,previous_discard=0;
  bool pending=false;
  while(true){
    check(!interrupted,"interrupted");
    char cmd=0;
    receive(&cmd,1);
    if(cmd=='X') return;
    check(now()-begin<15000000000LL && writes<600,"session budget");
    if(cmd=='R'){
      seg[0].validate(true);
      seg[1].validate(false);
      seg[2].validate(false);
      stamp=now();
      seg[0].copy(current);
      check(std::memcmp(&current,&previous,sizeof(previous))==0,"command changed");
      seg[1].copy(s);seg[2].copy(imu);
      feedback(previous,s,imu,writes?.010:.003);
      check(!samples || (std::memcmp(&old_state,&s,sizeof(s))!=0 &&
                         std::memcmp(&old_imu,&imu,sizeof(imu))!=0),"unchanged feedback");
      old_state=s;old_imu=imu;
      samples++;pending=true;
      send_bytes(&stamp,sizeof(stamp));send_bytes(&s,sizeof(s));send_bytes(&imu,sizeof(imu));
      send_bytes(&previous,sizeof(previous));
      continue;
    }
    if(cmd=='D'){
      check(pending && writes>0 && discards<2 &&
            (!discards || samples-previous_discard>=100),"invalid discard");
      pending=false;
      int64_t token=0,ros=0;
      receive(&token,8);receive(&ros,8);
      auto t=now();
      check(!interrupted && token==stamp && t-stamp>=17000000 &&
            t-stamp<20000000 && t>=ros && t-ros<50000000 && t-last<=31000000,
            "late or invalid hold");
      seg[0].copy(current);seg[1].copy(s);seg[2].copy(imu);
      check(std::memcmp(&current,&previous,sizeof(previous))==0,"command changed");
      feedback(previous,s,imu,.010);
      discards++;previous_discard=samples;last=t;
      send_bytes("D",1);
      continue;
    }
    check(cmd=='P' && pending && samples>=20,"not primed");
    pending=false;
    int64_t token=0,ros=0;
    Goal next{};
    receive(&token,8);receive(&ros,8);receive(&next,sizeof(next));
    auto t=now();
    check(token==stamp && t>=stamp && t-stamp<18000000 && t>=ros && t-ros<50000000,
          "stale frame or state");
    if(!writes) check(next==Goal{},"first target not hold");
    Command c=project(base,goal,next,last?double(t-last)/1e9:.02);
    seg[1].copy(s);seg[2].copy(imu);
    feedback(previous,s,imu,.010);
    feedback(c,s,imu,.011);
    check(!interrupted && now()-stamp<19000000,"stopped or late commit");
    seg[0].commit(previous,c);
    last=t;goal=next;previous=c;writes++;
    send_bytes("Y",1);
  }
}

#ifndef K2_ISOLATED
struct Segment {
  int id=-1;
  sem_t* sem=SEM_FAILED;
  void* addr=nullptr;
  ~Segment(){
    if(addr) shmdt(addr);
    if(sem!=SEM_FAILED) sem_close(sem);
  }
  void open_mutex(const SharedDataConfig& cfg,int k){
    sem=sem_open((cfg.semName[k]+"_mutex").c_str(),0);
    check(sem!=SEM_FAILED,"cannot open existing SDK mutex");
  }
  void attach(const SharedDataConfig& cfg,int k){
    auto key=ftok(cfg.FILE_PATH,cfg.keyNum[k]);
    check(key!=key_t(-1) && key!=IPC_PRIVATE,"IPC key");
    id=shmget(key,cfg.length[k],k==0?0600:0400);
    check(id>=0,"missing shared memory");
    auto p=shmat(id,nullptr,k==0?0:SHM_RDONLY);
    check(p!=reinterpret_cast<void*>(-1),"shared memory attach");
    addr=p;
    validate(k==0);
  }
  void validate(bool cmd) const{
    shmid_ds ds{};
    check(shmctl(id,IPC_STAT,&ds)==0 && ds.shm_segsz==1600 &&
      ds.shm_perm.uid==0 && !(ds.shm_perm.mode & SHM_DEST) &&
      (cmd?ds.shm_nattch==2:ds.shm_nattch>=2),"unexpected IPC owner or competing connection");
  }
  void lock(){
    const auto until=now()+1000000;
    while(sem_trywait(sem)!=0){
      check(errno==EAGAIN && now()<until,"SDK mutex timeout");
      timespec ts{0,20000}; nanosleep(&ts,nullptr);
    }
  }
  void unlock(){check(sem_post(sem)==0,"SDK mutex release failed");}
  template<class T> void copy(T& v){
    lock();
    std::memcpy(&v,addr,sizeof(T));
    unlock();
  }
  void commit(const Command& previous,const Command& next){
    validate(true);
    lock();
    bool match=std::memcmp(addr,&previous,sizeof(previous))==0;
    if(match) std::memcpy(addr,&next,sizeof(next));
    unlock();
    check(match,"another writer or mode change");
  }
};
void interrupt(int){interrupted=1;}
void live() {
  check(geteuid()==0 && getenv("SUDO_UID") && std::strcmp(getenv("SUDO_UID"),"1000")==0
    && getenv("SUDO_GID") && std::strcmp(getenv("SUDO_GID"),"1000")==0,"operator identity");
  for(int sig:{SIGHUP,SIGINT,SIGTERM,SIGQUIT})
    check(signal(sig,interrupt)!=SIG_ERR,"signal handling");
  SharedDataConfig cfg;
  Segment seg[3];
  for(int i=0;i<3;i++) seg[i].open_mutex(cfg,i);
  // Only the existing named semaphores need privileged open.
  check(setgroups(0,nullptr)==0 && setresgid(1000,1000,1000)==0 &&
    setresuid(1000,1000,1000)==0 && geteuid()==1000 &&
    prctl(PR_SET_NO_NEW_PRIVS,1,0,0,0)==0,"privilege drop");
  for(int i=0;i<3;i++) seg[i].attach(cfg,i);
  loop(seg);
}
#endif
#endif
}  // namespace
#if !defined(K2_GATE_TEST) && !defined(K2_ISOLATED)
int main(int argc,char** argv){
  try{
    check(argc==2 && !std::strcmp(argv[1],"--supervised-positions"),"invalid invocation");
    live();return 0;
  }catch(const std::exception& e){
    std::fprintf(stderr,"SIMPLE gate stopped: %s\n",e.what());return 2;
  }
}
#endif
