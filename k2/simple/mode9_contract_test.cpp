// Offline SDK wire/IPC test. Private, synthetic packets only. No EtherCAT,
// command memory, services, device handles or dynamics engine.
#include "mode9_host.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <limits>
#include <unistd.h>
extern "C" int encode(const double*,const double*,const double*,unsigned char*);
extern "C" int encode24(const double*,const double*,const double*,unsigned char*);
using namespace k2_policy;
static_assert(sizeof(AllMotorsCmdData)==708 && sizeof(AllMotorsStateData)==568);

int main(int argc,char** argv){
  assert(argc==2);
  double q[30]={.01,0,-.12,.24,-.12,-.01,.01,0,-.12,.24,-.12,-.01,0,0,0,0,
                .052,.16,0,.1,0,0,0,.052,.16,0,.1,0,0,0};
  double kp[30]={400,250,200,200,60,60,400,250,200,200,60,60,200,100,0,0,
                100,100,100,60,0,0,0,100,100,100,60,0,0,0};
  double kd[30]={30,30,15,30,10,10,30,30,15,30,10,10,15,10,0,0,
                10,10,10,8,0,0,0,10,10,10,8,0,0,0};
  std::array<unsigned char,708> hold{},probe{};
  assert(!encode(q,kp,kd,hold.data()));
  assert(encode24(q,kp,kd,probe.data())!=0);
  // Distinct non-production sentinels for mapping, never motor gains.
  kp[20]=1.25;kd[20]=.125;
  assert(encode24(q,kp,kd,probe.data())!=0);
  kp[27]=1.75;kd[27]=.375;
  assert(encode(q,kp,kd,probe.data())!=0);
  assert(!encode24(q,kp,kd,probe.data()));
  for(int i=0;i<28;i++){
    float words[6];
    std::memcpy(words,probe.data()+24*i,24);
    const bool wrist=(i==17 || i==18 || i==24 || i==25);
    assert(words[0]==(wrist?8.f:9.f));
    assert(!words[1] && !words[3]);
    if(i==16)assert(words[4]==kp[20] && words[5]==kd[20]);
    else if(i==23)assert(words[4]==kp[27] && words[5]==kd[27]);
    else assert(!std::memcmp(probe.data()+24*i,hold.data()+24*i,24));
  }
  assert(!std::memcmp(probe.data()+672,hold.data()+672,36));
  kp[21]=1.;
  assert(encode24(q,kp,kd,probe.data())!=0);
  kp[21]=0.;kd[27]=std::numeric_limits<double>::quiet_NaN();
  assert(encode24(q,kp,kd,probe.data())!=0);
  std::puts("22/8 vs 24/6 SDK byte checks OK. No motor backend.");
  std::fflush(stdout);

  Host host(argv[1],"neutral");
  assert(host.ready());
  Sample s{};
  Receipt a{};
  a.index=-1;
  a.accepted_ns=monotonic_ns();
  std::memcpy(&a.applied,hold.data(),hold.size());
  for(int i=0;i<28;i++){
    float cmd[6],fb[5]{};
    std::memcpy(cmd,hold.data()+i*24,24);
    fb[1]=cmd[2];fb[3]=cmd[4];fb[4]=cmd[5];
    std::memcpy(reinterpret_cast<uint8_t*>(&s.joints)+i*20,fb,20);
  }
  s.imu.imuAcceleration.z=9.81;
  uint64_t start=monotonic_ns();
  for(int i=0;i<26;i++){
    auto due=start+uint64_t(i)*20000000;
    timespec ts{static_cast<time_t>(due/1000000000ULL),static_cast<long>(due%1000000000ULL)};
    assert(!clock_nanosleep(CLOCK_MONOTONIC,TIMER_ABSTIME,&ts,nullptr));
    if(i<25){
      a.accepted_ns=monotonic_ns();
      // Confirm varying hold targets are accepted, not frozen for 25 samples.
      a.applied.allWaistMotorsCmdData.waistMotorsCmd[0].position=float(i)*.000001f;
    }
    s.joints_ns=s.imu_ns=monotonic_ns();
    s.joints.allLegMotorsStateData.hipKneeAnkleMotorState[0].torque=float(i)*.001f;
    s.imu.imuQuaternion.z=float(i)*.000001f;
    auto r=host.step(s,a);
    if(i<24){assert(r.status==Status::Observing && !r.proposal);continue;}
    assert(r.status==Status::Proposed && r.proposal && r.proposal->index==i-24);
    if(i==24)assert(!std::memcmp(&r.proposal->target,&a.applied,708));
    a.index=r.proposal->index;
    a.accepted_ns=monotonic_ns();
    a.applied=r.proposal->target;
    assert(a.accepted_ns<r.proposal->expires_ns);
  }
  ++a.index;
  auto stale=host.step(s,a);
  assert(stale.status==Status::Fault && !stale.proposal);
  std::puts("Control-owner IPC test OK. Held first frame, exact acknowledgement, stale sequence refused.");
}
