// ABI-only harness. Compiled with the installed SDK read/write templates and
// SIMPLE receiver source. No system-wide IPC, SDK constructor or motor driver.
#include "mode9_dispatch.hpp"
#include <kpl/humanoid_sharedmemory/SharedMemory.hpp>
#include <cassert>
#include <cstdio>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>

namespace {
alignas(64) std::array<unsigned char,1600> private_bytes{};
sem_t local_gate;
}
// Only the local test creates this object. Never link the device library here.
SharedMemory::SharedMemory(const char*,int,int,int,std::string)
  :key(0),shmid(-1),beginAddress(private_bytes.data()),memLen(1600),
   sem_flag(0),sem(&local_gate),writeSem(nullptr),readSem(nullptr){
  assert(sem_init(sem,0,1)==0);
}
SharedMemory::~SharedMemory(){assert(sem_destroy(sem)==0);}

struct Axis {
  std::array<double,14> position{},effort{};
};
using Modes=std::array<double,14>;
struct Recorder {
  Axis legs,arms,waist;
  Modes lm{},am{},wm{};
  std::array<double,5> head{};
  unsigned calls=0;
  void joint_pos_vel_tor_set_leg(const Axis& a,const Modes& m,int){legs=a;lm=m;calls++;}
  void joint_pos_vel_tor_set_arm(const Axis& a,const Modes& m,int){arms=a;am=m;calls++;}
  void joint_pos_vel_tor_set_waist(const Axis& a,const Modes& m,int){waist=a;wm=m;calls++;}
  void set_head_control(int k,double a,double b,double c,double d){
    head={double(k),a,b,c,d};calls++;
  }
};
struct WalkControl {
  static constexpr int leg_control_dofs=12,arm_control_dofs=14,waist_control_dofs=2;
  int m_pos_leg_set=0,motor_length_arm=0,motor_length_waist=0;
  std::array<int,4> wrist_id{5,6,12,13};
  std::array<double,28> effort_limit{};
  Axis jntp_set,j_pos_arm_set,j_pos_waist_set;
  Modes motor_mode_leg{},motor_mode_arm{},motor_mode_waist{};
  AllMotorsCmdData allMotorsCmdData{};
  AllMotorsStateData allMotorsStateData{};
  Recorder motorInt;
  void EtherCAT_Command_Set_Simple();
};
#include "receiver.inc"
using namespace k2_policy;
static void check_group(const MotorCmdData* c,const MotorStateData* s,
                        const Axis& a,const Modes& m,int n, int& pd) {
  for(int i=0;i<n;i++){
    if(c[i].motorRunningMode==9){
      assert(m[i]==10);
      const double tau=double(c[i].kp)*(double(c[i].position)-s[i].position)
                       -double(c[i].kd)*s[i].speed;
      assert(std::abs(a.effort[i]-std::clamp(tau,-130.,130.))<.0001);
      ++pd;
    }else{
      assert(c[i].motorRunningMode==8 && m[i]==8);
      assert(a.position[i]==c[i].position && a.effort[i]==0);
    }
    assert(s[i].kp==c[i].kp && s[i].kd==c[i].kd);
  }
}
int main(){
  WalkControl w;
  w.effort_limit.fill(130.);
  SharedMemory channel(nullptr,0,0,0,"");
  Dispatch dispatch;
  Receipt receipt{};
  int64_t frame=0;
  unsigned repeats=0;
  // Read previous policy target records, not a generated trajectory.
  for(;;){
    AllMotorsCmdData in{};
    const auto n=std::fread(&in,1,sizeof(in),stdin);
    if(!n && std::feof(stdin))break;
    assert(n==sizeof(in) && trained_layout(in));
    // Non-zero test errors on every joint exercise both terms of the SDK PD.
    for(int i=0;i<28;++i){
      const auto& c=i<12?in.allLegMotorsCmdData.hipKneeAnkleMotorsCmd[i]:
           i<26?in.allArmMotorsCmdData.armMotorsCmd[i-12]:
                in.allWaistMotorsCmdData.waistMotorsCmd[i-26];
      auto& s=i<12?w.allMotorsStateData.allLegMotorsStateData.hipKneeAnkleMotorState[i]:
           i<26?w.allMotorsStateData.allArmMotorsStateData.armMotorState[i-12]:
                w.allMotorsStateData.allWaistMotorsStateData.waistMotorState[i-26];
      s.position=c.position+float(i+1)*.0003f;
      s.speed=(i%2?1.f:-1.f)*.003f;
    }
    const uint64_t tag=1000000000ULL+frame*20000000ULL;
    if(frame==0) receipt={-1,tag-1,in};
    Result r{Status::Proposed,Proposal{frame,tag+14000000ULL,in}};
    auto out=dispatch.stage(r,receipt,tag);
    assert(out && !dispatch.closed());
    channel.write(&*out,1,0);
    channel.read(&w.allMotorsCmdData,1,0);
    assert(!std::memcmp(&w.allMotorsCmdData,&in,sizeof(in)));
    w.EtherCAT_Command_Set_Simple();
    auto& s=w.allMotorsStateData;
    auto& a=w.motorInt;
    int pd=0;
    check_group(in.allLegMotorsCmdData.hipKneeAnkleMotorsCmd,s.allLegMotorsStateData.hipKneeAnkleMotorState,a.legs,a.lm,12,pd);
    check_group(in.allArmMotorsCmdData.armMotorsCmd,s.allArmMotorsStateData.armMotorState,a.arms,a.am,14,pd);
    check_group(in.allWaistMotorsCmdData.waistMotorsCmd,s.allWaistMotorsStateData.waistMotorState,a.waist,a.wm,2,pd);
    auto& h=in.allHeadMotorsCmdData.headMotorCmd;
    assert(pd==22 && a.head[0]==h.controlWord && a.head[1]==h.yawPos &&
           a.head[2]==h.yawSpeed && a.head[3]==h.pitchPos && a.head[4]==h.pitchSpeed);
    assert(a.calls==4*unsigned(frame+1));
    receipt={frame,tag+1,*out};++frame;
    if(frame==1){
      auto changed=in;
      changed.allArmMotorsCmdData.armMotorsCmd[0].kp=0;
      assert(!trained_layout(changed));
      changed=in;changed.allLegMotorsCmdData.hipKneeAnkleMotorsCmd[2].motorRunningMode=8;
      assert(!trained_layout(changed));
      for(int fault=0;fault<4;fault++){
        auto copy=dispatch;
        auto next=r;
        next.proposal->index=1;
        auto ack=receipt;
        if(fault==0) next.proposal->target=changed;
        if(fault==1) next.proposal->expires_ns=tag+1;
        if(fault==2) ack.index=-1;
        if(fault==3) next.proposal->target.allWaistMotorsCmdData.waistMotorsCmd[1].kd=0;
        assert(!copy.stage(next,ack,tag+1) && copy.closed());++repeats;
      }
    }
  }
  assert(frame==4140 && repeats==4);
  std::cout<<"frames="<<frame<<" checked_pd="<<22*frame<<" checked_position="<<8*frame
           <<" rejected="<<repeats<<" driver_calls=0 private_memory=true\n";
}
