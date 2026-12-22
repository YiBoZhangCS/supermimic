// Controller-side adapter for an existing K2 SIMPLE owner. It has no bus
// handle. An owner can accept a complete candidate into its private buffer.
// Never infer physical application from that operation.
#pragma once
#include "mode9_client.hpp"
#include <array>
#include <cstddef>
#include <cmath>
#include <cstring>

namespace k2_policy {
inline bool trained_layout(const AllMotorsCmdData& frame) {
  static constexpr std::array<float,6> leg_p{400,250,200,200,60,60};
  static constexpr std::array<float,6> leg_d{30,30,15,30,10,10};
  static constexpr std::array<float,7> arm_p{100,100,100,60,0,0,0};
  static constexpr std::array<float,7> arm_d{10,10,10,8,0,0,0};
  auto valid=[](const MotorCmdData& m, float kp,float kd) {
    return m.motorRunningMode==(kp>0 ? 9.f:8.f) && m.kp==kp && m.kd==kd &&
           std::isfinite(m.position) && m.speed==0 && m.torque==0;
  };
  for(int i=0;i<12;++i)
    if(!valid(frame.allLegMotorsCmdData.hipKneeAnkleMotorsCmd[i],leg_p[i%6],leg_d[i%6]))
      return false;
  for(int i=0;i<14;++i)
    if(!valid(frame.allArmMotorsCmdData.armMotorsCmd[i],arm_p[i%7],arm_d[i%7]))
      return false;
  const auto& waist=frame.allWaistMotorsCmdData.waistMotorsCmd;
  const auto& head=frame.allHeadMotorsCmdData.headMotorCmd;
  return valid(waist[0],100,10) && valid(waist[1],200,15) &&
         head.controlWord==3 && head.yawSpeed==500 && head.pitchSpeed==500 &&
         std::isfinite(head.yawPos) && std::isfinite(head.pitchPos);
}

class Dispatch {
  int64_t expected_=0;
  bool closed_=false;
  std::optional<AllMotorsCmdData> outstanding_;
 public:
  // The owner must provide its own acceptance of the previous command.
  // This object never generates an acceptance or changes controller modes.
  std::optional<AllMotorsCmdData> stage(const Result& r, const Receipt& previous,
                                      uint64_t now_ns) {
    if(closed_) return std::nullopt;
    if(r.status==Status::Observing && expected_==0 && !r.proposal)
      return std::nullopt;
    if(r.status!=Status::Proposed || !r.proposal ||
       previous.index!=expected_-1 || !previous.accepted_ns ||
       previous.accepted_ns>now_ns || now_ns-previous.accepted_ns>=30000000 ||
       r.proposal->index!=expected_ || now_ns>=r.proposal->expires_ns ||
       r.proposal->expires_ns-now_ns>14000000 ||
       !trained_layout(previous.applied) || !trained_layout(r.proposal->target) ||
       (outstanding_ && std::memcmp(&*outstanding_,&previous.applied,sizeof(previous.applied))) ||
       (expected_==0 && std::memcmp(&r.proposal->target,&previous.applied,sizeof(previous.applied)))){
      closed_=true;
      outstanding_.reset();
      return std::nullopt;
    }
    // Copy all groups together; do not retain unused fields from a leg-only
    // frame. The order is legs, arms, waist yaw/roll, then separate head.
    outstanding_=r.proposal->target;
    ++expected_;
    return outstanding_;
  }
  bool closed() const { return closed_; }
};
}
