// Pure SIMPLE data transformation. No device / IPC access or control-state changes.
// Build on the control computer against its installed SDK type definitions.
#include <array>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <kpl/humanoid_sharedmemory/SharedMemoryDataType.hpp>

static_assert(sizeof(AllMotorsCmdData) == 708);
static_assert(sizeof(AllMotorsStateData) == 568);
static_assert(sizeof(ImuData) == 36);
static_assert(offsetof(AllMotorsCmdData, allArmMotorsCmdData) == 288);
static_assert(offsetof(AllMotorsCmdData, allWaistMotorsCmdData) == 624);
static_assert(offsetof(AllMotorsCmdData, allHeadMotorsCmdData) == 672);
static_assert(offsetof(AllMotorsStateData, allHeadMotorsStateData) == 560);

namespace {
constexpr double rad = 3.14159265358979323846 / 180.;
constexpr int index(int wire) {
  // Body30 = legs, waist roll/yaw, head yaw/pitch, left arm, right arm.
  return wire<12 ? wire : wire<26 ? wire+4 : wire==26 ? 13 : 12;
}
MotorCmdData &command(AllMotorsCmdData &m,int wire) {
  if (wire<12) return m.allLegMotorsCmdData.hipKneeAnkleMotorsCmd[wire];
  if (wire<26) return m.allArmMotorsCmdData.armMotorsCmd[wire-12];
  return m.allWaistMotorsCmdData.waistMotorsCmd[wire-26];
}
const MotorStateData &state(const AllMotorsStateData &m,int wire) {
  if (wire<12) return m.allLegMotorsStateData.hipKneeAnkleMotorState[wire];
  if (wire<26) return m.allArmMotorsStateData.armMotorState[wire-12];
  return m.allWaistMotorsStateData.waistMotorState[wire-26];
}

template<int arm_pd_count>
int pack_command(const double* target,const double* kp,const double* kd,
                 unsigned char* packet) {
  static_assert(arm_pd_count == 4 || arm_pd_count == 5);
  AllMotorsCmdData m{};
  for (int w=0;w<28;++w) {
    int j=index(w);
    auto &c=command(m,w);
    const bool pd=w<12 || w>=26 || ((w-12)%7)<arm_pd_count;
    if (!std::isfinite(target[j]) || !std::isfinite(kp[j]) || !std::isfinite(kd[j]))
      return 1;
    if (pd ? (kp[j]<=0 || kd[j]<=0) : (kp[j]!=0 || kd[j]!=0)) return 2;
    c.motorRunningMode = pd ? 9.f : 8.f;
    c.position=static_cast<float>(target[j]);
    c.torque=0.f;
    c.speed=0.f;
    c.kp=static_cast<float>(kp[j]);
    c.kd=static_cast<float>(kd[j]);
    if (!std::isfinite(c.position) || !std::isfinite(c.kp) || !std::isfinite(c.kd)) return 3;
  }
  if (!std::isfinite(target[14]) || !std::isfinite(target[15])) return 4;
  auto &h=m.allHeadMotorsCmdData.headMotorCmd;
  // Preserve SDK defaults for the head control word and speed fields.
  h.yawPos=target[14];
  h.pitchPos=target[15];
  std::memcpy(packet,&m,sizeof m);
  return 0;
}

}

extern "C" int encode(const double* target,const double* kp,const double* kd,
                      unsigned char* packet) {
  return pack_command<4>(target,kp,kd,packet);
}

// Optional ABI for the two elbow yaw axes. A distinct entry point prevents
// changing the semantics of existing Body30 policy packages.
extern "C" int encode24(const double* target,const double* kp,const double* kd,
                        unsigned char* packet) {
  return pack_command<5>(target,kp,kd,packet);
}

extern "C" int decode(const unsigned char *feedback,const unsigned char *imu,
                      double *q,double *dq,double *rpy,double *omega) {
  AllMotorsStateData m{};
  ImuData a{};
  std::memcpy(&m,feedback,sizeof m);
  std::memcpy(&a,imu,sizeof a);
  for (int w=0;w<28;++w) {
    const auto &f=state(m,w);
    q[index(w)]=f.position;
    dq[index(w)]=f.speed;
    if (!std::isfinite(f.position) || !std::isfinite(f.speed)) return 1;
  }
  for (int j=0;j<2;++j) {
    auto v=m.allHeadMotorsStateData.headMotorState[j].position;
    if (!std::isfinite(v)) return 2;
    q[14+j]=v*rad;
    dq[14+j]=NAN; // Head speed must be estimated from timed samples by the caller.
  }
  const auto &u=a.imuQuaternion;
  const auto &g=a.imuAngularVelocity;
  rpy[0]=u.x; rpy[1]=u.y; rpy[2]=u.z;
  omega[0]=g.x; omega[1]=g.y; omega[2]=g.z;
  for (int i=0;i<3;++i)
    if (!std::isfinite(rpy[i]) || !std::isfinite(omega[i])) return 3;
  return 0;
}
