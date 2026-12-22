// Compile without the hardware backend. All frames are private to this process.
#define K2_ISOLATED
#include "position_gate.cpp"
#include <cassert>

namespace {
struct Mock {
  Command c{};
  State s{};
  ImuData i{};
  int key=0;
  Mock* source=nullptr;
  int samples=0;
  void validate(bool) const{}
  template<class T> void copy(T& dst){
    if constexpr(std::is_same_v<T,Command>){
      dst=c;
    }else if constexpr(std::is_same_v<T,State>){
      for(int a=0;a<28;a++){
        auto& joint=const_cast<MotorStateData&>(axis(s,a));
        joint.position=motor(source->c,a).position;
        joint.torque=float(++samples%997);
      }
      dst=s;
    }else{
      i.imuAcceleration.z=9.8f;
      i.imuAngularVelocity.x=float(samples++%5)*.0001f;
      dst=i;
    }
  }
  void commit(const Command& prev,const Command& next){
    assert(std::memcmp(&c,&prev,sizeof(c))==0);
    c=next;
  }
};

template<class F> void rejects(F f){
  try{f();}catch(const std::runtime_error&){return;}
  throw std::runtime_error("did not reject");
}
}

int main(){
  try{
    Mock bus[3];
    bus[1].source=&bus[0];
    auto& c=bus[0].c;
    for(int i=0;i<28;i++){
      auto& p=motor(c,i);
      p.position=home[i];p.speed=0;p.torque=0;
    }
    entry(c);
    Command invalid=c;
    motor(invalid,0).motorRunningMode=9;
    rejects([&]{entry(invalid);});
    invalid=c;
    motor(invalid,4).position+=.02;
    rejects([&]{entry(invalid);});
    Goal bad{};
    for(double v:{-1.,.5,.005,double(NAN),double(INFINITY)}){
      bad[0]=v;rejects([&]{project(c,{},bad,.02);});
    }
    rejects([&]{project(c,{},{},.05);});
#ifdef K2_ARM_PAIR
    rejects([&]{project(c,{},{.0001,0,0,0,0},.02);});
    rejects([&]{project(c,{0,.045,0,0,0},{0,.0451,0,0,0},.02);});
    constexpr double knee=0;
#else
    constexpr double knee=.0006;
#endif
    auto out=project(c,{},{knee,.001,.0007,.0008,.0005},.02);
    for(int j=0;j<28;j++){
      auto& motor_out=motor(out,j);
      double delta=motor_out.position-motor(c,j).position;
      double expected=(j==2 ||j==4||j==8||j==10)?-.5*knee:(j==3||j==9)?knee:
        j==12?.001:j==15?.0007:j==19?.0008:j==22?.0005:0;
      assert(std::abs(delta-expected)<1e-7);
      motor_out.position=motor(c,j).position;
    }
    assert(std::memcmp(&out,&c,sizeof(c))==0);
    State state{};
    ImuData imu{};
    bus[1].copy(state);bus[2].copy(imu);
    feedback(c,state,imu,.003);
    imu.imuQuaternion.x=.2;
    rejects([&]{feedback(c,state,imu,.003);});
    loop(bus);
    return 0;
  }catch(const std::exception& e){
    std::fprintf(stderr,"fixture: %s\n",e.what());
    return 2;
  }
}
