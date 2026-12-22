// Local session launcher for the K2 controller owner. No bus or motion API.
#pragma once
#include "mode9_dispatch.hpp"
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <sys/wait.h>

namespace k2_policy {
class Host {
  pid_t pid_=-1;
  std::optional<Client> client_;
  Dispatch dispatch_;
 public:
  Host(const Host&)=delete;
  Host& operator=(const Host&)=delete;
  // Construct during initialization outside the servo thread. The owner keeps
  // its existing control loop operating throughout startup and destruction.
  Host(const std::string& directory,const std::string& clips){
    if(directory.empty() || directory.front()!='/' ||
       clips.empty() || clips.find_first_not_of("abcdefghijklmnopqrstuvwxyz_,")!=std::string::npos)
      throw std::invalid_argument("invalid policy directory or clips");
    int pair[2];
    if(socketpair(AF_UNIX,SOCK_SEQPACKET|SOCK_CLOEXEC,0,pair))
      throw std::runtime_error("local socketpair failed");
    client_.emplace(pair[0]);
    posix_spawn_file_actions_t actions;
    if(posix_spawn_file_actions_init(&actions)){
      close(pair[1]);throw std::runtime_error("spawn actions failed");
    }
    std::string python="/home/kepler/miniconda3/envs/supersonic/bin/python";
    std::string script=directory+"/mode9_worker.py";
    std::string option="-IB";
    char* argv[]={python.data(),option.data(),script.data(),const_cast<char*>(clips.c_str()),nullptr};
    char env0[]="OPENBLAS_NUM_THREADS=1",env1[]="OMP_NUM_THREADS=1";
    char env2[]="PATH=/usr/bin:/bin",env3[]="CUDA_VISIBLE_DEVICES=";
    char* envp[]={env0,env1,env2,env3,nullptr};
    int err=posix_spawn_file_actions_adddup2(&actions,pair[1],3);
    if(!err) err=posix_spawn_file_actions_addclosefrom_np(&actions,4);
    if(!err) err=posix_spawn(&pid_,python.c_str(),&actions,nullptr,argv,envp);
    posix_spawn_file_actions_destroy(&actions);
    close(pair[1]);
    if(err) throw std::runtime_error("policy spawn failed");
  }
  bool ready(){return client_->ready();}
  // Call from the 50 Hz application task only, never from the bus servo thread.
  Result step(const Sample& sample,const Receipt& ack){
    Result result=client_->step(sample,ack);
    if(result.status!=Status::Proposed) return result;
    const auto staged=dispatch_.stage(result,ack,monotonic_ns());
    if(!staged || monotonic_ns()>=result.proposal->expires_ns){
      stop();
      return {Status::Fault,std::nullopt};
    }
    result.proposal->target=*staged;
    return result;
  }
  void stop(){client_->stop();}
  ~Host(){
    stop();
    if(pid_<=0) return;
    for(int i=0;i<100;i++){
      auto r=waitpid(pid_,nullptr,WNOHANG);
      if(r==pid_ || (r<0 && errno==ECHILD)) return;
      usleep(10000);
    }
    // This child only owns policy computation. Never signal the controller.
    if(waitpid(pid_,nullptr,WNOHANG)==0){
      kill(pid_,SIGKILL);
      while(waitpid(pid_,nullptr,0)<0 && errno==EINTR){}
    }
  }
};
}
