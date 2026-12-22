// Optional read-only shadow. Never creates IPC objects, requests a robot
// state, takes producer locks, or opens the command buffer.
#include <kpl/humanoid_sharedmemory/SharedMemoryDataType.hpp>
#include <sys/ipc.h>
#include <sys/shm.h>
#include <cerrno>
#include <atomic>
#include <cstring>

namespace {
class ReadOnly {
 public:
  explicit ReadOnly(int index) {
    if(index!=1 && index!=2) return;
    SharedDataConfig cfg;
    const auto key=ftok(cfg.FILE_PATH,cfg.keyNum[index]);
    if(key==static_cast<key_t>(-1)) return;
    const int id=shmget(key,cfg.length[index],0400);
    if(id<0) return;
    auto p=shmat(id,nullptr,SHM_RDONLY);
    if(p!=reinterpret_cast<void*>(-1)) raw=static_cast<const volatile unsigned char*>(p);
  }
  ~ReadOnly() { if(raw) shmdt(const_cast<const unsigned char*>(raw)); }
  ReadOnly(const ReadOnly&)=delete;
  ReadOnly& operator=(const ReadOnly&)=delete;
  bool copy(unsigned char *out, size_t n) const {
    if(!raw) return false;
    // Best effort for diagnostics only: the ABI has no producer sequence.
    for(size_t i=0;i<n;++i) out[i]=raw[i];
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for(size_t i=0;i<n;++i) if(out[i]!=raw[i]) return false;
    return true;
  }
 private:
  const volatile unsigned char *raw=nullptr;
};
}
extern "C" int observe(unsigned char *q,unsigned char *imu) {
  static ReadOnly joints(1), inertial(2);
  static_assert(sizeof(AllMotorsStateData)==568 && sizeof(ImuData)==36);
  if(!joints.copy(q,sizeof(AllMotorsStateData))) return 1;
  if(!inertial.copy(imu,sizeof(ImuData))) return 2;
  return 0;
}
