#!/bin/bash
set -eo pipefail
umask 077
cd -- "$(dirname -- "$0")"
[[ $EUID == 1000 && $(pwd -P) == /home/kepler/zyb/simple-1222/pos-* ]]
export TMPDIR=$PWD
sha256sum --quiet -c sources.sha256
test ! -e build.sha256
echo '8d1526fc925dc389da440c37d362bc8c7ab1d12d3d29009cc9bd05ba9cb5f540  /kepler/sdk/include/kpl/humanoid_sharedmemory/SharedMemoryDataType.hpp' | sha256sum --quiet -c -
stem=position
flags=()
if [[ ${1:-} == pair ]]; then stem=pair; flags=(-DK2_ARM_PAIR); fi
for name in gate fixture; do
  g++ -std=c++17 -O2 -fstack-protector-strong -D_FORTIFY_SOURCE=2 -Wall -Wextra -Werror -pthread -isystem /kepler/sdk/include "${flags[@]}" -o "${stem}_$name" "position_$name.cpp"
done
if nm -D "${stem}_fixture" |grep -Eq 'shmat|shmget|sem_open';then echo 'test fixture has IPC';exit 2;fi
sha256sum "${stem}_gate" "${stem}_fixture" >build.sha256
