#!/bin/bash
# Build the private protocol check against the installed header. No hardware library.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
[[ $EUID == 1000 && $(pwd -P) == /home/kepler/zyb/simple-1222/mode9-* ]]
export TMPDIR=$PWD
sha256sum --quiet -c checksums
echo '8d1526fc925dc389da440c37d362bc8c7ab1d12d3d29009cc9bd05ba9cb5f540  /kepler/sdk/include/kpl/humanoid_sharedmemory/SharedMemoryDataType.hpp'|sha256sum --quiet -c -
test ! -e sdk_test && test ! -e abi_layout.so
flags=(-std=c++17 -O2 -fstack-protector-strong -D_FORTIFY_SOURCE=2 -Wall -Wextra -Werror -isystem /kepler/sdk/include)
g++ "${flags[@]}" -fPIC -shared abi.cpp -o abi_layout.so
g++ "${flags[@]}" mode9_contract_test.cpp abi.cpp -o sdk_test
if nm -D sdk_test abi_layout.so |grep -E 'shmat|shmget|sem_open|MotorApi'; then exit 3;fi
sha256sum sdk_test abi_layout.so >native.sha256
ulimit -c 0
exec taskset -c 0,1,3 ./sdk_test "$PWD"
