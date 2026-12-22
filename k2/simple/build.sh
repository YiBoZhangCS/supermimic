#!/bin/bash
# Use the deployed header directly. No hardware APIs are linked into the codec.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
[[ $PWD == /home/kepler/zyb/* && $(realpath .) == "$PWD" ]]
export TMPDIR=$PWD
header=/kepler/sdk/include/kpl/humanoid_sharedmemory/SharedMemoryDataType.hpp
echo "8d1526fc925dc389da440c37d362bc8c7ab1d12d3d29009cc9bd05ba9cb5f540  $header" | sha256sum --quiet -c -
for pair in abi:codec observe:observe; do
  src=${pair%:*}
  name=${pair#*:}
  test ! -e "$name.so"
  g++ -std=c++17 -O2 -Wall -Wextra -shared -fPIC -I/kepler/sdk/include "$src.cpp" -o "$name.so"
done
sha256sum codec.so observe.so > native.sha256
