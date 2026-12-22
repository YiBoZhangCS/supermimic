#!/bin/bash
# Run only the SDK packet test. The generated include stays inside the test's
# temporary directory on the controller. No running service is modified.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
[[ $EUID == 1000 && $(pwd -P) == /home/kepler/zyb/simple-1222/mode9-* ]]
sha256sum --quiet -c checksums
src=/kepler/application/daohang/kepler_K2_Control/src/locomotion/walk_control.cpp
base=/home/kepler/zyb/simple-1222/pd-d590077c5c27
echo "f7b8d14f4d93aff51d63cfe44a821e9d6848b8926d72fed82ce1c1d5d024a49c  $src" |sha256sum --quiet -c -
echo '8d1526fc925dc389da440c37d362bc8c7ab1d12d3d29009cc9bd05ba9cb5f540  /kepler/sdk/include/kpl/humanoid_sharedmemory/SharedMemoryDataType.hpp
3765babad2d6e73e00e5f7651cdb039403e48c614368769c8ae6cdc1c7bd6bf3  /kepler/sdk/include/kpl/humanoid_sharedmemory/SharedMemory.hpp'|sha256sum --quiet -c -
export TMPDIR="$PWD"
dir=$(mktemp -d "$PWD/dispatch.XXXXXX")
trap 'rm -f -- "$dir/receiver.inc" "$dir/contract"; rmdir "$dir"' EXIT
python3 -IB - "$src" "$dir/receiver.inc" <<'PY'
from pathlib import Path
import sys
text=Path(sys.argv[1]).read_text()
a=text.index("void WalkControl::EtherCAT_Command_Set_Simple()")
b=text.index("void WalkControl::init_cmd_shm()",a)
Path(sys.argv[2]).write_text(text[a:b])
PY
g++ -std=c++17 -O2 -fstack-protector-strong -D_FORTIFY_SOURCE=2 -Wall -Wextra -Werror -isystem /kepler/sdk/include -I"$dir" mode9_dispatch_test.cpp -o "$dir/contract"
if nm -D "$dir/contract" |grep -E 'shmat|shmget|sem_open|MotorApi|ec_master';then exit 3;fi
ulimit -c 0
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
unset PYTHONPATH
/home/kepler/miniconda3/envs/supersonic/bin/python -IB - "$base" <<'PY' | "$dir/contract"
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from bridge import Codec
source=Path(sys.argv[1])/"new-full-b-bend,alternate,open_close,reach_turn,shift_press,lift,wave_arc-complete-120.npz"
with np.load(source,allow_pickle=False) as z:
    q=z["target"]
if q.shape!=(4140,30) or not np.isfinite(q).all():
    raise ValueError("unexpected archived targets")
c=Codec(Path("raw"))
for target in q:
    packet=c.encode((target-c.rest)/c.scale)
    sent=np.frombuffer(packet[:672],"<f4").reshape(28,6)
    head=np.frombuffer(packet[676:],"<f8")
    if abs(np.r_[sent[:,2],head[0],head[2]]-target[c.order]).max()>1e-6:
        raise ValueError("target changed in transit")
    sys.stdout.buffer.write(packet)
PY
