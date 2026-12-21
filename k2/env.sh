# Source at the root of a detached checkout. Only sets process-local variables.
export K2_ADAPTER_SHA=b4e795f32b5174141472c435888b7399d20c3e3d
adapter="$HOME/research/runtime/supersonic-$K2_ADAPTER_SHA"
export SS=/data3/zhangyibo/supersonic
export K2_XML="$HOME/research/runtime/legacy/Psi0-subtree-20261203/rl_model/resources/models/full_body/1230-URDF-version-fixed.xml"
export PYTHONPATH="$PWD/src:$adapter" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE=offline TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PY=/usr/local/anaconda3/envs/supermimic/bin/python
export CUDA_VISIBLE_DEVICES=""
export MUJOCO_GL=osmesa
test "$(git -C "$adapter" rev-parse HEAD)" = "$K2_ADAPTER_SHA" && test -z "$(git -C "$adapter" status --porcelain)" || return 2
