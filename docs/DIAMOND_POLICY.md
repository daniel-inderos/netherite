# Learned diamond-tool policy

Status on 2026-07-30: implementation and local Metal/MPS smoke complete;
acceptance training is not complete. The canonical CUDA host was unreachable
from the Mac, and the measured M4 trainer rate is not a practical substitute
for the multi-billion-tick run. No deterministic-executive result is counted
as learned-policy evidence.

## Learning contract

- `CHAIN_MODE=diamond` enables a 10-head policy: movement, look, jump,
  attack, use, craft `0..12`, interact, hotbar, and smelt.
- Policy state uses the 23-column progression ABI, 12 semantic camera planes
  (including visible iron and diamond ore), pose, time, and a 17-way learned
  frontier stage.
- Success is the conjunction `status[:,18:23] >= 1`, not acquisition of a
  single item. Survival recipes therefore require eleven natural diamond
  drops for the five tools.
- Reward reads only status, camera, pose, coal scalars, and the policy action.
  `chop_dist_coef=0` disables the old snapshot-log oracle. Reward code never
  mutates inventory, blocks, pose, or episode state.
- Reset observations contain a blank frame until the first environment step.
  That first step is sampled from the policy. There is no reset no-op or other
  scripted action.
- Frontier snapshots are captured only from live policy lanes after a public
  milestone. The deterministic executive supplies neither rollout actions nor
  learned evaluation actions.
- Best-on-t0, last, and final checkpoints each receive reward and run-metadata
  sidecars. Collapse protection stops early by default after a sustained t0
  drop, or restores the peak once with `COLLAPSE_MODE=recover`.

## CUDA acceptance training

Run on an idle RTX PRO 6000 after the CPU/CUDA/Metal gates are green:

```bash
cd ~/dev/netherite/c/magma
export UV_CACHE_DIR=/home/infatoshi/.cache/uv
export TMPDIR=/home/infatoshi/dev/nw/.tmp
CHAIN_MODE=diamond BLAZE_BACKEND=cuda BLAZE_TORCH_DEVICE=cuda:0 \
  BLAZE_DEV=0 N_ENVS=6144 T_CHUNK=32 EP_DEC=7500 EPOCHS=2 MB=8192 \
  MAX_TICKS=4e9 MAX_WALL=43200 LR=1e-4 LR_FLOOR=3e-5 \
  COLLAPSE_MODE=recover OUT_NAME=diamond_net_cu \
  CURVE_NAME=diamond_curve_cu \
  uv run --no-project --with numpy,torch,matplotlib \
  python rl/blaze/ppo_chain_cu.py 2>&1 | tee rl/out/diamond_train_cu.log
```

Expected checkpoint set:

- `rl/out/diamond_net_cu.pt` and `_reward.json` / `_meta.json`: best-on-t0
- `rl/out/diamond_net_cu_last.pt` and matching sidecars: latest periodic state
- `rl/out/diamond_net_cu_final.pt` and matching sidecars: stop state
- `rl/out/diamond_curve_cu.npy`, `.png`, and `.jsonl`: success, entropy, KL,
  clipping, LR, and curriculum telemetry

## Fidelity gates

```bash
cd c/magma
uv run --no-project --with numpy python rl/blaze/verify_cpu.py --chain \
  --chain-seed 10
uv run --no-project --with numpy python rl/blaze/verify_metal.py \
  --quick --stream chain --chain-snapshot rl/out/snaps/s2_t0.bsnp \
  --chain-actions rl/out/diamond_actions_s2.json --no-error-paths
uv run --no-project --with numpy,torch python rl/blaze/verify_cuda.py \
  --chain --chain-seed 2 --chain-lanes 64 \
  --chain-snapshot rl/out/snaps/s2_t0.bsnp \
  --chain-actions rl/out/diamond_actions_s2.json
```

Local results:

- `bash netherite_macos_sweep.sh --quick`: PASS for every native step (Java
  runtime skipped because a working JDK was unavailable)
- real magma vs CPU, established 2,058-tick cold-spawn chain: zero diffs
- CPU vs Metal, 23,306-tick diamond trace: exact state/depth/pose/inventory,
  final tools `[1,1,1,1,1]`; three edge pixels on three frames within the
  documented tolerance; SHA-256
  `914b7783d9d7ea599dd091898d2a37d60c09483a8f04a0b6e4db802399607f23`
- CUDA: not run locally; no CUDA device or reachable canonical host
- real magma vs CPU on the long diamond reference: pre-existing coal-list
  divergence at tick 5,903 on the liquid-flagged seed-2 snapshot. This is not
  reported as a pass.

## Evaluation and evidence

Run both modes in batched Blaze and real magma. Seeds 11 and 33 are held out.

```bash
cd c/magma
for mode in sampled greedy; do
  CHAIN_MODE=diamond CHAIN_NET=diamond_net_cu.pt POLICY_MODE=$mode \
    LANES_PER=64 EP_DEC=7500 \
    EVAL_JSON=rl/out/diamond_batched_${mode}.json \
    uv run --no-project --with numpy,torch \
    python rl/blaze/eval_chain_batched.py

  CHAIN_MODE=diamond CHAIN_NET=diamond_net_cu.pt POLICY_MODE=$mode \
    TRIES=5 EP_TICKS=30000 SAVE_ACTIONS=1 \
    EVAL_JSON=rl/out/diamond_real_${mode}.json \
    uv run --no-project --with numpy,torch python rl/eval_chain_rl.py
done

DIAMOND_ACTIONS=rl/out/diamond_actions_s2_learned.json \
  REPLAY_JSON=rl/out/diamond_replay_s2_learned.json \
  uv run --no-project python rl/replay_diamond_policy.py 2

DIAMOND_ACTIONS=rl/out/diamond_actions_s2_learned.json \
  DIAMOND_VIDEO_OUT=rl/out/diamond_tools_s2_learned.mp4 \
  uv run --no-project --with numpy,pillow python rl/make_diamond_video.py 2
```

Only a real-magma episode whose policy-produced status ends with all five tool
counts may supply the learned action stream and annotated video.

## Local benchmark

Apple M4 (10-core GPU), 24 GB unified memory, macOS 27.0 beta; Metal hybrid
environment plus MPS policy. One tuned PPO chunk used `N=256`, `T_CHUNK=64`,
`EPOCHS=1`, and `MB=8192`: 65,536 environment ticks in 9.7 seconds of trainer
wall time, about 0.007 million ticks/s. At that rate the prior 0.9-billion-tick
torch baseline alone would take roughly 36 hours, before the additional iron
and diamond stages. This is why the CUDA acceptance run remains required.
