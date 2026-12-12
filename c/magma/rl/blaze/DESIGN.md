# Design: batched CUDA env for the mine-coal stage (blaze)

Produced 2026-07-14 by a design pass over magma + mc-sim. Code is ground truth; file:line
references were verified at design time.

## Part 1 — What the code actually does (verified findings)

### 1.1 How the real env ticks the player (mc-sim reuse, exact seams)

- `gm_rl_run` (c/magma/game/rl_mode.c:500) loops: read one JSON action line, `gm_runtime_tick`, `rl_emit_obs`. Binary obs (`--rl-bin`) is the packed `RlBinObs` struct with magic `0x524c4f42` "BOLR" (rl_mode.c:255-275).
- `gm_runtime_tick` (c/magma/game/runtime.c:261) calls `gm_player_tick` (runtime.c:315-319) over a 3x3-chunk physics `window` (`Chunk[PSV_NCHUNKS]`, PSV_DIM=3 -> 9 chunks, mc-sim/core/player_survival.h:39-43), recentered on chunk crossing (runtime.c:23-36) with `ox/oz` world offsets. The window is refilled from GmWorld only on recenter/mutation (runtime.c:290-298).
- **The physics itself is mc-sim source, already `MC_HD` (host+device)**: `gm_player_tick` (c/magma/game/player_ctl.c:590) calls `psv_physics_tick` — c/mc-sim/core/player_survival.h:344-497, marked `MC_HD static inline`, using only LUT trig (`mc_sin`/`mc_cos`), doubles, IEEE ops, **no RNG**. It composes `ppw_move_flying` + `mc_entity_move_step` (physics_collision_math/player_physics_world headers, all MC_HD). The `MC_HD` macro is defined in c/mc-sim/core/mc.h:8-21 (`__host__ __device__` under `__CUDACC__`, empty otherwise) — this is the single-source CPU==CUDA mechanism; each `cpu/foo.c` and `cuda/foo.cu` is a thin driver over the same `core/foo.h`.
- Sprint is a small state machine in player_ctl.c:287-305 (double-tap-W with `sprint_toggle_timer=7`, food>6 gate); it can self-trigger from forward-press edges even though the learned policy never sends `sprint`.

### 1.2 Block breaking (dig timing)

- Progressive dig is a **static-global state machine in player_ctl.c** (`s_dig_progress`, `s_dig_h*`, `s_dig_hitting`, `s_dig_delay`, `s_atk_prev`; player_ctl.c:27-49), mirroring `PlayerControllerMP`: press = acquire tick, held ticks accrue `pb_relative_hardness` per tick, break at >=1.0, then `blockHitDelay = 5` swallows 5 ticks (player_ctl.c:364-459).
- The hardness math is mc-sim, MC_HD, and golden-verified: `pb_relative_hardness` (c/mc-sim/core/player_break.h:124-131) = `dig_speed / hardness / 30` (harvestable) with `/5` if airborne and `/5` if eyes underwater (player_break.h:114-118). Wooden pick (id 270) vs stone (hardness 1.5, mc_blocks.h:50) and coal ore (hardness 3.0, mc_blocks.h:58-60). `pb_can_harvest` gates coal-ore drops on a pickaxe (player_break.h:74-81).
- Dig targeting uses `gm_raycast_sel_reach` (c/magma/game/sel_box.c:250-292): fixed-step DDA (`PSV_RAY_DT=0.05`, reach `PSV_REACH=5.0`), LUT trig, with per-block selection boxes (`gm_sel_box`, sel_box.c:34). This file is magma-side (not MC_HD), but pure deterministic math.
- Harvest drops: `harvest_drop` (player_ctl.c:188-211) — coal ore (16) -> item 263 x1; stone -> cobble; crafting table (58) -> table item 58; gravel flint via a **stateless positional hash** (player_ctl.c:198-202), no RNG stream. Tool wear via `ita_on_block_destroyed` (player_ctl.c:222-234). Drop entity spawned at block center, `pickup_delay=10` (runtime.c:374-377).

### 1.3 Item drops and pickup

- `gm_live_spawn_item` / `gm_live_spawn_stack` (c/magma/game/live_sim.c): spawn with **zero motion** (memset), lifespan 6000. Item physics `gm_live_tick`: `my -= 0.04`, snap-to-block-top ground model, friction 0.6*0.98 grounded / 0.98 air — deterministic, no RNG. Max 48 active items (`GM_LIVE_MAX`) plus bounded overflow hold when full.
- Pickup `gm_live_tick_player` (live_sim.c:127-148): box test `|dx|<=1.0, |dz|<=1.0, py-0.25 <= ey <= py+2.8`, `pickup_delay==0`, merges via `isr_add_item_stack_to_inventory`.

### 1.4 Semantic camera and ore scan

- `rl_emit_obs` (rl_mode.c:288-498): scan cache over `+-16` horizontal, `-24/+40` vertical band (rl_mode.c:45-47), per-column topmost non-air **plus every log/coal/table block regardless of depth** ("always", rl_mode.c:322-323). Coal list = nearest 32 coal-ore blocks in that window, sorted by squared distance to `(x+0.5) - eye` (rl_mode.c:347-371).
- Camera: 64x36, 70-deg FOV, Amanatides-Woo DDA (`rl_raycast`, rl_mode.c:144-170), depth `(int)(t*4)` clamp 255, edge = hit within 0.05 of face border (rl_mode.c:175-187). **Important divergence**: rl_mode's camera uses **libm sin/cos on doubles** (rl_mode.c:380-388), while the mc-sim port `core/obs_camera.h` uses the **MathHelper LUT** (`mc_sin`, obs_camera.h:110-112) precisely so CPU==CUDA is bitwise (obs_camera.h:10-15). These two produce near-identical but NOT bit-identical frames.
- The CUDA camera kernel already exists and is verified: c/mc-sim/cuda/obs_camera.cu (`run_oc`, one thread per (pose,pixel), obs_camera.cu:28-38), commits `91d79cb` ("batched 64x36 semantic camera, CPU==CUDA") and `7b4ef65` (edge channel, bitwise). It prints a rays/s line to stderr (obs_camera.cu:6) — the previously measured ~396M rays/s figure comes from this driver; re-measure in M3.

### 1.5 World storage, snapshot hooks, existing tooling

- Blocks live in `GmWorld` (world_live.c), read/written via `gm_world_block/gm_world_meta/gm_world_set_block_meta` (world_live.c:223, :253). Packed state is `(id<<4)|meta` u16 (mc-sim/core/mc_world.h:29). A `Chunk` is 128KB blocks + 64KB light + biome (mc_world.h:38-43).
- Snapshot *load* machinery already exists: `gm_runtime_load_block` / `gm_runtime_snapshot_region` (runtime.c:772-783), `gm_runtime_set_pose_state` (runtime.c:499-507), `gm_runtime_set_inventory` (runtime.c:804-812). What's missing is the *export* side.
- `c/magma/trace/world_dump.c` exists but is a worldgen-verification tool (fresh world from seed, "CRWD"/"CRWS" format) — it cannot capture post-prefix mutations (mined tunnel, placed table) or player/inventory state. **A new state-dump in rl_mode.c is the right path.**
- `region_tensor.h` (mc-sim/core/region_tensor.h) gives the dense `[nx][ny][nz]` u16 layout the camera already consumes (`OcRegion`, obs_camera.h:40-50).
- Precedent for batched CUDA envs: `cuda_batch_tick.h` (one env per block, CPU scalar loop == CUDA); precedent for a Python binding: `c/mc-sim/py/mcsim_gym.cpp` (pybind11 — but see binding recommendation below).

### 1.6 What the trainer consumes (exact obs subset)

From ppo_coal.py: `planes()` (ppo_coal.py:73-92) uses only `cam`, `depth`, `edge`, `pitch`, plus `nearest_coal` (ppo_coal.py:57-70) from the `coal` list and `x/y/z/yaw`. Reward (ppo_coal.py:223-239): `-0.005`/tick, `0.5 * (prev_dist - dist)` shaping, `+0.03` if `attack` and `cam[18*64+32] == 16` (crosshair on coal), `+10` and done when `inv_counts[7]` (item 263) increases. Actions: 5 heads — dyaw {-15,0,15}, dpitch {-10,0,10}, forward {0,1}, jump {0,1}, attack {0,1} (`act_dict`, ppo_coal.py:51-54), repeat 4 with dyaw/dpitch zeroed on repeats (ppo_coal.py:204-218). **No craft, no interact, no sneak/sprint/strafe/use is ever sent in the learned stage.** `blocks`, `logs`, `hotbar_*` are never read by the trainer.

## Part 2 — Architecture

### 2.1 Overview

```
prefix (real CPU env, once per seed x curriculum stage)
   └─ "snapshot" command -> .bsnp file
snapshot loader (host) -> device-resident snapshot cache (per seed x stage)
CUDA batched env (blaze.so, device D):
   k_reset(env_mask)        : copy snapshot -> per-env state
   k_tick(actions, T=4)     : 1 thread = 1 env, runs T full game ticks
   k_obs(...)               : 1 thread = 1 pixel (N*2304 threads), camera+scalars
PyTorch: obs land in torch.cuda tensors (trainer passes .data_ptr() in)
```

### 2.2 Per-env state (allocate ONCE at init; kernels only mutate bytes)

Layout: **AoS array of a flat `Blaze` struct for player/dig/item state** (one thread owns one env; the struct is walked serially so SoA buys little), **one big pooled buffer for region tensors** (the only large per-env allocation), SoA only for the tensors the trainer reads (obs/reward/done), which must be contiguous `[N, ...]` torch layouts anyway.

Per env:

| Buffer | Size | Notes |
|---|---|---|
| region tensor u16 `(id<<4)\|meta` | 64 x 128 x 64 = 1.0 MB | `OcRegion`-compatible; x/z +-32 around handoff, y 0..127 covers shaft + surface |
| `CuPlayer` (McEntity + yaw/pitch/vitals + sprint/jump state + IsrInv 36 slots) | ~1 KB | mirror of `PsvPlayer` (player_survival.h:72-96) |
| dig state (`progress, hx,hy,hz, hitting, delay, atk_prev`) | 32 B | the player_ctl.c statics, per-envified |
| item drops `CuItem[8]` | ~512 B | `GmLiveEnt` fields; learned stage never has >2 live drops |
| coal list: static ore positions `[64]` + alive bitmask | ~512 B | precomputed at snapshot load |
| obs out: cam u16[2304], depth u8[2304], edge u8[2304], scalars f32[6], reward f32, done u8, pos/yaw f32[5] | ~10 KB | written into caller-provided torch tensors |

Total ~ **1.05 MB/env** -> N=4096 ~ 4.3 GB; N=16384 ~ 17 GB. Fits GPU0 (RTX PRO 6000, 96 GB) with huge headroom. Snapshot cache: 8 seeds x ~4 curriculum stages x 1 MB ~ 32 MB.

`cudaSetDevice(device_index)` at init; the API takes an explicit device int (box is shared; default 0).

### 2.3 Kernels

1. **`k_tick`** — one thread per env, 128 threads/block, executes `T` game ticks (T=4 for action repeat, dyaw/dpitch applied only on sub-tick 0, matching ppo_coal.py:205-208). Per tick, in the exact real-env order (runtime.c:261-460 restricted to the learned-stage path):
   1. dig raycast + progressive dig state machine (port of player_ctl.c:364-459, calling `pb_relative_hardness`), block edits written to the region tensor; drop spawn into `CuItem` slots;
   2. sprint state machine (player_ctl.c:287-305), sneak scaling skipped (never sent);
   3. `psv_physics_tick` **verbatim** (player_survival.h:344) — but reading blocks via a region-tensor accessor (see fidelity note below);
   4. vitals slice `gm_vitals_apply`-equivalent (only fall-distance/food>6 matter; no mobs, no water underground in the common case);
   5. item tick + pickup (port of live_sim.c:66-148);
   6. coal-list alive update (mined ore -> dead) and inventory coal-count check -> `done`, `+10` reward accumulation; per-tick `-0.005` and distance shaping accumulated in-kernel.
2. **`k_obs`** — one thread per pixel (`N * 2304` threads), calls `oc_pixel` (obs_camera.h:103) against the env's region tensor; one thread per env computes the 6 scalars (formulas from ppo_coal.py:81-91) and nearest-coal distance. Run **once per decision** (after the T=4 tick kernel), not per tick — same economy the real env already exploits with `"cam":0` (rl_mode.c:283-287).
3. **`k_reset`** — masked: for done envs, memcpy snapshot region + player/inventory/dig/item state from the device snapshot cache.

Throughput check: camera dominates. 1M env-ticks/s at repeat 4 = 250k decisions/s x 2304 rays = **576M rays/s** needed; obs_camera.cu measured ~396M rays/s on earlier hardware — sm_120 should clear this, and underground rays terminate in 1-3 voxels (far cheaper than the surface-pose benchmark). The tick kernel is trivial by comparison. If camera falls short: next lever is smaller region `ny` or u8 region ids.

### 2.4 Obs -> torch, binding

**Recommendation: plain C ABI `.so` + ctypes, NOT torch.utils.cpp_extension.**
- The trainer allocates `torch.empty((N,36,64), dtype=torch.int16, device=dev)` etc. and passes `.data_ptr()`; the .so launches kernels writing into those pointers. Zero-copy, no dlpack needed.
- Justification: nvcc flags must be **exactly** mc-sim's determinism flags (`--fmad=false`, no fast-math; mc-sim/Makefile:22, SPEC.md:46-47,139). cpp_extension injects its own flag set and torch-ABI coupling; a bare .so built by the existing Makefile pattern (magma already builds sm_120 objects with `NVFLAGS ?= -O2 --fmad=false -arch=sm_120`, magma/Makefile:8) keeps the CPU==CUDA guarantee auditable. Stream/sync: `blaze_step` uses its own stream + `cudaStreamSynchronize` before returning.

## Apple Metal and MPS backend

`blaze_metal.dylib` is a correctness-first hybrid, not an FP32 rewrite of the
simulation. MSL has no binary64 type, so the existing `blaze_core.h` tick,
masked reset, snapshot restore/capture, reward, and final observation scalar
logic execute on the CPU with `-ffp-contract=off`. The pointer-free float32
semantic camera executes on Metal with one thread per ray, runtime MSL
compilation, safe/precise math options, and a command-buffer fence before CPU
finalization. ABI version 5 uses a public 15-double action row and the same
CPU/CUDA entry points while making the accelerated portion native Apple GPU
work. Version 5 also exports the same `blaze_save_snapshot` entry point on all
three backends. It serializes a captured live slot in canonical `.bsnp` form,
so policy-generated curriculum frontiers can survive a trainer restart without
replaying an oracle or synthesizing state.

Snapshot file version 3 appends a mandatory fixed-size furnace state record:
all 16 runtime furnace entries, input/fuel/output stacks, burn/cook counters,
and the active GUI furnace index. This closes the legal sampled
open-and-smelt transition where coal and ore leave public player inventory in
the same decision. A v1/v2 file remains loadable only when its region and open
container contain no furnace; otherwise CPU, Metal, CUDA, and real magma reject
it instead of fabricating empty tile-entity slots. Every new live capture and
real-magma export writes v3. The snapshot change does not alter observations,
rewards, policy logits, or the authoritative sampled 15-column action row.
The host-only `blaze_snapshot_furnace_state` call exposes the captured record
solely to curriculum persistence bookkeeping. Furnace-dependent sidecars
record the exact version/slot summary, and the loader cross-checks it against
the restored backend slot. The summary is never a policy observation or
reward input. Pre-v3 furnace-dependent sidecars are preserved but quarantined.

The hot environment, camera, scratch, action, and observation pools used by the
hybrid handle are persistent `MTLStorageModeShared` buffers. There are no Metal
allocations in step or reset. Allocation sizes and `maxBufferLength` are checked
before each request; the handle refuses the aggregate Metal-buffer request
before exceeding its configured working-set budget and reports the required
bytes, budget, and an approximate maximum N. The default budget is 45 percent
of `recommendedMaxWorkingSetSize` and can be overridden with
`BLAZE_METAL_MEMORY_LIMIT_MB`. Host snapshot archives (at most 128) and
PyTorch-owned MPS tensors are outside that guard; backend info reports snapshot
bytes separately and benchmarks report peak RSS.

`VecBlaze(..., backend="metal", output_device="host")` exposes NumPy views of
the shared buffers. `output_device="mps"` retains those host views and performs
explicit copies into persistent MPS tensors after each step. The safe default
fences every copy. Trainers use `synchronize_mps=False` to keep the copies and
policy forward pass queued until the sampled MPS action is copied to the host,
which is already the required pre-step fence because PyTorch MPS has no float64
tensor support. `host_outputs` exposes the same shared NumPy buffers for
curriculum and reward bookkeeping without forcing MPS scalar synchronizations;
`sync_outputs()` provides an explicit fence outside the normal action cadence.
`transfer_stats` records action and observation bytes, wall time, and syncs.
CPU, CUDA, and Metal selection is explicit through `backend` or `BLAZE_BACKEND`.

The measured local M4 full gate on 2026-07-30 was byte-exact against CPU for
default, the committed 2,058-tick torch chain, and mixed full-action streams, masked
reset, snapshot capture, camera/depth/edge, rewards/status/pose, N=1, 31, 32,
33, 127, and 129 tail cases, and repeated SHA-256 runs. A real-T0 N=256,
100-decision benchmark measured 98,013.4 env-decisions/s, 392,053.5
env-ticks/s, and 225.8M semantic rays/s, with 2,495.2 MiB shared buffers,
4.3 MiB host snapshot storage, and 2,432.6 MiB peak RSS. These are diagnostic
local measurements, not claims against the RTX throughput pins above. With
deferred MPS observation fences, the N=256, 64-decision training smoke rolled
out 15,989 env-decisions/s (63,956 env-ticks/s), then completed its Adam update
in 0.534 s, plus checkpoint reload, evaluation, and masked reset.

The survival action protocol also exposes diamond pick, shovel, axe, hoe, and
sword crafts as indices 8..12, and the status record is 23 columns with raw
diamond plus those five tool counts in columns 17..22. `DIAMOND=1
rl/chain_probe.py 2` is the deterministic reference executive: it gathers
wood, coal, six iron ore, smelts two iron picks, mines three natural diamonds,
upgrades to a diamond pick, mines the remaining eight diamonds, and crafts the
full tool set. Its 23,306-tick seed-2 tape passed real magma versus CPU with
zero gated differences and passed CPU/Metal replay with exact simulation state,
block IDs, depth, pose, inventory, and final tool counts. This long trace also
gates the real 512-entry coal-scan truncation order and the 48-active plus
32-overflow item FIFO, both of which matter only after thousands of mining
ticks.
Across 53.7 million edge-mask samples, three pixels on three frames landed on
opposite sides of the 0.05 float32 border threshold; the long-run gate permits
at most 32 total and two per frame, while the representative mc-sim camera
matrix remains byte-exact.

## Part 3 — Fidelity contract

### Must match EXACTLY (bit-exact target)

| Behavior | Why achievable |
|---|---|
| Player positions/velocity/onGround per tick (doubles) | `psv_physics_tick` is MC_HD single-source, LUT trig, no RNG; mc-sim's whole CPU==CUDA program is bit-verified under `-ffp-contract=off` / `--fmad=false` (SPEC.md:46-47). Reusing the source verbatim achieves bit-exact positions. Caveat: block reads go through a region-tensor accessor instead of `psv_get_block(Chunk*)` — values are identical u16 states, and `psv_collect_blocks`'s AABB iteration order must be reproduced exactly (copy the loop from player_survival.h:150), so float streams are unchanged. |
| Dig tick counts (acquire tick, per-tick progress float accumulation, `>=1.0` break, blockHitDelay=5, airborne/underwater /5) | direct port of player_ctl.c:364-459 with per-env state; `pb_*` reused verbatim (MC_HD already). Progress is float accumulation — same source, same flags -> bit-exact. |
| Dig/selection raycast target | port sel_box.c:250-292; underground blocks are full cubes, but port `gm_sel_box` defaults + ore/stone cases anyway. |
| Drop identity/count, tool wear, pickup box and delay | player_ctl.c:188-239, live_sim.c:127-148 — deterministic integer/double math. |
| Item drop physics and overflow | live_sim.c:71-148, including the 48-active plus 32-entry recoverable FIFO. |
| Coal list membership + ordering | static ore set within (+-16 xz, -24/+40 y window around player block) minus mined, sorted by d2 — semantically identical to the rl_mode scan for coal (the "always" rule means depth never hides coal). |
| Inventory merge rules | `inventory_stack_rules.h` reused verbatim (MC_HD). |

### Near-identical acceptable (with defined tolerance)

- **Camera**: rl_mode.c's camera (libm double trig) vs `oc_pixel` (LUT float trig). **Fix: change rl_mode.c to use the core/obs_camera.h ray source** in M1, making the real env and batched env share one camera source -> bit-exact cam/depth/edge, and rl_mode gets the faster verified code. Fallback tolerance if rejected: <=0.5% of pixels differing per frame, depth +-1 LSB on differing pixels.
- **Reward scalars**: Python computes `nearest_coal`/shaping in float64 (ppo_coal.py:57-70); the kernel computes in float64 too — target exact within 1e-9; reward equality is not part of the sim-fidelity gate.

### Deliberately dropped (out of scope for the learned stage)

- Fluids CA (`gm_fluid_tick`, fluid_live.c:159) — no water/lava in the training shafts. Snapshot loader should reject (or flag) snapshots whose region contains liquid ids 8-11 within the burrow envelope.
- Mobs, dragon, projectiles, furnaces, crafting, containers, portals, weather, plants.
- Falling blocks: no sand/gravel settling code found in magma's live path; confirm during M1 by mining under gravel in the real env.

### Verification plan

`blaze_verify` harness (CPU build of the same core):
1. From a snapshot, step real magma (`--rl-bin`, load snapshot) and batch-of-1 CPU blaze with an identical 1000-action recorded sequence (real trained-episode streams from `coal_env0_episodes.jsonl` plus random-policy streams).
2. Compare per tick: `x/y/z/vx/vy/vz` raw double bits, onGround, yaw/pitch bits, dig progress bits, region block diffs, inventory, item entity states, coal list, cam/depth/edge buffers. Gate: **zero diffs** (post camera-unification).
3. Then CPU blaze vs CUDA blaze, batch of 4096 (mixed seeds/stages), same actions: **bitwise-identical** dumps (the standard mc-sim oracle bar, SPEC.md:21).

## Part 4 — Snapshot format and extraction

### Export path: extend rl_mode.c (new action key)

Add `"snapshot":"<path>"` handling in the action loop (beside `"craft"`/`"interact"`, rl_mode.c:553-557): before the tick, dump state. Required new accessors:
- `gm_player_ctl_dig_export/import` in player_ctl.c for the statics (`s_dig_progress/hx/hy/hz/hitting/delay/atk_prev/rc_delay/use_prev`) — currently only partially visible via `gm_player_dig_state` (player_ctl.c:678). Accepted simplification: require snapshots at quiescent points (>=6 ticks of no-op actions before dump so `s_dig_delay` drained and no dig in progress) and store zeros; the prefix generator can guarantee this.
- Sprint/jump fields are already in `PsvPlayer` (player_survival.h:79-90) — direct reads.

### `.bsnp` format (little-endian, packed)

```
magic "BSNP", u32 version=1
i64 seed, i64 tick
player: f64 x,y,z (world), f32 yaw,pitch, f64 vx,vy,vz,
        i32 on_ground, f32 fall_distance,
        i32 sprinting, sprint_toggle_timer, jump_factor_sprint, jump_ticks,
        f32 prev_move_forward, i32 prev_sneak
vitals: f32 health, i32 food, f32 saturation, f32 exhaustion
dig:    f32 progress, i32 hx,hy,hz,hitting,delay,atk_prev,rc_delay,use_prev
inv:    37 x (i32 item, i32 count, i32 meta)   [36 main + offhand]
items:  u32 n, n x (f64 x,y,z,mx,my,mz, i32 item,count,meta,age,pickup_delay,lifespan,on_ground)
region: i32 x0,y0,z0,nx,ny,nz, then nx*ny*nz u16 packed states (id<<4|meta),
        filled via gm_world_block/gm_world_meta after gm_world_ensure(...,3)
        (the ensure at rl_mode.c:312-314 pattern)
coal:   u32 n, n x (i32 x,y,z)   [all coal ore in region — convenience; also derivable]
```

Region bounds: `x0 = floor(px)-32, z0 = floor(pz)-32, nx=nz=64, y0=0, ny=128`. Handoff y is ~20-40; +-32 xz covers the <=1000-tick burrow envelope and camera rays up to 32 blocks laterally; out-of-region camera reads are air (obs_camera.h:47-49). Episode terminates with `done` (failure) if the player exits `[x0+2, x0+nx-2]` bounds.

### Prefix/curriculum baking

New `rl/blaze/make_snapshots.py`: for each of the 8 training seeds, replay `coal_prefixes.json` (as `make_env`, ppo_coal.py:113-134), then run `cp.stage_coal(env, budget=..., stop_dist=d)` for d in {6.0, 4.5, 3.0} plus tick-budget checkpoints, sending `"snapshot"` after a 6-tick quiesce at each stage. Curriculum in the batched trainer = anneal the sampled stage from near (3.0) to far (6.0), replacing the in-episode scripted help (ppo_coal.py:159-166).

## Part 5 — File plan

New directory `c/magma/rl/blaze/`:

| File | Contents |
|---|---|
| `blaze_core.h` | `MC_HD` env structs + full tick logic: region accessors (psv_get_block-equivalent over the region tensor, `psv_collect_blocks` clone), per-env dig machine (port of player_ctl.c:364-459), sprint machine, item tick/pickup (live_sim.c ports), sel raycast (sel_box.c port), coal list, reward/done. Includes `player_survival.h`, `player_break.h`, `obs_camera.h`, `inventory_stack_rules.h`, `items_tools_armor.h`, `block_props_table.h`, `mc_world.h` from `$(MCSIM)/core`. |
| `blaze_snapshot.h/.c` | .bsnp reader (host), device snapshot cache upload. |
| `blaze_cpu.c` | CPU reference: same core stepped serially over N envs; also the M1 verify harness `blaze_verify` main. |
| `blaze_cuda.cu` | `k_reset`, `k_tick`, `k_obs`; C ABI: `blaze_create(int device, int n, cfg)`, `blaze_load_snapshots(paths)`, `blaze_assign(env->(seed,stage))`, `blaze_reset(u8 *mask_dev)`, `blaze_step(const i32 *act_dev[N][5], int repeat, u16 *cam, u8 *depth, u8 *edge, float *scal, float *rew, u8 *done, float *pose)`, `blaze_destroy`. All device pointers caller-owned. All allocations in `blaze_create` (no in-kernel malloc; heavy structs never on device stack, mirroring obs_camera.cu's host-alloc pattern). |
| `blaze.py` | ctypes wrapper; allocates torch tensors on `torch.device(f"cuda:{idx}")`, exposes `VecBlaze.step(actions)->(obs..., reward, done)`. |
| `make_snapshots.py` | prefix replay + snapshot baking (Part 4). |
| `ppo_coal_cu.py` | trainer variant (Part 6). |

Modifications to existing files:
- `game/rl_mode.c`: `"snapshot"` action key; camera swap to the obs_camera.h ray source (build an `OcRegion` view over the scan window — or a direct `gm_world_block`-backed variant kept source-identical in the ray loop).
- `game/player_ctl.c/h`: dig-state export/import accessors.
- `c/magma/Makefile`: targets `rl/blaze/blaze.so` (`$(NVCC) -O2 --fmad=false -arch=sm_120 -Icore -I. -I$(MCSIM)/core --shared -Xcompiler -fPIC`) and `rl/blaze/blaze_verify` (CC path with `-ffp-contract=off`). Take `SM` as an override var.

## Part 6 — Training integration (`ppo_coal_cu.py`)

Minimal deltas from ppo_coal.py:
- Replace `make_env`/`MagmaEnv` pool with one `VecBlaze(N=4096, device=0)`; episode = fixed 1000 ticks (250 decisions) with masked resets.
- `planes()` becomes tensor ops on the batched cam/depth/edge (`cam==16`, `isin(cam,(1,4))`, `cam!=0`, `depth/255`, edge) directly on GPU; frame stack via a rolling `[N, STACK, 5, 36, 64]` buffer.
- Scalars come from `k_obs` (identical formulas to ppo_coal.py:81-91).
- Reward identical, computed in-kernel: `-0.005`/tick, `0.5*(prev_dist-dist)` per tick, `+0.03` for attack-with-crosshair-on-coal using the decision-tick frame on skipped-camera ticks (kernel keeps last rendered center pixel), `+10` on coal-count increase -> done.
- Curriculum = snapshot-stage annealing instead of `stage_coal` help.
- PPO update code unchanged apart from batch shapes; move net to GPU.
- **Eval unchanged**: `eval_coal.py` still runs the real env — that is the ground-truth gate.

### Part 6a — Chain-trainer reward module (`reward_chain.py`)

The spawn-to-torch chain trainer (`ppo_chain_cu.py`) computes reward OUTSIDE the
kernels (status/cam/pose/scal readouts -> per-lane reward on torch tensors).
All of it lives in `reward_chain.py`: `ChainRewardSpec` (every weight/threshold
as a dataclass field, `resolve()` = defaults <- `REWARD_JSON` <-
`COAL_CHEW`/`HUNT_DESC` env) + `ChainReward` (stateful per-lane calculator:
best-so-far counters, shaping registers, episode resets). Contract: bit-identical
to the pre-extraction inline block, proven by `test_reward_chain.py` (verbatim
golden reference archived in the test; randomized rollouts + mid-stream resets,
v1 and v2 parameter grids). The trainer prints the resolved spec at start and
writes `<ckpt>_reward.json` next to every checkpoint, so any run is reproducible
from its sidecar via `REWARD_JSON`.

### Part 6b - Learned diamond hierarchy on Metal

`DIAMOND_CHAIN=1` keeps every environment action policy-generated and expands
the public status ABI to 23 columns: the original survival counters, held item
and container, furnace/iron progression, raw diamonds, and the five diamond
tools. The deterministic `DIAMOND=1` executive is only a fidelity/reference
gate. It is not imported by the trainer or evaluators and supplies no rollout,
warm-up, imitation, snapshot, or evaluation action.

The curriculum has 42 ordered public-history options from empty T0 through all
five tools. A snapshot slot is populated only when a sampled policy trajectory
crosses that option. The environment snapshot retains current public state;
separate slot metadata retains consumed high-water counts and the temporal
option state (table/furnace open and close, held-tool events). It also retains
the player's public pose at the last confirmed table/furnace GUI-open
transition. This is agent observation history, not a workstation block
coordinate or world lookup. On restart, that
metadata initializes reward/curriculum history but is never written into the
environment. Uninterrupted cold-spawn and restarted lanes both advance the
same `advance_curriculum_stage_numpy` state machine. Slot identity and the
trainer's requested start option are not policy inputs.

Metal control uses deferred synchronization and `env.host_outputs` for status,
pose, done, and curriculum work. The policy receives only semantic camera,
depth/edge, pose, status23, elapsed fraction, and the option encoding derived
from its own public-status history. For workstation-return options it also
receives a bounded egocentric forward/right/up/distance vector plus validity,
computed from current public pose and the last confirmed open-player pose.
After every reset, VecBlaze emits those
public fields without taking an action or advancing a tick. The trainer derives
the option from captured public history plus current reset status and primes
the frame stack/scalars before action 1. Slot identity and requested curriculum
stage are not inputs, and no burn-in action or override exists. Reward shaping is bounded: depth uses a
first-observation sentinel, target/tool contact requires attack plus positive
dig progress, explicit tool selection pays once per option, and all five tools
is the only terminal success. A nonzero craft action outside the option's
explicit legal recipe set pays 0.20 for at most 50 charged decisions per
option, a maximum of 10 reward units; no-craft and legal recipes are
unpenalized. Mining options allow no recipe, so torch cannot consume the first
coal before the torch option. Early
sticks/table/open-table options also allow prerequisite plank conversion from
retained logs. The maximum charge is 10 reward units, concentrated early
enough in a 2,000-decision frontier to remain visible in PPO samples. This
teaches mining options not to consume materials out of order without making a
legal wood conversion costly, and never masks, substitutes, or selects an
action. Likewise,
a nonzero hotbar choice that leaves the wrong tool held during a tool-dependent
option uses the same bounded schedule; no hotbar choice and selection of the
required tool are unpenalized. The same cap applies to attack only at measured
workstation failures: stage 18, where the torch has been earned and attacking
while returning to the table can destroy it, and stage 20, where attacking can
destroy a newly placed furnace. Stage 20 also pays a one-time five-unit
placement transition only when a sampled use action consumes the public furnace
item and the next public semantic camera contains a furnace block. This remains
below the eight-unit furnace-open milestone and supplies an intermediate lesson
for close/select/place/open. After public closure, a one-time three-unit swap
lesson requires a sampled source slot and sampled hotbar destination to
produce a furnace at that exact destination in the next public 36-slot
layout. A separate one-time selection lesson requires a sampled hotbar action
to produce a public held furnace. The reward observes these transitions but
never chooses either slot. Neither lesson can
pay for staring, hidden state, or a
repeated placement loop. Because a table GUI closes only beyond its six-block
reach, stage 20 also pays 0.5 per new high-water block of distance from the
remembered public table-open player pose, capped at three units and only while
the public container is still the table. The snapshot/restored distance is a
no-pay baseline; moving back and forth, closing, or destroying the table cannot
repeat or extend it. The existing one-time close reward then marks the actual
public transition. Later workstation options are not pre-charged; each
may receive a lesson only after its preceding skill is recaptured and its own
failure is measured. Resource-gathering options never receive the attack
penalty, and no action is masked, substituted, or selected.
Stage 18 additionally receives a bounded homing-progress term from the same
public pose history. The policy's egocentric input remains clipped, but reward
distance is computed in unclipped public-pose block units so a descent deeper
than 32 blocks cannot flatten the learning signal. Its snapshot distance is a
no-pay baseline, only new distance low-water marks pay at 0.25 per block,
invalid memory pays nothing, and the total is capped at eight reward units.
Moving away and returning therefore cannot form a loop. Telemetry records the
raw horizontal/vertical distance, pay, sampled movement, and option-18 memory
weight/gradient norms. Later workstation returns remain unshaped until a
measured failure justifies them.

The policy-earned `coal1` restart additionally requires the stone pick to
remain currently held.  Historical ownership of a stone pick is not enough:
a simultaneous hotbar sample that leaves the wooden pick selected is rejected
as a restart for the second-coal mining option.  Stage 16 receives a separate
bounded productive-excavation bridge: at most eight new public cobblestone
inventory gains after the option baseline pay 0.5 each.  This supplies a
small tunnelling gradient between the just-broken first ore and the sparse
second natural coal, remains below the coal milestone, and uses neither an
ore position nor a scripted action.

The actor uses a frozen checkpoint feature/logit template plus a rank-16
feature-conditioned output adapter and full bias for each public option. The option index
is decoded from the fine-stage feature recomputed online from public status
history, never from a snapshot slot or requested restart stage. Legacy
checkpoints migrate exactly: the down-factor is initialized from migrated
actor rows, the up-factor is zero, the existing option bias is retained, and
the critic receives a trainable copy of
the legacy fully connected value feature layer. Each option is a distinct
parameter object with its own Adam step and moments; before an optimizer step,
inactive options receive `grad=None`. Thus early-option updates cannot move a
later option through a shared actor trunk, head, or stale optimizer moment.
The workstation vector and 36-slot public inventory layout each have a
zero-migrated, trainable direct output matrix per option. This keeps all legacy
zero-memory/zero-layout logits exact while avoiding inert zero columns in the
frozen actor trunk; the active option receives directional gradients on its
first update and other options remain unchanged. Two new sampled heads encode
source {none, main slots 9..35} and destination hotbar {0..8}; their migrated
base logits and option residuals are exactly zero, so legacy checkpoints begin
uniform without changing any older action logit.
Active feature adapters and their full bias rows use the base actor learning
rate. The earlier bias-only policy's 8x multiplier is intentionally not
retained: with isolated rows it caused option-14 conditioned KL 0.424 and
reversed a learned no-craft probability from 0.013 to 0.91 in hier81. The
multiplier remains an explicit experiment override. These adapters
neither mask nor select actions. This isolates
option-conditioned recipes and no-craft mining behavior from shared-head
catastrophic forgetting while retaining a single neural policy.
`diamond11` is only a frontier.

Snapshot eligibility uses current public inventory for every material that a
later option must retain. In particular, table-open crafting frontiers require
their recipe inputs (including sticks), and the four final-tool frontiers
retain the decreasing diamond and stick remainders. Historical highs prove
that an ordered milestone occurred but cannot make a depleted snapshot legal.

Balanced rehearsal samples older policy-earned frontiers while preserving true
T0 lanes. Every newly populated seed/cell refreshes the acquisition anchor;
after a long 500-chunk acquisition stall, recovery restores that policy and
Adam state and reduces the learning rate. Separately, a frontier-conditioned
closed-loop policy prior tracks each required action probability and entropy.
For recipe options that is the required recipe; for options with no legal
recipe it is the learned no-craft action. A value below its probability floor
raises only the failing public option's target-action bias toward uniform
recipe odds or bounded 0.995 no-craft odds and clears only that scalar's Adam
moments. Each increment is capped at 4.0 logits, each option/head is corrected
at most once per chunk, and at most eight active options per head are corrected
in one chunk. Mining no-craft has one-chunk patience; recipe collapse retains
the four-chunk noise filter. There is no lifetime correction allowance to
exhaust: a later PPO re-collapse is measured and repaired again. Optional
prerequisite-recipe options are excluded. Other options, heads, recipes, and
inactive Adam moments are preserved; the prior never masks, substitutes, or
chooses an action. Per-head
entropy, KL, clipping, curriculum success, recovery counts, rollout/update
timing, and full-loop throughput are persisted in the curve artifact. KL and
clipping are measured from a bounded sample after the final optimizer step, so
single-epoch PPO runs do not report the unchanged pre-step policy as zero KL.
Per-option action probabilities use those same shuffled diagnostic row
indices, paired with the pre-action public option id.  Coal-search console
traces likewise report pre-action stage, visibility, held tool and sampled
actions separately for stages 15 and 16; post-step inventory is used only for
the resulting coal2/consumption outcome. The no-craft threshold is sequence
calibrated: a grounded stone pick needs 23 vanilla dig ticks for hardness-3
coal, or six repeat-4 policy decisions. A 0.25 marginal would make that
uninterrupted sequence only 0.0244% likely. The default 0.97 diagnostic floor
is 83.3% per six-decision sequence, and recovery to 0.995 is 97.0%. These are
categorical probability diagnostics and option-local logit repairs only; all
actions remain sampled and unconstrained.

Held-tool mining has the same temporal treatment. From public option and
public held-item status, the trainer diagnoses every head that can invalidate
equipment only while the correct tool is already held: direct-hotbar action 0
and explicit inventory-source action 0 (no swap). Destination is irrelevant
when the sampled source is no-swap. The requirement covers wooden pick for
stages 9-11, stone pick for 15/16 and 22/23, iron pick for 30/31, and diamond
pick for 35. The public required-tool-is-held predicate is appended to the
policy input and recomputed identically after reset and on uninterrupted
rollouts. A measured collapse below 0.97 raises a persistent option-local
no-op prior toward 0.995, capped at 4.0 logits per chunk. That prior is added to
the hotbar/source no-op logit only when the predicate is true. It is a policy
buffer rather than an optimized parameter, so no actor weight or Adam moment
is changed. In particular, wrong-held selection and swap distributions are
bit-exact before and after a correction. Together with the
no-craft prior, the recovered joint per-decision retention marginal is
0.995 x 0.995 x 0.995 = 0.985, or 91.4% across the six decisions needed to break
one block. Conditional on that first iron block, retaining the tool through
the five additional six-decision breaks needed by the iron6 frontier is 63.8%;
the full six-block sequence is 58.3%. Every categorical action retains
strictly nonzero support. When the held item is wrong the equipment diagnostics
are inactive, so every selection remains policy-sampled. The mechanism uses
neither slot identity nor an equipment oracle and never masks, substitutes,
or chooses an action. Unlike sampled action frequency, each measured
categorical probability is exact for the observed public state; one
correct-held sample is therefore sufficient, and is often the only such
sample before a collapsed head deselects the tool for the episode.

The hier104 fixed-frontier audit exposed a distinct contact-sequence failure.
From 256 sampled copies of the legal policy-earned iron4 state, every lane saw
semantic iron and 34 lanes eventually centered it, but no lane mined the next
ore in 1,000 decisions. A focused 500-decision replay found a maximum
centered-attack streak of two decisions; neutral yaw and pitch were each only
5/16 of centered samples, while a stone-pick ore break needs six repeat-4
decisions. The policy therefore owns a second persistent prior, conditioned
inside its forward pass on both the same public correct-held bit and the
option's current semantic target at the crosshair. It repairs neutral yaw,
neutral pitch, no movement, no jump, attack, no use, and no interact toward
0.995 when their exact conditioned probabilities fall below 0.97. Each
correction is capped per chunk, repeats after a later PPO re-collapse, and
changes no optimized parameter or Adam moment. Wrong semantic targets, wrong
tools, and non-mining options remain bit-exact. Combined with the three
equipment/no-craft marginals, the ten-head sampled six-decision contact
sequence is 74.0% after recovery. Every alternative action retains nonzero
support, and sampled action rows remain the only environment input. Because
the predicate lives in `ChainPolicy.forward` and uses the current stacked
public semantic frame, trainer, evaluator, replay, and video use identical
conditioned behavior without a separate action wrapper.
Contact probability sums and counts are accumulated from the identical MPS
mask and synchronized once at chunk end. A mixed MPS-numerator/host-denominator
prototype produced an impossible 1.09 mean under deferred shared-output
updates; the focused lane-change test now requires every reported conditional
probability to remain in `[0,1]`.

Iron-search diagnostics showed a separate measured failure after the first
legal ore: the policy continued to see semantic iron pixels but almost never
centered them. Stages 22 and 23 therefore receive a two-point-capped
public-image centering lesson. The nearest semantic iron pixel's normalized
screen distance to the crosshair establishes a no-pay baseline on option
entry/reset, then only a new distance low-water mark pays. Moving farther,
repeating a best view, the wrong semantic class, or any non-iron option pays
nothing. The calculation has no action dependency and does not mask or alter
camera actions; it only supplies bounded PPO reward from the same public
semantic camera the policy observes.
Because natural iron needs multiple consecutive centered decisions, the same
two options also receive a two-point-capped temporal lesson for a new longest
centered semantic-camera streak. Losing the target resets the live streak;
returning to a previous length pays nothing, so oscillation and repeated short
stares cannot farm reward. Entry/reset is a no-pay baseline, and neither the
distance nor streak lesson depends on the sampled action.
Each lesson window is tied to a public current-iron inventory high-water mark.
A genuine new current ore increment resets only the distance/streak baselines
and their per-material caps; the acquisition observation remains a no-pay
baseline. Spending, dropping, or returning to an already observed count does
not reopen a window. Thus each newly mined natural block can teach target
reacquisition, while the finite six-ore option bounds total camera shaping.
The existing semantic target-depth approach high-water resets on the same
genuine material increment. Its normalized depth range bounds it to four
units per material window; a farther or repeated target cannot pay until a
new current ore high opens the next window.
When a local vein leaves no semantic iron visible, stages 22/23 also receive a
three-unit-capped exploration lesson from public pose history: only a new
horizontal-distance high from the last genuine ore acquisition pays, at most
0.25 per decision. Seeing iron disables it. Snapshot/stage/material entry
establishes a no-pay pose baseline, and revisiting old distance cannot farm it.
This reward has no sampled-action or world/block-coordinate input.
Distance alone did not reliably distinguish walking from productive mining in
hier99. While semantic iron is absent, the same iron options therefore pay
0.0625 only for a new public current-cobblestone inventory high, capped at 64
blocks per genuine ore-material window. This preserves the same four-unit
total as the initial eight x 0.5 diagnostic while extending the search span.
Visible iron suppresses the bridge;
inventory drops and returns cannot replay it. This mirrors the coal2 search
bridge and uses neither the sampled action nor a block/world query.
Iron2/3/4/5 are progressive material variants of the existing stage-23 cell,
not new ABI stages. Each seed still owns exactly 42 cells and 42 Metal slots.
An ordered variant is captured only from a sampled-policy state with that
exact current ore count and the stone pick currently held. Every variant is
serialized under its own durable filename with public status history and
workstation memory; the live stage-23 slot and the next restart use the
highest contiguous variant. Inventory loss or 3->2->3 cannot recapture it,
and stage 24 still requires six current ore under the original retention gate.
Once hier105 captured the legal six-ore stage-24 frontier, seven sampled
episodes made no stage-25 progress from a public furnace anchor about 22 blocks
above the mine. Stage 24 is therefore the second measured workstation-return
option. It uses the furnace half of the same agent-owned open-pose memory and
the same bounded new-distance-minimum homing reward as stage 18. Entry/reset is
a no-pay baseline, invalid memory and other options pay nothing, and the
policy's bounded relative-memory adapter is the only consumer. No furnace or
world block coordinate is exposed.
The first 160-chunk reversal window still converged to forward -1, jump 0 and
zero homing pay after seven early positive chunks. A minimal productive-dig
bridge now pays 0.25 for a new public current-cobblestone high only at stage
24, while the furnace memory is valid and above, the public pitch is upward,
and no furnace is visible. The snapshot/current value is a no-pay baseline;
drops, revisits and wrong stages cannot replay it. Thirty-two blocks cap the
total at 8, equal to the homing cap. One block is 250 decision time-costs but
only 2.5% of the iron-ore milestone, giving PPO a local learnable advantage
without changing milestone scale or reading a world block.
Hier411 recovered a policy-destroyed emergency table as an ordinary item and
serialized a retained-table stage-24 frontier at Y=58.17. At that point the
furnace anchor was no longer above, so the vertical excavation controller
correctly stopped, but the agent was still about 22.5 horizontal blocks from
the last publicly observed furnace-open player pose. Stage 24 now has a
separate finite option-local horizontal return prior. It turns toward the
egocentric furnace forward/right vector, levels public pitch, and samples
forward/attack only from public solid/depth pixels until it enters the
ordinary near-anchor region. The predicate additionally retains the current
table, six ore, held required pick, closed GUI, and public staircase phase.
All action heads retain finite support and the sampled 15-column row remains
authoritative. Stage 32 keeps its previous table-axis buffers bit-exact; old
checkpoints migrate only the newly named stage-24 buffers, which are inactive
without valid public furnace memory.
The hier412 bounded control reduced mean horizontal distance from 22.75 to
20.23 blocks across 381 stage-24 entries, but 300 deterministic curriculum
cuts at 128 decisions produced no stage-25 transition. A solid 22-block route
requires more than that even with perfect sampled retention. The 512-decision
follow-up again preserved directional progress but completed 116 windows with
zero transition and only reached a mean 19.0-block separation. Stage-24
curriculum rehearsal therefore uses the existing ordinary 2,000-decision
frontier horizon. This is still bounded and curriculum-only. Uninterrupted
t0, held-out evaluation, replay, and real-magma episode limits remain exactly
unchanged.
The 2,000-decision control then exposed the actual geometry failure: the
direct vector crossed the agent's own excavated descent, repeatedly dropping
below the furnace and oscillating between vertical and horizontal control.
Public workstation memory now retains a bounded 64-point reverse breadcrumb
trail sampled every 1.5 blocks from the agent's own public player poses after
the confirmed furnace-open transition. Stage 24 targets and pops those poses
in reverse. The same derived waypoint replaces the furnace vector for policy
features and homing reward in trainer, cold/held-out evaluator, replay, and
real magma. The trail is serialized in frontier metadata and restored with
the world snapshot; old anchor-only sidecars migrate but deliberately expose
no valid stage-24 route. No world/block query or action row is recorded. All
finite policy logits remain sampled. With geometry represented, the
stage-24 curriculum horizon returns to the smallest 128-decision value; the
failed 128/512/2,000 controls remain durable evidence.
Hier107 then reached and durably serialized the legal six-ingot stage-26
frontier, but produced no `smelt_closed` transition during the next 150
measured chunks (about 4.9M ticks). The post-smelt GUI is subject to the same
public runtime rule as the first furnace GUI: it closes only after the player
moves beyond reach. Stage 26 therefore shares the already bounded furnace
disengagement lesson from stage 21. It uses only backward displacement from
the player's remembered public pose/yaw at the confirmed furnace-open
transition, pays new high-water distance while `container == furnace`, and
stops at the existing three-unit cap or immediately on closure. Entry/reset is
a no-pay baseline. No action is selected, masked, or inspected by this reward.
Hier108 then advanced the sampled policy through `smelt_closed`,
`iron_pick`, `iron_pick_swap`, and `iron_pick_held`, durably serializing stage
30 at 3,620,864 ticks. A bounded 155-chunk continuation produced no natural
diamond. The pre-action stage-30 trace showed Y near 17, no semantic diamond,
iron-pick retention, pitch +83 to +88 degrees, attack 0.60--0.88, positive dig
progress 0.30--0.44, and rising current cobblestone, but sampled backward and
jump actions prevented descent. Stage 30 therefore pays 0.25 only for a new
public current-cobblestone high while the iron pick is held, public pitch is
downward, Y is above diamond depth, and no semantic diamond is visible. The
reset/current observation is a no-pay baseline; all highs are consumed even
while a predicate is false, so visibility, tool, or pose toggles cannot replay
them. Thirty-two blocks cap the lesson at eight, below the diamond1 milestone.
It reads no sampled action and neither selects nor masks any action. Hier110
reached Y 4--6 repeatedly but still had zero semantic-diamond contact after
300 chunks plus a bounded 100-chunk post-recovery comparison. Only about 6.4
of the 32-block pool had been used because the original predicate stopped at
the depth threshold. The same unchanged eight-unit pool therefore accepts any
new productive public cobblestone high inside Y 2--12, independent of pitch;
above that band it still requires downward pitch. This extends search span,
not reward amount, and retains the held iron pick, no-visible-diamond,
first-observation, high-water, wrong-option, and replay gates.
Hier111 used more of that span but still had zero semantic contact at the
300-chunk recovery boundary; inside the band, sampled jump remained 0.5--0.7
and repeatedly interrupted productive tunnelling. A persistent head-local
stage-30 policy prior now repairs only the jump-noop probability under the
same online public condition: stage 30, required iron pick currently held,
public Y 2--12, and no semantic diamond visible. Each correction is bounded
to four logits per chunk/cooldown and all categorical actions keep finite
support. Wrong item, empty inventory, wrong stage, and visible-diamond lanes
are bit-exact, actor parameters and inactive Adam moments are untouched, and
already sampled source/destination/action rows remain authoritative. Because
this condition lives in `ChainPolicy.forward`, trainer, Blaze evaluator, real
magma replay, and video decoding use identical behavior.
Hier112 confirmed that repair drove in-band jump from 0.5--0.7 to 0.056, but
then isolated the next public failure: Y 4.7, pitch +86.8 degrees, iron pick
held 1.0, and dig progress exactly zero, consistent with attacking bedrock.
The public scalar condition therefore also carries bounded current camera
pitch. Legacy frozen-trunk weights receive an exact zero-migrated column; only
the stage-30 prior reads it. The pitch head selects the corrective finite
logit by public bucket: look up above +20 degrees, neutral within +/-20, and
look down below -20. Each action bucket has its own bounded repeatable guard.
Wrong stage/item, empty layout, visible diamond, and inactive pitch buckets
remain bit-exact and every categorical action retains nonzero support.
Hier113 then made the intended stage-30 search measurable: by chunk 290 its
lanes averaged Y 10.4, about 53 current cobblestone, 0.56 attack, 0.06 jump,
and no semantic diamond. After the scheduled option-local recovery, search
continued to about 75 cobblestone by chunk 400, but correct iron-pick
retention degraded from 1.0 to 0.528 and still no diamond was visible. This
bounded 13.11M-tick comparison isolates equipment reacquisition as the next
failure rather than reward amount or vertical observability.

Stage 30 therefore has a separate public-slot, wrong-held closed-loop prior.
It decodes only the policy's existing public 36-slot item/count observation
and its status-derived correct-held bit. When the iron pick is already in a
hotbar slot, future samples are biased toward that exact hotbar selection and
inventory-source no-swap. When it is in main inventory, future samples are
biased toward the observed source, the first observed empty hotbar
destination (slot zero if all are occupied), and selection of that same
destination. These are three independent finite-logit, head-local corrections
bounded to four logits per chunk/cooldown; the environment still executes the
sampled source/destination pair exactly. Wrong items, an empty layout, other
stages, and an already correct held item leave every head bit-exact. The
buffer changes no actor parameter or Adam moment, every competing action keeps
nonzero support, and checkpoint round-trip tests prove the shared
`ChainPolicy.forward` behavior is identical in trainer, evaluator, replay, and
video. An explicit Apple-M4 Metal smoke measured initial routed probabilities
of 0.084 hotbar, 0.052 source, and 0.108 destination and exercised bounded
repeat repair without changing a sampled action row.
Hier114 kept the iron pick held at 1.0 through the 300-chunk recovery and a
bounded 105-chunk comparison, but semantic-diamond contact remained zero and
productive excavation plateaued near 27 blocks. Before changing another
head, the standalone `diagnose_snapshot_ore.py` scanner validated the exact
native stage-30 bundles offline. Seed 10 contains 243 natural diamond blocks,
240 reachable without crossing bedrock, with the nearest 12.58 blocks/17
mining steps from the preserved pose. Seed 2 contains 252, 249 reachable,
with the nearest 21.66 blocks/26 steps away. Seed 2's preserved player cell is
water, which is traversable in real magma; only bedrock is treated as an
impassable cell. The scanner is not imported by policy, reward, curriculum,
restart selection, evaluator, replay, or video, and its output explicitly
records zero such consumers. This rules out missing/unreachable generated ore
and leaves sampled search span/direction as the measured failure.
The stopped hier114 trace further localizes that search failure: at chunk 405
the public stage-30 lanes had held=1.0, jump=0, pitch 15.7 degrees, attack
0.694, but mean forward action -0.25 and only 27.9 excavated blocks. The
policy was backing away from the face it attacked. Stage 30 therefore has a
two-head productive-tunnel prior under the unchanged public band condition:
future forward action +1 and attack action 1. Both corrections are finite,
bounded, repeatable, and option/head local. They consume no ore coordinate or
offline diagnostic result; yaw and all other heads/options remain untouched,
and visible diamond disables the prior so semantic contact behavior remains
learned. Focused tests cover wrong item, empty layout, wrong stage, visible
diamond, repeated re-collapse, nonzero support, parameter invariance, sampled
row authority, and shared evaluator/replay/video checkpoint behavior.
The first concentrated camera diagnostic then exposed an independent initial
reset bug: advanced snapshot inventories were present, but all 4,096 first
forward samples were labeled option `t0`. The startup path initialized
`host_best` to zero and did not restore `slot_best`, diamond-unit history,
public temporal stage, or workstation memory until a later episode reset.
Startup now calls the same copy-only public-history restoration used by every
masked reset before priming policy action 1, and also resets reward baselines
from that captured history. It does not modify the environment or a sample.
Focused tests cover t0, consumed table/open history, ambiguous six-ingot
history, copy isolation, and initial/later parity. An explicit Metal check
with `T0_SHARE=0 FRONTIER_SHARE=1` reported 176 action-1 stage-30 lanes and 80
stage-23 lanes, with no false t0 option. Those public traces begin near Y 22,
with solid crosshair 0.733, center depth 6.7, forward -0.557, attack 0.233,
jump 0.233, and actual displacement 0.070 blocks/decision. This telemetry is
derived only from the public camera, pose, and sampled action.
The corrected 100-chunk focused comparison then reached Y 11.4 with 140
stage-30 lanes. Crosshair solid/stone rates were 1.0/0.736, center depth 10.7,
held 0.993, attack 0.986, dig-progress increments 0.464, and displacement
0.158 blocks/decision. The remaining sampled failure was a +7.82 degree mean
yaw change every decision, which curves the tunnel instead of extending its
search span. Neutral yaw is therefore the third head in the same public-band
motion prior, alongside forward and attack. The legacy two-column buffer
migrates by inserting an exact zero yaw column; a focused checkpoint test
proves every legacy logit is preserved before the measured correction fires.
Hier120 confirmed that neutral-yaw repair reduced mean sampled yaw change to
0.81 degrees/decision, but also exposed a pre-band gap: lanes stopped near
Y=14.3 with pitch flattened to +2.5 degrees, movement 0.003 blocks/decision,
and no semantic diamond. The same stage-30 finite-logit prior is therefore
active during the publicly observed descent from the preserved pose through
Y=2, not only inside Y=2--12. Above Y=12 its pitch target is look-down until
the public pitch reaches 60 degrees and then neutral; inside the band it keeps
the existing horizontal corrective buckets. The condition remains stage 30,
correct iron pick publicly held, and no semantic diamond visible. It uses no
world scan or ore coordinate. Deferred-sync guard telemetry uses the exact
same device mask and pitch target as policy forward, and focused tests cover
above-band descent, in-band behavior, below-band inactivity, wrong-held,
wrong-stage, visible-diamond, nonzero support, and inactive-head invariance.
Hier121 validated the widened descent path from the exact stage-30 bundles.
Within 0.33M ticks, its 176 stage-30 lanes moved from mean Y=21.7 to Y=13.6
with public yaw near zero and forward/attack near 0.99. Semantic diamond was
visible in up to 1.7 percent of lanes, so the separate offline native-world
scan was corroborated by live policy observations. However, centered diamond
contact remained zero and no diamond item was acquired by the fixed 1.64M
tick boundary. Stage 30 now mirrors the proven public-camera iron-centering
lesson for this measured gap: while the iron pick is publicly held, only a
new low-water screen distance of the nearest semantic-diamond pixel pays.
The first visible observation is a no-pay baseline, farther or repeated views
cannot farm it, sampled actions are not inputs, and total pay is capped at 2
versus the 20-point diamond milestone. Focused tests cover correct and wrong
semantic classes, wrong option/tool, closer/farther/repeat, cap, stage/reset,
and sampled-action independence.
Hier122 verified that this centering reward reaches PPO: its public stage-30
pool averaged roughly 0.005--0.006 points per lane while semantic diamond was
visible.  It nevertheless produced no centered contact or stage-31 capture in
the fixed 4.92M-tick window, and its late actor degraded (held about 0.84,
forward about 0.67, attack about 0.84), so continuation uses the preserved
pre-collapse hier121 checkpoint.  The measured visible-but-never-centered gap
now has a minimal public visual prior on yaw and pitch.  While, and only while,
stage 30 publicly holds the iron pick and a semantic-diamond pixel is visible
off crosshair, the nearest public pixel selects one yaw and one pitch target.
Closed-loop finite-logit corrections raise those sampled probabilities with a
bounded per-chunk step and cooldown.  Centered pixels, absent/wrong semantic
classes, wrong option/tool, and all other heads remain bit-exact; all actions
retain nonzero support and the environment consumes the action row sampled
before any later correction.  Checkpoint migration initializes this buffer to
exact zero, so hier121 logits remain exact until measured visible contact
activates the guard.  Focused tests cover direction routing, repeated repair,
nonzero support, parameter invariance, sampled-row authority, and identical
checkpoint forward behavior shared by trainer, evaluator, replay, and video.
Hier123 converted that bounded intervention into durable policy-generated
progress.  In 4.92M ticks it captured seed-10 stages 31--34 in order: one
natural diamond, three represented diamonds, the remembered crafting table
open, and a legally crafted diamond pickaxe.  Each `.bsnp` sidecar records
`source=sampled_policy_rollout`; no printed curriculum maximum substitutes for
the files.  The stage-34 boundary then exposed a public inventory-selection
gap: the new pick exists in the saved 36-slot layout while a stick remains
held.  The existing explicit source/destination/hotbar reacquisition path is
therefore enabled for stage 34 with required item 278, in addition to its
measured stage-30 iron-pick use.  It routes only from public slot ids/counts
and the public option, uses the first public empty destination when a swap is
needed, and changes finite future-sample logits only.  Wrong item, empty
layout, wrong option, all actor parameters, and already sampled action rows
remain unchanged; focused tests cover both hotbar-resident and main-inventory
diamond picks and preserve nonzero support.
Hier124 confirmed the selection half independently: stage-34 routed odds rose
from 0.046/0.036/0.111 to about 0.99, yet no stage-35 capture occurred in
1.64M ticks because the policy-earned stage-34 snapshot correctly retains an
open table GUI and the ordered held-tool frontier requires closure.  Stage 34
therefore joins the already tested table-disengagement lesson used at stages
14 and 20.  While the public table GUI remains open and its agent-owned anchor
is valid, only a new high-water distance from the opening pose pays; the entry
observation is a no-pay baseline, closure pays nothing, repeat motion cannot
farm, and the total remains capped at three points.  This reward neither
selects movement nor treats destruction as progress.
Hier125 bounded the reward-only closure attempt at 2.46M ticks.  The diamond
pick slot probabilities stayed near 0.99, but two completed episodes reached
stage 34 and none reached stage 35.  This isolates a forward-head temporal
gap at the open workstation.  Stage 34 now has one persistent finite-logit
movement prior routed from the same public table memory: a remembered opening
pose ahead selects sampled backward movement, a pose behind selects sampled
forward movement, and the exact opening pose defaults backward because the
public opening yaw faced the table.  It is active only with stage 34, a
publicly held diamond pick, and valid table memory.  Wrong option/tool,
invalid or furnace-only memory, all unrelated heads and parameters, and the
already sampled environment row remain bit-exact; every forward action keeps
nonzero support.  A deferred-sync numerator and count use the identical mask,
and the bounded per-chunk guard makes repeated PPO collapse repairable without
an action mask or override.
The first live trace caught a public-condition omission before spending the
window: stage 34 was absent from the required-tool table, so the held bit
could never become true and the movement prior was correctly inert.  Stage 34
now publicly requires item 278 just like stage 35; this also turns off slot
reacquisition after selection and enables the existing no-swap stability
contract.  Focused tests cover the added correct- and wrong-held cases.
The policy-earned stage-35 bundle already represents four natural diamonds:
the current diamond pick accounts for three and one raw diamond remains.
Stage 35 therefore reuses its fixed per-seed slot as a progressive represented-
diamond reservoir through units 5--10, mirroring the proven iron reservoir.
Each replacement requires an exact one-unit increase in current public
represented inventory, the diamond pick publicly held, a closed GUI, and the
same online stage 35.  Every sampled world/history/memory bundle is retained
under a distinct durable filename, while resets load only the highest
contiguous variant into the one existing slot, so the 42-cell/126-slot Metal
cap is unchanged.  Focused tests reject wrong tool, current loss, replay,
open GUI, wrong stage, and the terminal eleven-unit boundary, and verify exact
highest-variant world/history/workstation-memory round-trip.
Hier127 validated the corrected closure route: the stage-34 forward/backward
prior activated at roughly 0.996--0.999 sampled probability and produced a
genuine sampled-policy stage-35 capture at about 0.16M ticks.  Its durable
bundle is closed, holds item 278, and contains four represented diamond units
(one crafted pick plus one raw diamond).  Hier128 then bounded the unchanged
stage-35 baseline at 1.39M ticks.  It produced no further diamond and no
stage-36 capture; instead, correct-held frequency degraded and nearly half the
lanes reopened the remembered table.  The earlier public diamond-band search,
visible-pixel centering, productive-cobble reward, and closed-loop no-jump,
pitch, motion, and centering repairs were stage-30-only, so stage 35 received
none of the measured natural-diamond search contract.

Stage 35 now reuses those same public conditions with its required diamond
pick: bounded public pose Y, semantic camera pixels, current public held bit,
and current cobblestone highs only.  It has separate option-local telemetry,
cooldowns, and finite-logit corrections, so stage-30 parameters and Adam state
remain isolated.  The table-disengage prior and reward also cover stage 35,
but only while the public GUI is actually open and the agent-owned table-open
pose is valid.  Focused tests cover stage-35 versus wrong-held/wrong-stage
search, visible centering, productive tunnel reward, GUI-open gating,
deferred-sync mask parity, nonzero support, and sampled-action independence.
Hier129 ran the generalized stage-35 contract for the full bounded 4.92M
ticks.  It excavated from current cobble 66 to 193 and produced two rare
semantic-diamond contacts, which activated and persisted the public contact
and visible-centering guards, but it broke no diamond.  An unchanged-bundle
replay from that checkpoint (hier130) still had zero contact by 1.88M ticks,
while cobble plateaued at 129 and table-open lanes reached 15 percent.  The
exact stopped stage-35 snapshot was then inspected with the diagnostic-only
native scanner: it contains 239 diamond blocks, 236 reachable without crossing
bedrock, and the nearest is 11.51 blocks / 15 six-neighbor mining steps from
the preserved pose.  The scan has zero policy/reward/curriculum/eval/replay
consumers.  Its bearing differs from the current public yaw, confirming a
straight-heading search failure rather than missing world generation.

Stage 35 therefore no longer receives the stage-30 neutral-yaw prior.  A
separate symmetric left/right finite-logit floor preserves a 90 percent
straight-ahead target while keeping both turn directions sampled and
equipotent; it contains no ore bearing or world coordinate.  Search also
stabilizes the public no-use and no-interact actions because measured use odds
of 0.4--0.7 repeatedly reopened the nearby policy-placed table.  These remain
closed-loop future-sample probability corrections with nonzero support, not
masks or action edits.  Old checkpoint logits migrate exactly by zero-adding
the new buffers/columns.  Focused tests cover symmetric turns, unchanged
neutral yaw, wrong-stage/held/visible invariance, no-use/no-interact routing,
checkpoint migration, actor-parameter invariance, nonzero support, and
already-sampled row authority.

The later GUI-close audit found that a fixed conditional 0.995 distribution
would dominate the neural actor and was therefore rejected. Stage 35 now has
an option-local full-logit linear adapter over a constant plus the bounded
public table-memory vector. Every adapter tensor migrates at exact zero and is
updated only by PPO; the public stage/container/memory predicate gates the
learned contribution but never selects a target action or probability. All
mining contact, search, centering, staircase, and motion priors are inactive
while the public GUI is open and remain bit-exact when it is closed. The only
new reward credit is the existing bounded public disengagement progress plus
the one-time observed container-close transition at stage 35. A 0.98M-tick
control measured a nonzero adapter gradient but only ||W||~=0.32 at the base
feature rate. A separate configurable optimizer multiplier was tested without
changing inference. The 16x matched run grew ||W|| to about 3.84 and stage-35
KL to 0.099 without producing closure, so it was rejected and the documented
default remains 1x. This multiplier has no inference consumer: evaluator,
replay, and video use only checkpointed learned weights through the shared
forward path.

The matched 1.50M-tick LR16 control rejected learning rate alone. The adapter
grew to ||W||~=3.84 and stage-35 KL reached 0.099, but the final measured
chunks still closed 0 of 3,968 open-table observations. A per-head audit
showed why: only categorical heads with non-saturated inherited probabilities
changed, while forward/jump had numerically zero ordinary PPO/entropy
gradients. Training therefore adds an action-symmetric, target-free
`KL(uniform || policy)` calibration on locomotion heads for the exact public
open-table contract. The loss sees the current behavior logits but backprops
only through the stage-35 table adapter, so it can desaturate inherited logits
without naming a direction. Rollout sampling, stored old log-probabilities,
PPO recomputation, entropy, and KL all continue to use the same ordinary
`ChainPolicy.forward` distribution. Calibration is absent from forward and
therefore from evaluator, replay, video, and acceptance; those succeed, or
fail, using checkpointed learned logits alone. The coefficient and affected
head names are configurable and recorded in each training sidecar.
An initial one-chunk LR16/coefficient-0.02 calibration smoke was also rejected:
it reached conditioned KL 0.223 and overall KL 0.056 while ||W|| jumped to
6.06. The stable comparison uses LR multiplier 1 and coefficient 0.002.
The subsequent bounded 1x plus 4x continuation reduced exploration loss from
127.4 to 52.8 while keeping overall KL at 0.0152. Open-GUI yaw and forward
entropy reached 0.381 and 0.306, and the final chunk sampled one closure. To
prevent the action-symmetric lesson from forcing permanent uniform behavior,
each head automatically leaves calibration once its measured open-GUI entropy
reaches the configurable 0.25 floor. PPO reward remains the only directional
signal after that point.

Hier473 turns the learned close into a curriculum-only continuation state
without weakening the proof boundary. A stage-35 closed variant is published
only on the immediate public observation after an authoritative sampled row
changes container 1 to 0 while the diamond pick is held and table memory is
valid. The bundle atomically retains the world, status23 history, ABI-v6 slot
layout/durability, workstation and staircase memory, exact 15-double sampled
row, unique live reset-lineage/decision identity, and SHA-256 hashes of the
row, snapshot, and exact sampling checkpoint. The sidecar is published last
and is deliberately non-migratable. The loader rejects partial, unproven,
hash-mismatched, duplicate-lineage, or stale-memory bundles. It may replace
only the existing stage-35 curriculum slot at the same represented-material
level; a later legal material high supersedes it while preserving the close
bundle as evidence. This variant is never a cold/evaluator/replay start and
never counts as a stage or full-chain success. CPU and Metal reset/re-observe
gates assert exact restored public status, inventory, metadata, and tool
durability before curriculum use.

Diamond material continuations use the same non-migratable proof boundary.
Each stage-35 material variant is accepted only for an immediate same-lineage
sampled transition from represented units N-1 to N with the diamond pick held,
both public container observations closed, and an exact ABI-v6 inventory and
durability record. Its sidecar hashes the authoritative 15-column sampled row,
world snapshot, and exact sampling-policy checkpoint; the loader requires a
strict contiguous sequence and quarantines older achievement-only sidecars.
Consequently the hier474 units-4/5 files remain evidence but are not restart
anchors. Hier475 reacquired proof-backed units 4, 5, and 6 from the preserved
pre-guard checkpoint at base/effective late-option LR 1e-4. At 2.95M ticks its
measured overall KL was 0.0019 and stage-35 KL 0.00687, versus the rejected
high-KL continuation, and both CPU and Metal reset/re-observe gates reproduced
the units-4 and units-6 public inventories and tool damage exactly. The LR and
effective table-adapter LR are written to every training sidecar.

## Part 7 — Milestones and acceptance tests

- **M1 — Snapshot export + CPU batched reference.** rl_mode.c snapshot key + camera unification; `make_snapshots.py` produces .bsnp for the 8 seeds; `blaze_verify`: batch-of-1 CPU blaze vs real magma from the same snapshot over >=3 recorded 1000-action sequences per seed -> **zero diffs** in position bits, block edits, inventory, coal list, cam/depth/edge. Also: real env loaded-from-snapshot equals real env continued-past-snapshot (validates the export itself).
- **M2 — CUDA port.** `blaze_verify --cuda`: CPU blaze vs CUDA blaze, N=4096 mixed seeds, 1000 ticks, random actions -> **bitwise identical** state dumps (positions, blocks hash, inventory, obs buffers). Run under `compute-sanitizer` clean.
- **M3 — Throughput.** Report env-ticks/s and decisions/s at N=1024 and N=4096 (repeat 4, camera per decision), plus the k_obs rays/s line. Gate: >=1M env-ticks/s aggregate at N=4096 on GPU0.
- **M4 — Training + transfer.** `ppo_coal_cu.py` to >=60% success on the 8 training seeds *in the batched env*, then `eval_coal.py` (real env) reproduces >= the current real-env success on those seeds. Wall-clock comparison vs the current trainer recorded in DEVLOG.

## Part 8 — Risks and gotchas found in code

1. **Camera source split** (rl_mode.c libm vs obs_camera.h LUT) — resolve in M1, else fidelity is only near-identical and the coal-mask plane can flip boundary pixels.
2. **player_ctl.c static globals** (dig, rc_delay, server-motion shadow, cursor; player_ctl.c:27-54) — single-player assumptions; the batched port must per-envify, and snapshot must capture or quiesce them. Same for `rl_cache*` statics in rl_mode.c (harmless — obs only).
3. **Sprint can self-trigger** without the sprint key (player_ctl.c:293-299) — must be ported or positions diverge after any forward release/press within 7 ticks. Also food>6 gate -> vitals (exhaustion from jumps, gm_vitals_apply player_ctl.c:57-96) must be ported (cheap, keeps bit-exact health/food).
4. **`s_hurt_vel_reset` / server-motion shadow** (player_ctl.c:49-50, 355-362): only triggers on damage; learned stage can take fall damage in a shaft -> port the reset + 8000-quantization (player_ctl.c:359-360) or positions diverge after any fall >3 blocks.
5. **Fluids not simulated**: a burrow hitting lava diverges. Mitigation: snapshot loader flags liquids in region; those (seed,stage) pairs fall back to real-env-only or are excluded.
6. **No RNG in the learned-stage path** — confirmed: physics, dig, drops (positional hash), item physics are all RNG-free. The only live RNG is plant growth (live_sim.c:119) and eye-of-ender (runtime.c:182) — out of scope.
7. **Float discipline**: `-ffp-contract=off` (CC) / `--fmad=false` (nvcc) are mandatory (mc-sim/SPEC.md:46-47,139,156-157; magma/Makefile:7-8). Use `MC_NOINLINE` on any large ported function to keep nvcc compile times sane (mc.h:11-16).
8. **No in-kernel malloc / big device-stack frames** — the tick kernel must keep `McAABB blocks[PSV_MAX_BLOCKS]` (512 x 48B = 24KB) OFF the stack -> per-env scratch in the global pool, indexed by env id.
9. **Recenter/window semantics**: `psv_physics_tick` runs in window-local coords in the real env (ox/oz offsets, runtime.c:23-36). The batched env should run in region-local doubles with the same origin discipline; safest is to use the SAME local origin the real env had at snapshot time, stored in the .bsnp, and never recenter within an episode (double math is translation-sensitive). Verify a coordinate-offset equivalence case explicitly in M1.
10. **Shared box**: GPU0 also serves other workloads — device index parameter, no `cudaDeviceReset`, bounded memory (`N` configurable).
