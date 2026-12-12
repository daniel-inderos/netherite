#!/usr/bin/env python3
"""Cold-spawn per-stage matrix for the learned diamond policy in Blaze."""
import json
import os
import platform
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RL = os.path.dirname(HERE)
os.environ.setdefault("DIAMOND_CHAIN", "1")
sys.path.insert(0, HERE)
sys.path.insert(0, RL)

from blaze import VecBlaze                                      # noqa: E402
from ppo_chain_cu import (ChainPolicy, load_policy_state, build_frame, build_scal, # noqa: E402
                          PublicWorkstationMemory, PublicStaircaseMemory,
                          obs_float, acts_to_rows,
                          NPLANES, STACK,
                          REPEAT, EP_DEC, MILE_NAMES, N_STAGES)
from reward_diamond import (diamond_units_numpy,
                            advance_curriculum_stage_numpy,
                            curriculum_stage_at_observation_numpy) # noqa: E402

OUT = os.path.join(RL, "out")
SNAPS = os.path.join(OUT, "snaps")
SEEDS = [int(value) for value in os.environ.get(
    "SEEDS", "2,3,10,11,33").split(",")]
HELD_OUT = {11, 33}
LANES_PER = int(os.environ.get("LANES_PER", "16"))
EP = int(os.environ.get("EP_DEC", str(EP_DEC)))
GREEDY = int(os.environ.get("GREEDY", "0")) != 0
BACKEND = os.environ.get(
    "BLAZE_BACKEND", "metal" if platform.system() == "Darwin" else "cuda")
DEVICE = int(os.environ.get("BLAZE_DEV", "0"))


def main():
    if BACKEND != "metal" and platform.system() == "Darwin":
        raise RuntimeError("Apple evaluation requires explicit BLAZE_BACKEND=metal")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")
    torch.manual_seed(int(os.environ.get("EVAL_SEED", "0")))
    dev = torch.device("mps")
    net_file = os.environ.get("DIAMOND_NET", "diamond_net_metal.pt")
    net = ChainPolicy().to(dev)
    load_policy_state(net, os.path.join(OUT, net_file), dev)
    net.eval()

    paths = [os.path.join(SNAPS, f"s{seed}_t0.bsnp") for seed in SEEDS]
    n = len(SEEDS) * LANES_PER
    env = VecBlaze(n, device=DEVICE, backend="metal", output_device="mps",
                   synchronize_mps=False)
    env.set_success_item(0)
    env.load_snapshots(paths)
    env.assign([index // LANES_PER for index in range(n)])
    env.reset()

    stack = torch.empty((n, NPLANES * STACK, 36, 64), dtype=torch.uint8,
                        device=dev)
    cam, depth, edge, scal, _reward, _done, pose = env.observe()
    current_h = env.host_outputs["status"]
    prior_status_h = current_h.copy()
    best_h = current_h.copy()
    best_units_h = diamond_units_numpy(current_h)
    finished_h = np.zeros(n, dtype=bool)
    success_h = np.zeros(n, dtype=bool)
    option_stage_h = curriculum_stage_at_observation_numpy(
        best_h, best_units_h, current_h)
    workstation_memory = PublicWorkstationMemory(n)
    workstation_memory.observe(
        current_h, env.host_outputs["pose"], option_stage=option_stage_h)
    workstation_features_h = workstation_memory.features(
        env.host_outputs["pose"], option_stage_h)
    staircase_memory = PublicStaircaseMemory(n)
    staircase_memory.reset(
        np.arange(n), np.zeros(n, dtype=np.uint8), current_h,
        env.host_outputs["cam"], env.host_outputs["depth"],
        env.host_outputs["pose"], option_stage_h,
        inventory=env.host_outputs["inventory"],
        workstation_features=workstation_features_h)
    initial_frame = build_frame(cam, depth, edge)
    for stack_index in range(STACK):
        begin = stack_index * NPLANES
        stack[:, begin:begin + NPLANES].copy_(initial_frame)
    scal_full = build_scal(
        scal, env.status, pose, torch.zeros(n, device=dev),
        torch.as_tensor(option_stage_h, dtype=torch.int64, device=dev),
        workstation_features_h,
        inventory=env.inventory,
        staircase_phase=staircase_memory.features(),
        search_progress=staircase_memory.search_progress_features())

    for decision in range(EP):
        with torch.no_grad():
            active_public_options = tuple(
                int(stage) for stage in np.unique(option_stage_h))
            logits, _ = net(
                obs_float(stack), scal_full,
                active_public_options=active_public_options)
            if GREEDY:
                actions = torch.stack(
                    [logit.argmax(dim=1) for logit in logits], dim=1)
            else:
                actions = torch.stack(
                    [torch.distributions.Categorical(
                        logits=logit, validate_args=False).sample()
                     for logit in logits], dim=1)
        cam, depth, edge, scal, _reward, done, pose = env.step(
            acts_to_rows(actions, dev), repeat=REPEAT)
        status_h = env.host_outputs["status"]
        done_h = env.host_outputs["done"]
        alive_h = ~finished_h
        best_h[alive_h] = np.maximum(best_h[alive_h], status_h[alive_h])
        best_units_h[alive_h] = np.maximum(
            best_units_h[alive_h], diamond_units_numpy(status_h[alive_h]))
        workstation_memory.observe(
            status_h, env.host_outputs["pose"], np.flatnonzero(alive_h),
            option_stage=option_stage_h)
        workstation_features_h = workstation_memory.features(
            env.host_outputs["pose"], option_stage_h)
        staircase_memory.observe(
            status_h, env.host_outputs["cam"], env.host_outputs["depth"],
            env.host_outputs["pose"], option_stage_h,
            np.flatnonzero(alive_h),
            inventory=env.host_outputs["inventory"],
            workstation_features=workstation_features_h)
        next_option_h = advance_curriculum_stage_numpy(
            option_stage_h, best_h, best_units_h, status_h, prior_status_h)
        prior_status_h = status_h.copy()
        option_stage_h[alive_h] = next_option_h[alive_h]
        workstation_features_h = workstation_memory.features(
            env.host_outputs["pose"], option_stage_h)
        now_success = np.all(status_h[:, 18:23] > 0, axis=1)
        success_h |= now_success & alive_h
        finished_h |= (done_h > 0) | now_success
        frame = build_frame(cam, depth, edge)
        stack = torch.cat((stack[:, NPLANES:], frame), dim=1)
        frac = torch.full((n,), (decision + 1) / EP, device=dev)
        scal_full = build_scal(
            scal, env.status, pose, frac,
            torch.as_tensor(option_stage_h, dtype=torch.int64, device=dev),
            workstation_features_h,
            inventory=env.inventory,
            staircase_phase=staircase_memory.features(),
            search_progress=staircase_memory.search_progress_features())
        if finished_h.all():
            break

    reach = np.maximum(option_stage_h, 0)
    reach[success_h] = N_STAGES
    reach = reach.reshape(len(SEEDS), LANES_PER)
    rates = {}
    mode = "greedy" if GREEDY else "sampled"
    print(f"net={net_file} mode={mode} lanes={LANES_PER} decisions={EP} "
          f"backend=metal policy=mps")
    print("seed    " + " ".join(f"{name:>10s}" for name in
                                  (*MILE_NAMES[1:], "all_tools")))
    for row_index, seed in enumerate(SEEDS):
        row = [float(np.mean(reach[row_index] >= stage))
               for stage in range(1, N_STAGES + 1)]
        rates[str(seed)] = row
        tag = "*" if seed in HELD_OUT else " "
        print(f"s{seed:<4d}{tag} " + " ".join(f"{value:10.3f}" for value in row))
    report = {"policy": net_file, "mode": mode, "lanes_per_seed": LANES_PER,
              "episode_decisions": EP, "stage_columns":
              [*MILE_NAMES[1:], "all_tools"],
              "held_out_seeds": sorted(HELD_OUT), "rates": rates,
              "transfer_stats": env.transfer_stats,
              "backend_info": env.backend_info()}
    path = os.path.join(OUT, f"diamond_batched_{mode}_matrix.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    env.sync_outputs()
    env.close()
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
