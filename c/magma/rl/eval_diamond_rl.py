#!/usr/bin/env python3
"""Evaluate the learned diamond policy in the real magma cold-spawn env.

Every action, including crafting, smelting, hotbar selection, movement, and
look, comes from the policy.  The deterministic executive is not imported.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("DIAMOND_CHAIN", "1")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "blaze"))

from look_at_tree import MagmaEnv                            # noqa: E402
from ppo_chain_cu import (ChainPolicy, PublicWorkstationMemory,
                          PublicStaircaseMemory,
                          load_policy_state, build_frame, build_scal, obs_float,
                          decode_sampled_action,
                          NPLANES, STACK, REPEAT,
                          MILE_NAMES, N_STAGES)              # noqa: E402
from reward_diamond import (all_tools, diamond_units,
                            advance_curriculum_stage_numpy,
                            curriculum_stage_at_observation_numpy) # noqa: E402

OUT = os.path.join(HERE, "out")
EP_TICKS = int(os.environ.get("EP_TICKS", "32000"))
TRIES = int(os.environ.get("TRIES", "5"))
GREEDY = int(os.environ.get("GREEDY", "0")) != 0
TRAIN_SEEDS = [2, 3, 10]
HELD_OUT = {11, 33}
ALL_SEEDS = [*TRAIN_SEEDS, *sorted(HELD_OUT)]


def status23(obs):
    status = np.zeros(23, dtype=np.int32)
    status[:9] = np.asarray(obs["inv_counts"], dtype=np.int32)
    sel = int(obs["hotbar_sel"])
    status[9] = sel
    status[10] = (int(obs["hotbar_ids"][sel])
                  if int(obs["hotbar_counts"][sel]) > 0 else 0)
    status[11] = int(obs["container"])
    status[13:17] = np.asarray(obs["inv_iron"], dtype=np.int32)
    status[17:23] = np.asarray(obs["inv_diamond"], dtype=np.int32)
    return status


def inventory36(obs):
    """Player-visible 36-slot id/count/meta layout shared with Blaze."""
    return np.stack(
        (np.asarray(obs["inventory_ids"], dtype=np.int32),
         np.asarray(obs["inventory_counts"], dtype=np.int32),
         np.asarray(obs["inventory_meta"], dtype=np.int32)), axis=1)


def obs_tensors(obs, decision, episode_decisions, option_stage,
                workstation_features=None, staircase_phase=None,
                search_progress=None):
    cam = torch.as_tensor(np.asarray(obs["cam"], np.int16).reshape(1, 36, 64))
    depth = torch.as_tensor(
        np.asarray(obs["depth"], np.uint8).reshape(1, 36, 64))
    edge = torch.as_tensor(
        np.asarray(obs["edge"], np.uint8).reshape(1, 36, 64))
    frame = build_frame(cam, depth, edge)
    status = torch.as_tensor(status23(obs)).unsqueeze(0)
    pose = torch.tensor([[obs["x"], obs["y"], obs["z"],
                          obs["yaw"], obs["pitch"]]], dtype=torch.float32)
    # build_scal replaces this legacy field with public-history option
    # features in diamond mode.  Keep zeros here to make the no-block-oracle
    # boundary explicit.
    scal = torch.zeros((1, 6), dtype=torch.float32)
    frac = torch.tensor([decision / episode_decisions], dtype=torch.float32)
    option = torch.tensor([option_stage], dtype=torch.int64)
    inventory = torch.as_tensor(inventory36(obs)).unsqueeze(0)
    return frame, build_scal(
        scal, status, pose, frac, option, workstation_features,
        inventory=inventory, staircase_phase=staircase_phase,
        search_progress=search_progress), status


def decode_action(heads):
    return decode_sampled_action(heads)


def run_episode(seed, net, rng_seed):
    torch.manual_seed(rng_seed)
    env = MagmaEnv(seed, bin=False)
    episode_decisions = EP_TICKS // REPEAT
    actions = []
    try:
        # Prime action 1 from Magma's public reset observation. No action or
        # environment tick is used to obtain it.
        initial = torch.as_tensor(status23(env.obs)).unsqueeze(0)
        best = initial.clone()
        best_units = diamond_units(initial)
        option_stage = curriculum_stage_at_observation_numpy(
            best.numpy(), best_units.numpy(), initial.numpy())
        prior_status_np = initial.numpy().copy()
        workstation_memory = PublicWorkstationMemory(1)
        staircase_memory = PublicStaircaseMemory(1)
        initial_pose = np.asarray([[env.obs[key] for key in
                                   ("x", "y", "z", "yaw", "pitch")]],
                                  dtype=np.float32)
        workstation_memory.observe(
            initial.numpy(), initial_pose, option_stage=option_stage)
        workstation_features = workstation_memory.features(
            initial_pose, option_stage)
        staircase_memory.reset(
            np.asarray([0]), np.asarray([0], dtype=np.uint8),
            initial.numpy(),
            np.asarray(env.obs["cam"], dtype=np.int16).reshape(1, 36, 64),
            np.asarray(env.obs["depth"], dtype=np.uint8).reshape(1, 36, 64),
            initial_pose, option_stage,
            inventory=inventory36(env.obs)[None],
            workstation_features=workstation_features)
        frame, scal, _ = obs_tensors(
            env.obs, 0, episode_decisions, int(option_stage[0]),
            workstation_features,
            staircase_memory.features(),
            staircase_memory.search_progress_features())
        stack = torch.empty((1, NPLANES * STACK, 36, 64),
                            dtype=torch.uint8)
        for stack_index in range(STACK):
            begin = stack_index * NPLANES
            stack[:, begin:begin + NPLANES].copy_(frame)
        for decision in range(episode_decisions):
            with torch.no_grad():
                logits, _ = net(
                    obs_float(stack), scal,
                    active_public_options=(int(option_stage[0]),))
            if GREEDY:
                heads = [int(logit.argmax(dim=1)[0]) for logit in logits]
            else:
                heads = [int(torch.distributions.Categorical(
                    logits=logit, validate_args=False).sample()[0])
                         for logit in logits]
            action = decode_action(heads)
            for repeat in range(REPEAT):
                step_action = dict(action)
                if repeat:
                    step_action["dyaw"] = 0.0
                    step_action["dpitch"] = 0.0
                    step_action.pop("craft", None)
                    step_action.pop("interact", None)
                    step_action.pop("hotbar", None)
                    step_action.pop("smelt", None)
                    step_action.pop("inventory_source", None)
                    step_action.pop("inventory_hotbar", None)
                    if repeat < REPEAT - 1:
                        step_action["cam"] = 0
                env.send(step_action)
                env.recv()
                actions.append({k: value for k, value in step_action.items()
                                if k != "cam"})
            status_np = status23(env.obs)
            status = torch.as_tensor(status_np).unsqueeze(0)
            best = torch.maximum(best, status)
            best_units = torch.maximum(best_units, diamond_units(status))
            current_pose = np.asarray([[env.obs[key] for key in
                                       ("x", "y", "z", "yaw", "pitch")]],
                                      dtype=np.float32)
            workstation_memory.observe(
                status.numpy(), current_pose, option_stage=option_stage)
            workstation_features = workstation_memory.features(
                current_pose, option_stage)
            staircase_memory.observe(
                status.numpy(),
                np.asarray(env.obs["cam"], dtype=np.int16).reshape(
                    1, 36, 64),
                np.asarray(env.obs["depth"], dtype=np.uint8).reshape(
                    1, 36, 64),
                current_pose, option_stage,
                inventory=inventory36(env.obs)[None],
                workstation_features=workstation_features)
            option_stage = advance_curriculum_stage_numpy(
                option_stage, best.numpy(), best_units.numpy(),
                status.numpy(), prior_status_np)
            prior_status_np = status.numpy().copy()
            workstation_features = workstation_memory.features(
                current_pose, option_stage)
            frame, scal, status = obs_tensors(
                env.obs, decision + 1, episode_decisions,
                int(option_stage[0]),
                workstation_features,
                staircase_memory.features(),
                staircase_memory.search_progress_features())
            stack = torch.cat((stack[:, NPLANES:], frame), dim=1)
            if bool(all_tools(status)[0]):
                return N_STAGES, actions, status23(env.obs)
            if env.obs["dead"]:
                break
        # Report the ordered fine curriculum frontier, not the coarser
        # 11-column reward-progress stage.  Full all-tools remains the sole
        # terminal success above.
        reached = max(0, int(option_stage[0]))
        return reached, actions, status23(env.obs)
    finally:
        env.close()


def main():
    seeds = [int(value) for value in sys.argv[1:]] or ALL_SEEDS
    net_file = os.environ.get("DIAMOND_NET", "diamond_net_metal.pt")
    net = ChainPolicy()
    load_policy_state(net, os.path.join(OUT, net_file), "cpu")
    net.eval()
    mode = "greedy" if GREEDY else "sampled"
    print(f"net={net_file} mode={mode} tries={TRIES} ticks={EP_TICKS}")
    matrix = {}
    saved = False
    for seed in seeds:
        reaches = []
        for attempt in range(TRIES):
            reached, actions, final_status = run_episode(
                seed, net, seed * 1000 + attempt)
            reaches.append(reached)
            if (reached == N_STAGES and os.environ.get("SAVE_ACTIONS")
                    and not saved):
                stem = f"diamond_learned_actions_s{seed}"
                with open(os.path.join(OUT, stem + ".json"), "w") as f:
                    json.dump(actions, f)
                with open(os.path.join(OUT, stem + ".meta.json"), "w") as f:
                    json.dump({"seed": seed, "policy": net_file,
                               "mode": mode, "rng_seed": seed * 1000 + attempt,
                               "ticks": len(actions),
                               "final_status23": final_status.tolist()}, f,
                              indent=2)
                    f.write("\n")
                print(f"saved learned success: {stem}.json")
                saved = True
        matrix[str(seed)] = reaches
        tag = " held-out" if seed in HELD_OUT else " train"
        print(f"seed {seed:3d}{tag}: " + " ".join(
            "ALL_TOOLS" if value == N_STAGES else MILE_NAMES[value]
            for value in reaches))
    report = {"policy": net_file, "mode": mode, "tries": TRIES,
              "episode_ticks": EP_TICKS, "train_seeds": TRAIN_SEEDS,
              "held_out_seeds": sorted(HELD_OUT), "reached": matrix}
    path = os.path.join(OUT, f"diamond_real_{mode}_matrix.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    successes = sum(any(value == N_STAGES for value in row)
                    for row in matrix.values())
    print(f"full cold-spawn success: {successes}/{len(seeds)} seeds; {path}")
    return 0 if successes else 1


if __name__ == "__main__":
    raise SystemExit(main())
