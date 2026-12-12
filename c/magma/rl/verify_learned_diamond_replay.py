#!/usr/bin/env python3
"""Deterministically replay a learned cold-spawn diamond success twice.

The input is the sampled policy action stream saved by eval_diamond_rl.py.
No deterministic executive, action prefix, or policy call is used here.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("DIAMOND_CHAIN", "1")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "blaze"))

from look_at_tree import MagmaEnv  # noqa: E402
from ppo_chain_cu import PublicWorkstationMemory  # noqa: E402
from reward_diamond import (advance_curriculum_stage_numpy,
                            curriculum_stage_at_observation_numpy,
                            diamond_units_numpy)  # noqa: E402

OUT = os.path.join(HERE, "out")


def status23(obs):
    status = np.zeros(23, dtype=np.int32)
    status[:9] = np.asarray(obs["inv_counts"], dtype=np.int32)
    selected = int(obs["hotbar_sel"])
    status[9] = selected
    status[10] = (int(obs["hotbar_ids"][selected])
                  if int(obs["hotbar_counts"][selected]) > 0 else 0)
    status[11] = int(obs["container"])
    status[13:17] = np.asarray(obs["inv_iron"], dtype=np.int32)
    status[17:23] = np.asarray(obs["inv_diamond"], dtype=np.int32)
    return status


def public_record(obs, workstation_memory=None, option_stage=None):
    """Canonical transferable/public evidence, excluding render timing."""
    record = {
        "status23": status23(obs).tolist(),
        "inventory_ids": [int(value) for value in obs["inventory_ids"]],
        "inventory_counts": [int(value) for value in
                             obs["inventory_counts"]],
        "inventory_meta": [int(value) for value in obs["inventory_meta"]],
        "pose": [float(obs[key]) for key in ("x", "y", "z", "yaw", "pitch")],
        "dead": int(obs["dead"]),
    }
    if workstation_memory is not None:
        pose = np.asarray([record["pose"]], dtype=np.float32)
        record["public_workstation_memory"] = \
            workstation_memory.export()[0].tolist()
        record["public_workstation_features"] = \
            workstation_memory.features(pose, option_stage)[0].tolist()
    return record


def replay(seed, actions):
    env = MagmaEnv(seed, bin=False)
    digest = hashlib.sha256()
    milestones = []
    previous = np.zeros(23, dtype=np.int32)
    workstation_memory = PublicWorkstationMemory(1)
    try:
        initial_pose = np.asarray([[env.obs[key] for key in
                                   ("x", "y", "z", "yaw", "pitch")]],
                                  dtype=np.float32)
        current = status23(env.obs)[None, :]
        best = current.copy()
        best_units = diamond_units_numpy(current)
        option_stage = curriculum_stage_at_observation_numpy(
            best, best_units, current)
        prior_current = current.copy()
        workstation_memory.observe(
            current, initial_pose, option_stage=option_stage)
        for tick, action in enumerate(actions, 1):
            env.send(dict(action))
            env.recv()
            current_pose = np.asarray([[env.obs[key] for key in
                                       ("x", "y", "z", "yaw", "pitch")]],
                                      dtype=np.float32)
            current = status23(env.obs)[None, :]
            best = np.maximum(best, current)
            best_units = np.maximum(
                best_units, diamond_units_numpy(current))
            option_stage = advance_curriculum_stage_numpy(
                option_stage, best, best_units, current, prior_current)
            prior_current = current.copy()
            workstation_memory.observe(
                current, current_pose, option_stage=option_stage)
            record = public_record(
                env.obs, workstation_memory, option_stage)
            digest.update(json.dumps(
                record, sort_keys=True, separators=(",", ":")).encode())
            current = np.asarray(record["status23"], dtype=np.int32)
            gained = np.flatnonzero(current > previous)
            if len(gained):
                milestones.append({"tick": tick, "columns": gained.tolist(),
                                   "status23": current.tolist()})
            previous = np.maximum(previous, current)
        final = status23(env.obs)
        return digest.hexdigest(), final, milestones
    finally:
        env.close()


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else int(
        os.environ.get("DIAMOND_SEED", "2"))
    stem = os.environ.get(
        "ACTION_STEM", f"diamond_learned_actions_s{seed}")
    action_path = os.path.join(OUT, stem + ".json")
    meta_path = os.path.join(OUT, stem + ".meta.json")
    with open(action_path) as f:
        actions = json.load(f)
    with open(meta_path) as f:
        meta = json.load(f)
    if int(meta["seed"]) != seed:
        raise AssertionError(f"metadata seed {meta['seed']} != {seed}")

    started = time.perf_counter()
    hash_a, final_a, milestones_a = replay(seed, actions)
    hash_b, final_b, milestones_b = replay(seed, actions)
    if hash_a != hash_b or not np.array_equal(final_a, final_b):
        raise AssertionError("learned action replay is not deterministic")
    if not np.all(final_a[18:23] > 0):
        raise AssertionError(
            f"learned replay did not end with all five tools: {final_a.tolist()}")
    if not np.array_equal(final_a, np.asarray(meta["final_status23"],
                                              dtype=np.int32)):
        raise AssertionError("replay final status differs from policy rollout")

    report = {
        "source": "sampled_neural_policy_action_stream",
        "policy": meta["policy"],
        "mode": meta["mode"],
        "rng_seed": meta["rng_seed"],
        "world_seed": seed,
        "ticks": len(actions),
        "sha256_public_trace": hash_a,
        "final_status23": final_a.tolist(),
        "all_tools": True,
        "elapsed_seconds_two_replays": time.perf_counter() - started,
        "milestones_first_replay": milestones_a,
        "milestones_second_replay": milestones_b,
    }
    path = os.path.join(OUT, stem + ".replay.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"learned replay PASS: hash={hash_a} all_tools=1 "
          f"ticks={len(actions)} report={path}")


if __name__ == "__main__":
    main()
