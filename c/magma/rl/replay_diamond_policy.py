#!/usr/bin/env python3
"""Replay a learned-policy diamond action stream twice in real magma.

This is determinism evidence, not policy evaluation. The input actions must
come from eval_chain_rl.py with SAVE_ACTIONS=1; the deterministic executive is
never imported. Each run starts from a cold spawn and hashes every public JSON
observation, including camera, inventory progression, and pose.
"""
import hashlib
import json
import os
import sys

from look_at_tree import MagmaEnv

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


def run(seed, actions):
    env = MagmaEnv(seed, bin=False)
    digest = hashlib.sha256()
    try:
        digest.update(json.dumps(env.obs, sort_keys=True,
                                 separators=(",", ":")).encode())
        for action in actions:
            env.send(action)
            obs = env.recv()
            digest.update(json.dumps(obs, sort_keys=True,
                                     separators=(",", ":")).encode())
        final = {
            "tick": int(env.obs["t"]),
            "dead": bool(env.obs["dead"]),
            "inv_iron": list(env.obs["inv_iron"]),
            "inv_diamond": list(env.obs["inv_diamond"]),
            "pose": [env.obs[k] for k in ("x", "y", "z", "yaw", "pitch")],
        }
        return digest.hexdigest(), final
    finally:
        env.close()


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    path = os.environ.get(
        "DIAMOND_ACTIONS",
        os.path.join(OUT, f"diamond_actions_s{seed}_learned.json"))
    with open(path) as f:
        actions = json.load(f)
    runs = [run(seed, actions) for _ in range(2)]
    full = all(int(x) >= 1 for x in runs[0][1]["inv_diamond"][1:])
    evidence = {
        "seed": seed,
        "action_file": os.path.abspath(path),
        "actions": len(actions),
        "sha256_run_1": runs[0][0],
        "sha256_run_2": runs[1][0],
        "bit_replay_match": runs[0] == runs[1],
        "full_diamond_tool_set": full,
        "final": runs[0][1],
    }
    out = os.environ.get(
        "REPLAY_JSON",
        os.path.join(OUT, f"diamond_replay_s{seed}_learned.json"))
    with open(out, "w") as f:
        json.dump(evidence, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(evidence, indent=2, sort_keys=True))
    return 0 if evidence["bit_replay_match"] and full else 1


if __name__ == "__main__":
    raise SystemExit(main())
