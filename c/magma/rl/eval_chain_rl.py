"""Evaluate the learned FULL-CHAIN policy on the REAL magma env, cold
spawn, ZERO scripted actions: the net produces every tick's action (movement,
look, attack, use, hotbar, craft, interact) from spawn to torches.

Feature pipeline mirrors rl/blaze/ppo_chain_cu.py exactly, computed from the
real env's BOLR obs (cam/depth/edge planes, coal scalars via the rl_mode coal
list, inv_counts/hotbar/container, pose). Sampled policy (never greedy),
best-of-TRIES per seed.

Run (anvil):
  cd c/magma && CHAIN_NET=chain_net_cu.pt uv run --no-project \
      --with numpy,torch python rl/eval_chain_rl.py [seeds...]
Env: TRIES (default 5), EP_TICKS (default 6000), SAVE_ACTIONS=1 to dump the
first fully successful episode's action stream for make_chain_video.py.
"""
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "blaze"))

from look_at_tree import MagmaEnv, EYE, wrap180            # noqa: E402
from ppo_chain_cu import (ChainPolicy, build_frame, build_scal,  # noqa
                          obs_float, stage_of_best, NPLANES, STACK,
                          REPEAT, HEADS, YAWS, PITCHES, FWD,
                          IX_TORCH, MILE_NAMES, N_STAGES,
                          DIAMOND_CHAIN, IRON_CHAIN, NSCAL)

OUT = os.path.join(HERE, "out")
EP_TICKS = int(os.environ.get(
    "EP_TICKS", 30000 if DIAMOND_CHAIN else 6000))
TRIES = int(os.environ.get("TRIES", 5))
ALL_SEEDS = [2, 3, 10, 11, 14, 16, 20, 27, 29, 32, 33, 44, 46]
HELD_OUT = {11, 33}
POLICY_MODE = os.environ.get("POLICY_MODE", "sampled").lower()


def nearest_coal_scal(obs):
    """The 6 env scalars, exactly as blaze_decision_finalize computes them."""
    best = None
    ex, ey, ez = obs["x"], obs["y"] + EYE, obs["z"]
    for c in obs["coal"]:
        if c == [0, 0, 0]:
            break
        dx, dy, dz = c[0] + 0.5 - ex, c[1] + 0.5 - ey, c[2] + 0.5 - ez
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if best is None or dist < best[2]:
            ry = wrap180(math.degrees(math.atan2(-dx, dz)) - obs["yaw"])
            rp = math.degrees(-math.asin(dy / max(dist, 1e-9))) \
                - obs["pitch"]
            best = (ry, rp, dist)
    pr = math.radians(obs["pitch"])
    if best is None:
        return np.array([0, 0, 0, 1, math.sin(pr), math.cos(pr)],
                        dtype=np.float32)
    ry, rp, dist = best
    return np.array([math.sin(math.radians(ry)), math.cos(math.radians(ry)),
                     rp / 90.0, min(dist, 24.0) / 24.0,
                     math.sin(pr), math.cos(pr)], dtype=np.float32)


def obs_tensors(obs, dec, ep_dec, policy_stage):
    cam = torch.as_tensor(np.asarray(obs["cam"], dtype=np.int16)
                          .reshape(1, 36, 64))
    dep = torch.as_tensor(np.asarray(obs["depth"], dtype=np.uint8)
                          .reshape(1, 36, 64))
    edg = torch.as_tensor(np.asarray(obs["edge"], dtype=np.uint8)
                          .reshape(1, 36, 64))
    frame = build_frame(cam, dep, edg)
    hb_sel = obs["hotbar_sel"]
    held = int(obs["hotbar_ids"][hb_sel]) \
        if int(obs["hotbar_counts"][hb_sel]) > 0 else 0
    status = torch.zeros((1, 23), dtype=torch.int32)
    status[0, :9] = torch.as_tensor(
        np.asarray(obs["inv_counts"], dtype=np.int32))
    status[0, 9] = hb_sel
    status[0, 10] = held
    status[0, 11] = obs["container"]
    if DIAMOND_CHAIN:
        status[0, 13:17] = torch.as_tensor(obs["inv_iron"],
                                                   dtype=torch.int32)
        status[0, 17:23] = torch.as_tensor(obs["inv_diamond"],
                                                   dtype=torch.int32)
    scal6 = torch.as_tensor(nearest_coal_scal(obs)).unsqueeze(0)
    pose = torch.tensor([[obs["x"], obs["y"], obs["z"]]], dtype=torch.float32)
    pose = torch.cat([pose, torch.zeros(1, 2)], dim=1)
    tfrac = torch.tensor([dec / ep_dec], dtype=torch.float32)
    return frame, build_scal(scal6, status, pose, tfrac,
                             policy_stage), status


def run_episode(seed, net, rng_seed):
    torch.manual_seed(rng_seed)
    env = MagmaEnv(seed, bin=not DIAMOND_CHAIN)
    ep_dec = EP_TICKS // REPEAT
    try:
        # Match the trainer's reset contract. The first action is inferred
        # from a blank reset observation; there is no scripted prefix/no-op.
        stack = torch.zeros((1, NPLANES * STACK, 36, 64),
                            dtype=torch.uint8)
        scal = torch.zeros((1, NSCAL), dtype=torch.float32)
        if DIAMOND_CHAIN:
            scal[0, NSCAL - N_STAGES] = 1.0
        best = torch.zeros((1, 9), dtype=torch.int32)
        best_iron = torch.zeros((1, 4), dtype=torch.int32)
        best_diamond = torch.zeros((1, 6), dtype=torch.int32)
        for dec in range(ep_dec):
            with torch.no_grad():
                logits, _ = net(obs_float(stack), scal)
            if POLICY_MODE == "greedy":
                a = [int(lg.argmax(dim=1)[0]) for lg in logits]
            elif POLICY_MODE == "sampled":
                a = [int(torch.distributions.Categorical(
                    logits=lg).sample()) for lg in logits]
            else:
                raise ValueError("POLICY_MODE must be sampled or greedy")
            act = {"dyaw": YAWS[a[0]], "dpitch": PITCHES[a[1]],
                   "forward": FWD[a[2]], "jump": a[3], "attack": a[4],
                   "use": a[5]}
            if a[6] > 0:
                act["craft"] = a[6] - 1
            if a[7]:
                act["interact"] = 1
            if a[8] > 0:
                act["hotbar"] = a[8] - 1
            if IRON_CHAIN and a[9]:
                act["smelt"] = 1
            for rep in range(REPEAT):
                s = dict(act)
                if rep > 0:
                    s["dyaw"] = 0.0
                    s["dpitch"] = 0.0
                    s.pop("craft", None)     # pre-tick primitives fire once
                    s.pop("interact", None)
                    s.pop("hotbar", None)
                    s.pop("smelt", None)
                    if rep < REPEAT - 1:
                        s["cam"] = 0
                env.send(s)
                env.recv()
            stage = stage_of_best(best, best_iron, best_diamond)
            frame, scal, status = obs_tensors(
                env.obs, dec + 1, ep_dec, stage)
            stack = torch.cat([stack[:, NPLANES:], frame], dim=1)
            best = torch.maximum(best, status[:, :9])
            best_iron = torch.maximum(best_iron, status[:, 13:17])
            best_diamond = torch.maximum(best_diamond, status[:, 17:23])
            full = bool((status[0, 18:23] >= 1).all()) \
                if DIAMOND_CHAIN else int(status[0, IX_TORCH]) >= 1
            if full:
                return N_STAGES, list(env.actions)
            if env.obs["dead"]:
                break
        return int(stage_of_best(best, best_iron, best_diamond)[0]), \
            list(env.actions)
    finally:
        env.close()


def main():
    seeds = [int(s) for s in sys.argv[1:]] or ALL_SEEDS
    net = ChainPolicy()
    net_file = os.environ.get("CHAIN_NET", "chain_net_cu.pt")
    net.load_state_dict(torch.load(os.path.join(OUT, net_file),
                                   weights_only=True, map_location="cpu"))
    net.eval()
    print(f"net {net_file}, {POLICY_MODE}, {TRIES} tries x {EP_TICKS} ticks",
          flush=True)

    def save_tape(seed, actions):
        prefix = "diamond" if DIAMOND_CHAIN else "chain"
        p = os.path.join(OUT, f"{prefix}_actions_s{seed}_learned.json")
        with open(p, "w") as f:
            # drop "cam":0 hints: state-neutral, but the video replay
            # needs the cam field in every tick's obs
            json.dump([{k: v for k, v in a.items() if k != "cam"}
                       for a in actions], f)
        print(f"  saved learned stream -> {p}", flush=True)

    results = {}
    attempts = {}
    saved = False
    best_tape = (0, None, None)          # (milestone, seed, actions)
    for seed in seeds:
        reach_best, ok = 0, False
        seed_reaches = []
        for att in range(TRIES):
            reached, actions = run_episode(seed, net, seed * 100 + att)
            seed_reaches.append(reached)
            reach_best = max(reach_best, reached)
            if actions and reached > best_tape[0]:
                best_tape = (reached, seed, actions)
            if reached >= N_STAGES:
                ok = True
                if actions and os.environ.get("SAVE_ACTIONS") and not saved:
                    save_tape(seed, actions)
                    saved = True
        tag = " HELD-OUT" if seed in HELD_OUT else ""
        name = "COMPLETE" if ok else MILE_NAMES[min(reach_best,
                                                     N_STAGES - 1)]
        print(f"seed {seed:3d}{tag}: best milestone = {name} "
              f"({reach_best}/{N_STAGES})", flush=True)
        results[seed] = reach_best
        attempts[seed] = seed_reaches

    if not saved and os.environ.get("SAVE_ACTIONS") and best_tape[1]:
        print(f"no full-chain success; saving deepest run (milestone "
              f"{best_tape[0]}, seed {best_tape[1]})", flush=True)
        save_tape(best_tape[1], best_tape[2])

    n_ok = sum(1 for v in results.values() if v >= N_STAGES)
    print(f"\nfull chain ({'diamond tools' if DIAMOND_CHAIN else 'torches'}): "
          f"{n_ok}/{len(results)} seeds; milestone "
          "histogram: " + ", ".join(
          f"{MILE_NAMES[min(v, N_STAGES - 1)] if v < N_STAGES else 'COMPLETE'}"
          f":{sum(1 for x in results.values() if x == v)}"
          for v in sorted(set(results.values()))), flush=True)
    print("\nper-stage attempt rates (* held out)")
    print("seed    " + "  ".join(f"{m:>7s}" for m in
                                 (*MILE_NAMES[1:], "COMPLETE")))
    for seed in seeds:
        vals = np.asarray(attempts[seed], dtype=np.int64)
        rates = [float((vals >= m).mean()) for m in
                 range(1, N_STAGES + 1)]
        print(f"s{seed:<4d}{'*' if seed in HELD_OUT else ' '}  " +
              "  ".join(f"{v:7.2f}" for v in rates))
    out_path = os.environ.get("EVAL_JSON")
    if out_path:
        payload = {
            "checkpoint": net_file, "policy_mode": POLICY_MODE,
            "tries": TRIES, "episode_ticks": EP_TICKS,
            "milestones": list(MILE_NAMES[1:]) + ["complete"],
            "seeds": {str(seed): {
                "held_out": seed in HELD_OUT,
                "deepest": int(results[seed]),
                "attempt_reaches": [int(x) for x in attempts[seed]],
                "rates": [float((np.asarray(attempts[seed]) >= m).mean())
                          for m in range(1, N_STAGES + 1)],
            } for seed in results},
        }
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
    return 0 if n_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
