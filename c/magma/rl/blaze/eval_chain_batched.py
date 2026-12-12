"""Per-seed milestone matrix for a trained chain net in the batched env.

LANES_PER lanes per t0 seed (all 13 by default, incl. held-out 11/33), one
sampled episode each, reports the deepest milestone reached per lane and the
full-chain (torch) rate. Diagnostic; the transfer gate is eval_chain_rl.py
on the real env.

Run: cd c/magma && CHAIN_NET=chain_net_cu.pt uv run --no-project \
       --with numpy,torch python rl/blaze/eval_chain_batched.py
"""
import os
import platform
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RL = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, RL)

from blaze import VecBlaze                                   # noqa: E402
from ppo_chain_cu import (ChainPolicy, build_frame, build_scal, obs_float,
                          stage_of_best, acts_to_rows, NPLANES, STACK,
                          REPEAT, EP_DEC, NHEAD, N_STAGES,
                          MILE_NAMES, DIAMOND_CHAIN, blank_scal)  # noqa: E402

OUT = os.path.join(RL, "out")
SNAPS = os.path.join(OUT, "snaps")
SEEDS = [int(s) for s in os.environ.get(
    "SEEDS", "2,3,10,11,14,16,20,27,29,32,33,44,46").split(",")]
HELD_OUT = {11, 33}
LANES_PER = int(os.environ.get("LANES_PER", 64))
DEVICE = int(os.environ.get("BLAZE_DEV", 0))
EP = int(os.environ.get("EP_DEC", EP_DEC))
BACKEND = os.environ.get(
    "BLAZE_BACKEND", "metal" if platform.system() == "Darwin" else "cuda")
TORCH_DEVICE = os.environ.get(
    "BLAZE_TORCH_DEVICE",
    "mps" if BACKEND == "metal" else
    (f"cuda:{DEVICE}" if BACKEND == "cuda" else "cpu"))
POLICY_MODE = os.environ.get("POLICY_MODE", "sampled").lower()


def as_torch(x, dev):
    if isinstance(x, torch.Tensor):
        return x.to(dev)
    return torch.as_tensor(x, device=dev)


def torch_obs(result, dev):
    return tuple(as_torch(x, dev) for x in result)


def env_action_rows(a, dev):
    # PyTorch MPS has no float64, while the public Blaze action ABI is double.
    # Decode full chain rows explicitly on CPU; VecBlaze accounts for the
    # subsequent host transfer into the hybrid backend.
    if BACKEND == "metal":
        return acts_to_rows(a.detach().cpu(), torch.device("cpu"))
    return acts_to_rows(a, dev)


def main():
    torch.manual_seed(0)
    if BACKEND not in ("cpu", "cuda", "metal"):
        raise ValueError("BLAZE_BACKEND must be cpu, cuda, or metal")
    dev = torch.device(TORCH_DEVICE)
    net = ChainPolicy().to(dev)
    net_file = os.environ.get("CHAIN_NET", "chain_net_cu.pt")
    net.load_state_dict(torch.load(os.path.join(OUT, net_file),
                                   weights_only=True, map_location=dev))
    net.eval()

    paths = [os.path.join(SNAPS, f"s{s}_t0.bsnp") for s in SEEDS]
    n = len(SEEDS) * LANES_PER
    env = VecBlaze(n, device=DEVICE, backend=BACKEND,
                   output_device="mps" if BACKEND == "metal" and
                   dev.type == "mps" else None)
    env.set_success_item(0 if DIAMOND_CHAIN else 50)
    env.load_snapshots(paths)
    env.assign([i // LANES_PER for i in range(n)])
    env.reset()

    # Match training's zero-scripted-action reset contract: the first action
    # is produced by the policy from a blank reset observation.
    stack = torch.zeros((n, NPLANES * STACK, 36, 64),
                        dtype=torch.uint8, device=dev)
    best = torch.zeros((n, 9), dtype=torch.int32, device=dev)
    best_iron = torch.zeros((n, 4), dtype=torch.int32, device=dev)
    best_diamond = torch.zeros((n, 6), dtype=torch.int32, device=dev)
    policy_stage = torch.zeros(n, dtype=torch.int64, device=dev)
    scal_full = blank_scal(np.zeros(n, dtype=np.int64), dev)
    finished = torch.zeros(n, dtype=torch.bool, device=dev)
    succ = torch.zeros(n, dtype=torch.bool, device=dev)
    ep_dec = torch.zeros(n, dtype=torch.float32, device=dev)

    for t in range(EP):
        with torch.no_grad():
            logits, _ = net(obs_float(stack), scal_full)
            if POLICY_MODE == "greedy":
                a = torch.stack([lg.argmax(dim=1) for lg in logits], dim=1)
            elif POLICY_MODE == "sampled":
                a = torch.stack(
                    [torch.distributions.Categorical(logits=lg).sample()
                     for lg in logits], dim=1)
            else:
                raise ValueError("POLICY_MODE must be sampled or greedy")
        cam, depth, edge, scal, rew, done, pose = torch_obs(env.step(
            env_action_rows(a, dev), repeat=REPEAT), dev)
        status = as_torch(env.status, dev)
        alive = ~finished
        best[alive] = torch.maximum(best[alive], status[alive, :9])
        best_iron[alive] = torch.maximum(best_iron[alive],
                                         status[alive, 13:17])
        best_diamond[alive] = torch.maximum(best_diamond[alive],
                                            status[alive, 17:23])
        full_tools = (status[:, 18:23] >= 1).all(dim=1)
        step_succ = full_tools if DIAMOND_CHAIN else (done == 1)
        succ |= step_succ & alive
        finished |= (done > 0) | step_succ
        ep_dec += 1
        frame = build_frame(cam, depth, edge)
        stack = torch.cat([stack[:, NPLANES:], frame], dim=1)
        policy_stage = stage_of_best(best, best_iron, best_diamond)
        scal_full = build_scal(scal, status, pose, ep_dec / EP,
                               policy_stage)
        if finished.all():
            break

    reach = stage_of_best(best, best_iron, best_diamond)
    reach[succ] = N_STAGES
    reach = reach.view(len(SEEDS), LANES_PER).cpu().numpy()
    print(f"net {net_file}  {POLICY_MODE}  {LANES_PER} lanes/seed  "
          f"{EP} decisions  backend={env.backend} policy={dev}")
    print("seed    " + "  ".join(f"{m:>7s}" for m in
                                 (*MILE_NAMES[1:], "COMPLETE")))
    for i, s in enumerate(SEEDS):
        row = [float((reach[i] >= m).mean()) for m in range(1, N_STAGES + 1)]
        ho = "*" if s in HELD_OUT else " "
        print(f"s{s:<4d}{ho}  " + "  ".join(f"{v:7.2f}" for v in row))
    allr = reach.reshape(-1)
    print("mean    " + "  ".join(
        f"{float((allr >= m).mean()):7.2f}" for m in range(1, N_STAGES + 1)))
    out_path = os.environ.get("EVAL_JSON")
    if out_path:
        import json
        payload = {
            "checkpoint": net_file, "policy_mode": POLICY_MODE,
            "backend": env.backend, "policy_device": str(dev),
            "lanes_per_seed": LANES_PER, "decisions": EP,
            "milestones": list(MILE_NAMES[1:]) + ["complete"],
            "seeds": {
                str(seed): {
                    "held_out": seed in HELD_OUT,
                    "rates": [float((reach[i] >= m).mean())
                              for m in range(1, N_STAGES + 1)],
                } for i, seed in enumerate(SEEDS)
            },
        }
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
    env.close()


if __name__ == "__main__":
    main()
