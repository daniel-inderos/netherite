#!/usr/bin/env python3
"""Static/tensor contract checks for the hierarchical diamond trainer."""
import os

os.environ["CHAIN_MODE"] = "diamond"
os.environ.setdefault("BLAZE_BACKEND", "cpu")
os.environ.setdefault("BLAZE_TORCH_DEVICE", "cpu")

import torch
import numpy as np

import ppo_chain_cu as p


def main():
    assert p.DIAMOND_CHAIN and p.IRON_CHAIN
    assert p.HEADS[6] == 14 and p.NHEAD == 10
    assert p.NPLANES == 12 and p.N_STAGES == 17

    cam = torch.zeros((2, 36, 64), dtype=torch.int16)
    cam[0, 18, 32] = 15
    cam[1, 18, 32] = 56
    dep = torch.zeros_like(cam, dtype=torch.uint8)
    edge = torch.zeros_like(dep)
    frame = p.build_frame(cam, dep, edge)
    assert frame.shape == (2, 12, 36, 64)
    assert frame[0, 3, 18, 32] == 1       # iron plane
    assert frame[1, 4, 18, 32] == 1       # diamond plane

    status = torch.zeros((2, 23), dtype=torch.int32)
    pose = torch.zeros((2, 5))
    scal = torch.zeros((2, 6))
    stages = torch.tensor([0, 16])
    s = p.build_scal(scal, status, pose, torch.zeros(2), stages)
    assert s.shape == (2, p.NSCAL)
    assert s[0, -p.N_STAGES] == 1 and s[1, -1] == 1

    best = torch.zeros((1, 9), dtype=torch.int32)
    iron = torch.zeros((1, 4), dtype=torch.int32)
    diamond = torch.zeros((1, 6), dtype=torch.int32)
    best[0, p.IX_LOG] = 3
    best[0, p.IX_WPICK] = 1
    best[0, p.IX_COBBLE] = 3
    best[0, p.IX_COAL] = 2
    best[0, p.IX_TORCH] = 1
    best[0, p.IX_SPICK] = 1
    iron[0] = torch.tensor([1, 6, 6, 1])
    diamond[0] = torch.tensor([8, 1, 1, 1, 1, 0])
    assert int(p.stage_of_best(best, iron, diamond)[0]) == 16
    no_prereq = torch.zeros_like(best)
    assert int(p.stage_of_best(no_prereq, iron, diamond)[0]) == 0

    a = torch.zeros((1, p.NHEAD), dtype=torch.int64)
    a[0, 6] = 13                         # craft index 12
    a[0, 9] = 1                          # smelt
    row = p.acts_to_rows(a, torch.device("cpu"))
    assert row.shape == (1, 13)
    assert row[0, 10] == 12 and row[0, 12] == 1
    curr = p.StageCurriculum(1, np.random.default_rng(7))
    curr.avail[:] = True
    _, sampled_stages = curr.sample(1000)
    assert sampled_stages.min() >= 0 and sampled_stages.max() < p.N_STAGES
    print("test_diamond_chain: 23-col obs, hierarchy, ore planes, actions OK")


if __name__ == "__main__":
    main()
