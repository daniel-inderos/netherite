#!/usr/bin/env python3
"""Fail-closed actual-Categorical support audit on stored option-22 rows."""
import argparse
import glob
import json
import os

import numpy as np
import torch

os.environ.setdefault("DIAMOND_CHAIN", "1")
os.environ.setdefault("BLAZE_BACKEND", "metal")

import ppo_chain_cu as trainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("explicit Metal option-22 audit requires MPS")
    device = torch.device("mps")
    net = trainer.ChainPolicy().to(device)
    migration = trainer.load_policy_state(net, args.checkpoint, device)
    if migration:
        raise RuntimeError(f"unexpected audit checkpoint migration: {migration}")
    net.eval()
    minima = torch.ones(len(trainer.HEADS), device=device)
    maxima = torch.zeros(len(trainer.HEADS), device=device)
    rows = 0
    saved_option_mismatches = 0
    files = sorted(glob.glob(os.path.join(
        os.path.abspath(args.dataset), "chunk_*.npz")))
    if not files:
        raise RuntimeError("stored trajectory dataset has no chunks")
    with torch.no_grad():
        for path in files:
            with np.load(path, allow_pickle=False) as saved:
                options = saved["public_option"].reshape(-1)
                scalar_options = np.rint(
                    saved["public_scalars"][..., 0]
                    * (trainer.N_STAGES - 1)).astype(np.int64).reshape(-1)
                saved_option_mismatches += int(np.count_nonzero(
                    (options == trainer.IRON_SEARCH_OPTION)
                    & (scalar_options != trainer.IRON_SEARCH_OPTION)))
                selected = np.flatnonzero(
                    scalar_options == trainer.IRON_SEARCH_OPTION)
                observations = saved["policy_observation_stack"].reshape(
                    -1, *saved["policy_observation_stack"].shape[2:])
                scalars = saved["public_scalars"].reshape(
                    -1, saved["public_scalars"].shape[-1])
                rows += len(selected)
                for begin in range(0, len(selected), args.batch):
                    take = selected[begin:begin + args.batch]
                    obs = torch.from_numpy(observations[take]).to(device)
                    scal = torch.from_numpy(scalars[take]).to(device)
                    logits, _value = net(trainer.obs_float(obs), scal)
                    for head, head_logits in enumerate(logits):
                        distribution = torch.distributions.Categorical(
                            logits=head_logits, validate_args=False)
                        minima[head] = torch.minimum(
                            minima[head], distribution.probs.amin())
                        maxima[head] = torch.maximum(
                            maxima[head], (head_logits.max(dim=1).values
                                           - head_logits.min(dim=1).values)
                                          .max())
    minima_h = minima.cpu().numpy()
    maxima_h = maxima.cpu().numpy()
    if rows <= 0:
        raise RuntimeError("stored dataset contains no public option-22 rows")
    if (not np.isfinite(minima_h).all()
            or np.any(minima_h <= 0.0)):
        diagnostics = {
            trainer.HEAD_NAMES[index]: {
                "min_probability": float(minima_h[index]),
                "max_gap": float(maxima_h[index])}
            for index in range(len(trainer.HEADS))}
        raise RuntimeError(
            "actual option-22 Categorical retained zero support: "
            + json.dumps(diagnostics, sort_keys=True))
    if np.any(maxima_h > trainer.OPTION22_MAX_LOGIT_RANGE + 2e-5):
        raise RuntimeError("option-22 guarded range exceeded its hard maximum")
    result = {
        "dataset": os.path.abspath(args.dataset),
        "checkpoint": os.path.abspath(args.checkpoint),
        "checkpoint_sha256": trainer.file_sha256(args.checkpoint),
        "policy_parameter_sha256": trainer.policy_parameter_sha256(net),
        "decoder_source_sha256": trainer.file_sha256(trainer.__file__),
        "stored_option22_rows": rows,
        "chunk_count": len(files),
        "saved_public_option_scalar_mismatches": saved_option_mismatches,
        "min_actual_categorical_probability_by_head": {
            trainer.HEAD_NAMES[index]: float(value)
            for index, value in enumerate(minima_h)},
        "max_pairwise_logit_gap_by_head": {
            trainer.HEAD_NAMES[index]: float(value)
            for index, value in enumerate(maxima_h)},
        "all_16_heads_strictly_positive_float32_support": True,
        "max_pairwise_gap_at_most": trainer.OPTION22_MAX_LOGIT_RANGE,
        "sampled_rows_read_only": True,
    }
    tmp = os.path.abspath(args.output) + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(tmp, os.path.abspath(args.output))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
