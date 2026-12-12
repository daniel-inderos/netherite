#!/usr/bin/env python3
"""Outcome-only option-22 update from frozen sampled-policy trajectories.

The input is exactly three strict stage-22 geometry datasets produced by
``ppo_chain_cu.py``.  Every remaining geometry is absent from collection and
remains a selection holdout.  Every sampled ABI-15 row, behavior log probability,
ordinary public observation, success, and failure remains in the durable
dataset.  Optimization places one sparse reward on each genuine live ore0->1
transition, discounts it backward through every retained policy step, and
uses a per-geometry empirical time baseline over successes and failures in a
clipped importance-weighted policy-gradient objective.  The resulting
``return - baseline`` advantages are exactly GAE(lambda=1): credit decays only
by the declared gamma, with no additional hidden window or lambda decay.  It
never uses an oracle action, action label filter, target coordinate, geometry
feature, mask, or invented row.
"""
import argparse
import copy
import glob
import hashlib
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

os.environ.setdefault("DIAMOND_CHAIN", "1")
os.environ.setdefault("BLAZE_BACKEND", "metal")

import ppo_chain_cu as trainer


OPTION = trainer.IRON_SEARCH_OPTION
# Lambda one makes GAE telescope exactly to the sparse discounted return minus
# the public-time baseline.  Keep this explicit so the effective credit horizon
# cannot silently diverge from the declared gamma.
GAE_LAMBDA = 1.0
ACTIVE_PARAMETER_GROUPS = (
    "option_down", "option_up", "option_memory", "option_inventory",
    "option_search_progress", "option_table_close", "option_biases")


def write_json_atomic(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(tmp, path)


def tensor_sha256(value):
    value = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(np.asarray(value.shape, dtype="<i8").tobytes())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def option22_parameter_names(net):
    allowed = set()
    for group in ACTIVE_PARAMETER_GROUPS:
        allowed.add(f"{group}.{OPTION}")
    names = {name for name, _parameter in net.named_parameters()}
    missing = allowed - names
    if missing:
        raise RuntimeError(f"missing option-22 parameters: {sorted(missing)}")
    return allowed


def load_manifest(root):
    root = os.path.abspath(root)
    path = os.path.join(root, "manifest.json")
    with open(path, encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest.get("dataset_version") != trainer.IRON_OUTCOME_DATASET_VERSION:
        raise RuntimeError(f"unsupported outcome dataset version: {path}")
    if not manifest.get("holdout_geometries_absent"):
        raise RuntimeError(f"geometry holdouts were not absent: {path}")
    if not manifest.get("every_action_float32_nonzero_support"):
        raise RuntimeError(f"actual sampler support was not proven: {path}")
    if manifest.get("float32_probability_underflow_heads"):
        raise RuntimeError(f"float32 sampler underflow in {path}")
    for field in ("all_sampled_rows_retained", "successes_and_failures_retained",
                  "zero_updates", "sampled_action_rows_authoritative"):
        if not manifest.get(field):
            raise RuntimeError(f"dataset lacks {field}: {path}")
    for record in manifest["chunks"]:
        chunk_path = os.path.join(root, record["file"])
        if trainer.file_sha256(chunk_path) != record["sha256"]:
            raise RuntimeError(f"outcome chunk hash mismatch: {chunk_path}")
    return root, manifest


def validate_split(dataset_records, holdouts, expected_policy_sha256):
    holdouts = tuple(sorted(int(value) for value in holdouts))
    counts = {int(manifest["geometry_count"])
              for _root, manifest in dataset_records}
    if len(counts) != 1:
        raise RuntimeError("dataset geometry counts differ")
    anchors = trainer.validate_iron_outcome_training_split(
        [manifest["anchor_index"] for _root, manifest in dataset_records],
        holdouts, geometry_count=counts.pop())
    split_hashes = {manifest.get("split_manifest_sha256")
                    for _root, manifest in dataset_records}
    if len(split_hashes) != 1 or None in split_hashes:
        raise RuntimeError("dataset split manifest hashes differ")
    for _root, manifest in dataset_records:
        if tuple(manifest["geometry_holdout_indices"]) != holdouts:
            raise RuntimeError("dataset geometry-holdout declarations differ")
        if tuple(manifest["training_geometry_indices"]) != anchors:
            raise RuntimeError("dataset training-geometry declarations differ")
        if manifest["behavior_policy_parameter_sha256"] != \
                expected_policy_sha256:
            raise RuntimeError("dataset behavior policy hash mismatch")
    return anchors


def scan_dataset(root, manifest, gamma):
    episodes = {record["lineage"]: record
                for record in manifest["episode_audit"]}
    if len(episodes) != manifest["episodes"]:
        raise RuntimeError("episode lineage audit is not unique/exact")
    counts = {lineage: 0 for lineage in episodes}
    episode_elapsed = {lineage: [] for lineage in episodes}
    transition_events = {}
    for event in manifest["completion_events"]:
        lineage = event["lineage"]
        if lineage not in episodes or not episodes[lineage]["live_completion"]:
            raise RuntimeError("completion event lacks successful episode")
        if lineage in transition_events:
            raise RuntimeError("duplicate live transition event")
        if not (int(event["prior_current_iron"]) == 0
                and int(event["post_current_iron"]) >= 1
                and int(event["prior_held_tool"]) == 274
                and int(event["post_held_tool"]) == 274
                and int(event["prior_container"]) == 0
                and int(event["post_container"]) == 0
                and int(event["stage_before"]) == 22
                and int(event["stage_after"]) == 23
                and not bool(event["environment_done"])):
            raise RuntimeError("invalid sparse ore0->1 completion event")
        transition_events[lineage] = event
    row_count = 0
    for chunk in manifest["chunks"]:
        path = os.path.join(root, chunk["file"])
        with np.load(path, allow_pickle=False) as saved:
            lineages = saved["sampled_lineage_id"].astype("U64")
            options = saved["public_option"]
            scalar_options = np.rint(
                saved["public_scalars"][..., 0]
                * (trainer.N_STAGES - 1)).astype(np.int64)
            actions = saved["categorical_actions"].astype(np.int64)
            rows = saved["sampled_action_rows_abi15"]
            elapsed = saved["public_elapsed_decision"]
            decoded = trainer.acts_to_rows(
                torch.from_numpy(actions.reshape(-1, actions.shape[-1])),
                torch.device("cpu")).numpy().reshape(rows.shape)
            if not np.array_equal(decoded, rows):
                raise RuntimeError(f"sampled ABI-15 row mismatch: {path}")
            for lineage in np.unique(lineages):
                if lineage not in episodes:
                    continue
                count = int(np.count_nonzero(
                    (lineages == lineage) & (options == OPTION)
                    & (scalar_options == OPTION)))
                counts[lineage] += count
                row_count += count
                mask = ((lineages == lineage) & (options == OPTION)
                        & (scalar_options == OPTION))
                episode_elapsed[lineage].extend(
                    elapsed[mask].astype(np.int64).tolist())
                event = transition_events.get(lineage)
                if event is not None:
                    event_mask = mask & (
                        elapsed + 1 == int(event["elapsed_decision_after_step"]))
                    if np.count_nonzero(event_mask):
                        if np.count_nonzero(event_mask) != 1:
                            raise RuntimeError("transition event row is not unique")
                        event_row = rows[event_mask][0]
                        if trainer.sampled_action_row_sha256(event_row) != \
                                event["sampled_action_row_sha256"]:
                            raise RuntimeError(
                                "transition sampled-action hash mismatch")
    if any(count <= 0 for count in counts.values()):
        missing = [lineage for lineage, count in counts.items() if count <= 0]
        raise RuntimeError(f"considered episodes lack option-22 rows: {missing}")
    successes = sum(bool(record["live_completion"])
                    for record in episodes.values())
    if successes != manifest["successes"]:
        raise RuntimeError("manifest success count disagrees with episode audit")
    if successes != len(transition_events):
        raise RuntimeError("successful episodes lack exact transition events")
    credit, baseline = discounted_transition_credit(
        episode_elapsed,
        {lineage: int(event["elapsed_decision_after_step"])
         for lineage, event in transition_events.items()}, gamma)
    return episodes, counts, row_count, credit, baseline


def selected_rows(saved, episodes):
    lineages = saved["sampled_lineage_id"].astype("U64")
    options = saved["public_option"]
    selected = np.zeros(lineages.shape, dtype=bool)
    for lineage in episodes:
        selected |= (lineages == lineage)
    scalar_options = np.rint(
        saved["public_scalars"][..., 0] * (trainer.N_STAGES - 1)).astype(
            np.int64)
    selected &= (options == OPTION) & (scalar_options == OPTION)
    return selected


def discounted_transition_credit(episode_elapsed, success_after, gamma):
    """Build action-independent temporal credit for one geometry.

    A genuine live 0 -> 1 transition pays one sparse reward on the sampled
    row that caused it.  Earlier retained option-22 rows receive the standard
    discounted return ``gamma ** distance``; failed trajectories receive zero
    return.  At each public elapsed decision, the empirical baseline is the
    mean return over every success and failure still represented there.  The
    resulting advantage is the lambda=1 GAE identity, ``G_t - V_t``; because
    lambda is one, gamma is the only temporal decay.  Neither actions nor
    observations enter this construction.
    """
    if not 0.0 < gamma <= 1.0:
        raise ValueError("gamma must be in (0, 1]")
    returns = {}
    baseline_sum = {}
    baseline_count = {}
    for lineage, elapsed_values in episode_elapsed.items():
        elapsed = np.asarray(elapsed_values, dtype=np.int64)
        if elapsed.ndim != 1 or not len(elapsed):
            raise RuntimeError("temporal credit requires nonempty sequences")
        elapsed = np.sort(elapsed)
        if len(np.unique(elapsed)) != len(elapsed) or (
                len(elapsed) > 1 and not np.all(np.diff(elapsed) == 1)):
            raise RuntimeError(
                f"non-contiguous/replayed elapsed sequence: {lineage}")
        event_after = success_after.get(lineage)
        if event_after is None:
            value = np.zeros(len(elapsed), dtype=np.float64)
        else:
            event_after = int(event_after)
            event_row = event_after - 1
            if event_row not in elapsed:
                raise RuntimeError(
                    f"live transition row absent from trajectory: {lineage}")
            if int(elapsed[-1]) != event_row:
                raise RuntimeError(
                    f"option-22 rows continue after live transition: {lineage}")
            distance = event_row - elapsed
            value = np.power(float(gamma), distance, dtype=np.float64)
            if value[-1] != 1.0:
                raise RuntimeError("transition row did not receive unit reward")
        returns[lineage] = (elapsed, value)
        for decision, item in zip(elapsed.tolist(), value.tolist()):
            baseline_sum[decision] = baseline_sum.get(decision, 0.0) + item
            baseline_count[decision] = baseline_count.get(decision, 0) + 1
    baseline = {decision: baseline_sum[decision] / baseline_count[decision]
                for decision in baseline_sum}
    credit = {}
    for lineage, (elapsed, value) in returns.items():
        advantage = np.asarray(
            [item - baseline[int(decision)]
             for decision, item in zip(elapsed, value)], dtype=np.float32)
        credit[lineage] = {
            "start": int(elapsed[0]),
            "end": int(elapsed[-1]),
            "returns": value.astype(np.float32),
            "advantages": advantage,
        }
    return credit, baseline


def credit_for_rows(lineages, elapsed, credit):
    """Look up precomputed temporal advantages without reading actions."""
    lineages = np.asarray(lineages).astype("U64")
    elapsed = np.asarray(elapsed, dtype=np.int64)
    if lineages.shape != elapsed.shape:
        raise ValueError("lineage/elapsed credit shapes differ")
    result = np.empty(lineages.shape, dtype=np.float32)
    for lineage in np.unique(lineages):
        if lineage not in credit:
            raise RuntimeError(f"unknown temporal-credit lineage: {lineage}")
        mask = lineages == lineage
        record = credit[lineage]
        offsets = elapsed[mask] - record["start"]
        if np.any(offsets < 0) or np.any(offsets >= len(
                record["advantages"])):
            raise RuntimeError(f"temporal-credit row out of range: {lineage}")
        result[mask] = record["advantages"][offsets]
    return result


def clipped_outcome_surrogate(ratio, advantage, clip):
    """Standard sign-correct PPO surrogate for sampled outcome credit."""
    clipped = ratio.clamp(1.0 - clip, 1.0 + clip)
    return torch.minimum(ratio * advantage, clipped * advantage), clipped


def option22_parameters(net):
    named = dict(net.named_parameters())
    return [named[name] for name in sorted(option22_parameter_names(net))]


def geometry_row_weight(geometry_count, geometry_rows):
    """Equal whole-geometry weight without depending on row count."""
    if geometry_count <= 0 or geometry_rows <= 0:
        raise ValueError("geometry count and row count must be positive")
    return 1.0 / (float(geometry_count) * float(geometry_rows))


def recompute_behavior_logp_error(net, device, dataset, episodes, microbatch):
    """Check stored old log-p on one hashed chunk before any update."""
    root, manifest = dataset
    path = os.path.join(root, manifest["chunks"][0]["file"])
    maximum = 0.0
    with np.load(path, allow_pickle=False) as saved:
        mask = selected_rows(saved, episodes)
        flat = np.flatnonzero(mask.reshape(-1))
        observations = saved["policy_observation_stack"].reshape(
            -1, *saved["policy_observation_stack"].shape[2:])[flat]
        scalars = saved["public_scalars"].reshape(
            -1, saved["public_scalars"].shape[-1])[flat]
        actions = saved["categorical_actions"].reshape(
            -1, saved["categorical_actions"].shape[-1])[flat]
        old_logp = saved["behavior_log_probability"].reshape(-1)[flat]
    with torch.no_grad():
        for begin in range(0, len(flat), microbatch):
            end = min(begin + microbatch, len(flat))
            obs = torch.from_numpy(observations[begin:end]).to(device)
            scal = torch.from_numpy(scalars[begin:end]).to(device)
            act = torch.from_numpy(actions[begin:end].astype(
                np.int64, copy=False)).to(device)
            old = torch.from_numpy(old_logp[begin:end]).to(device)
            logits, _value = net(trainer.obs_float(obs), scal)
            new = torch.stack(tuple(
                torch.log_softmax(head, dim=1).gather(
                    1, act[:, index:index + 1]).squeeze(1)
                for index, head in enumerate(logits)), dim=1).sum(dim=1)
            maximum = max(maximum, float((new - old).abs().max().cpu()))
    return maximum


def evaluate_post_update_shift(net, device, datasets, scans, microbatch,
                               clip):
    """Measure the learned behavior shift on every retained training row."""
    weighted_kl = 0.0
    weighted_ratio = 0.0
    weighted_clip = 0.0
    total_weight = 0.0
    minimum_probability = [1.0] * len(trainer.HEADS)
    with torch.no_grad():
        for dataset_index, (root, manifest) in enumerate(datasets):
            episodes, _counts, geometry_rows, _credit, _baseline = \
                scans[dataset_index]
            row_weight = geometry_row_weight(len(datasets), geometry_rows)
            for chunk in manifest["chunks"]:
                path = os.path.join(root, chunk["file"])
                with np.load(path, allow_pickle=False) as saved:
                    mask = selected_rows(saved, episodes)
                    flat = np.flatnonzero(mask.reshape(-1))
                    if not len(flat):
                        continue
                    observations = saved["policy_observation_stack"].reshape(
                        -1, *saved["policy_observation_stack"].shape[2:])[flat]
                    scalars = saved["public_scalars"].reshape(
                        -1, saved["public_scalars"].shape[-1])[flat]
                    actions = saved["categorical_actions"].reshape(
                        -1, saved["categorical_actions"].shape[-1])[flat]
                    old_logp = saved["behavior_log_probability"].reshape(-1)[flat]
                for begin in range(0, len(flat), microbatch):
                    end = min(begin + microbatch, len(flat))
                    obs = torch.from_numpy(observations[begin:end]).to(device)
                    scal = torch.from_numpy(scalars[begin:end]).to(device)
                    act = torch.from_numpy(actions[begin:end].astype(
                        np.int64, copy=False)).to(device)
                    old = torch.from_numpy(old_logp[begin:end]).to(device)
                    logits, _value = net(trainer.obs_float(obs), scal)
                    new = torch.stack(tuple(
                        torch.log_softmax(head, dim=1).gather(
                            1, act[:, index:index + 1]).squeeze(1)
                        for index, head in enumerate(logits)), dim=1).sum(dim=1)
                    logratio = new - old
                    ratio = torch.exp(logratio)
                    approximate_kl = (ratio - 1.0) - logratio
                    if not (torch.isfinite(ratio).all()
                            and torch.isfinite(approximate_kl).all()):
                        raise RuntimeError("non-finite post-update policy shift")
                    count_weight = row_weight * ratio.numel()
                    weighted_kl += row_weight * float(
                        approximate_kl.sum().cpu())
                    weighted_ratio += row_weight * float(ratio.sum().cpu())
                    weighted_clip += row_weight * int((
                        (ratio < 1.0 - clip) | (ratio > 1.0 + clip)
                    ).sum().cpu())
                    total_weight += count_weight
                    for index, head in enumerate(logits):
                        probability = torch.distributions.Categorical(
                            logits=head).probs
                        minimum_probability[index] = min(
                            minimum_probability[index],
                            float(probability.min().cpu()))
    if abs(total_weight - 1.0) > 1e-5:
        raise RuntimeError(
            f"post-update geometry weights do not sum to one: {total_weight}")
    if any(value <= 0.0 for value in minimum_probability):
        raise RuntimeError("post-update actual Categorical lost support")
    return {
        "post_update_approximate_kl": weighted_kl / total_weight,
        "post_update_mean_importance_ratio": weighted_ratio / total_weight,
        "post_update_clip_fraction": weighted_clip / total_weight,
        "post_update_min_probability_by_head": {
            name: minimum_probability[index]
            for index, name in enumerate(trainer.HEAD_NAMES)},
    }


def save_candidate(net, path, baseline_state, allowed_names, telemetry):
    state = net.state_dict()
    changed = []
    for name, before in baseline_state.items():
        if not torch.equal(before, state[name].detach().cpu()):
            changed.append(name)
            if name not in allowed_names:
                raise RuntimeError(f"inactive tensor changed: {name}")
    if not changed:
        raise RuntimeError("outcome update changed no option-22 tensor")
    torch.save(state, path)
    telemetry = dict(telemetry)
    telemetry.update({
        "checkpoint": os.path.abspath(path),
        "checkpoint_sha256": trainer.file_sha256(path),
        "policy_parameter_sha256": trainer.policy_parameter_sha256(net),
        "changed_tensors": changed,
        "changed_tensor_sha256": {
            name: tensor_sha256(state[name]) for name in changed},
        "inactive_tensors_byte_exact": True,
    })
    write_json_atomic(path + ".json", telemetry)
    return telemetry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", action="append", required=True)
    parser.add_argument("--holdout", type=int, action="append", required=True)
    parser.add_argument("--warm", required=True)
    parser.add_argument("--behavior-policy")
    parser.add_argument("--expected-policy-sha256", required=True)
    parser.add_argument("--expected-warm-policy-sha256")
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--optimizer", choices=("adam", "sgd"),
                        default="adam")
    parser.add_argument("--clip", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--max-kl", type=float, default=0.02)
    parser.add_argument("--microbatch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if len(args.dataset) != 3:
        raise ValueError("exactly three training geometry datasets are required")
    if args.epochs != 1:
        raise ValueError("outcome training is restricted to one on-policy epoch")
    if args.learning_rate <= 0 or args.microbatch <= 0:
        raise ValueError("positive epochs, learning rate, and microbatch required")
    if not 0.0 < args.gamma <= 1.0 or args.max_kl <= 0.0:
        raise ValueError("gamma/max-kl are out of range")
    if not torch.backends.mps.is_available():
        raise RuntimeError("explicit Metal outcome training requires MPS")
    device = torch.device("mps")
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    datasets = [load_manifest(root) for root in args.dataset]
    anchors = validate_split(
        datasets, args.holdout, args.expected_policy_sha256)
    scans = [scan_dataset(root, manifest, args.gamma)
             for root, manifest in datasets]

    net = trainer.ChainPolicy().to(device)
    migration = trainer.load_policy_state(net, args.warm, device)
    if migration:
        raise RuntimeError(f"outcome warm checkpoint unexpectedly migrated: {migration}")
    warm_policy_sha256 = trainer.policy_parameter_sha256(net)
    expected_warm = args.expected_warm_policy_sha256 or \
        args.expected_policy_sha256
    if warm_policy_sha256 != expected_warm:
        raise RuntimeError("loaded outcome warm-policy hash mismatch")
    behavior_path = args.behavior_policy or args.warm
    behavior_net = trainer.ChainPolicy().to(device)
    behavior_migration = trainer.load_policy_state(
        behavior_net, behavior_path, device)
    if behavior_migration:
        raise RuntimeError(
            "outcome behavior checkpoint unexpectedly migrated: "
            f"{behavior_migration}")
    if trainer.policy_parameter_sha256(behavior_net) != \
            args.expected_policy_sha256:
        raise RuntimeError("loaded outcome behavior-policy hash mismatch")
    behavior_net.eval()
    baseline_state = {name: value.detach().cpu().clone()
                      for name, value in net.state_dict().items()}
    allowed_names = option22_parameter_names(net)
    for name, parameter in net.named_parameters():
        parameter.requires_grad_(name in allowed_names)
    parameters = option22_parameters(net)
    optimizer = (torch.optim.Adam(parameters, lr=args.learning_rate)
                 if args.optimizer == "adam" else
                 torch.optim.SGD(parameters, lr=args.learning_rate))

    behavior_logp_error = max(
        recompute_behavior_logp_error(
            behavior_net, device, dataset, scan[0], args.microbatch)
        for dataset, scan in zip(datasets, scans))
    if behavior_logp_error > 2e-4:
        raise RuntimeError(
            f"stored behavior logp mismatch before update: "
            f"{behavior_logp_error}")

    dataset_summary = []
    for (root, manifest), (episodes, counts, rows, credit, baseline) in zip(
            datasets, scans):
        failure_advantages = np.concatenate([
            record["advantages"] for lineage, record in credit.items()
            if not episodes[lineage]["live_completion"]])
        dataset_summary.append({
            "root": root,
            "manifest_sha256": trainer.file_sha256(
                os.path.join(root, "manifest.json")),
            "anchor_index": manifest["anchor_index"],
            "sampling_rng_seed": manifest["sampling_rng_seed"],
            "episodes": manifest["episodes"],
            "successes": manifest["successes"],
            "option22_rows": rows,
            "discount_gamma": args.gamma,
            "temporal_baseline_decisions": len(baseline),
            "failure_advantage_max": float(failure_advantages.max()),
            "failure_advantage_min": float(failure_advantages.min()),
            "success_lineages": sum(
                bool(record["live_completion"])
                for record in episodes.values()),
        })

    output_prefix = os.path.abspath(args.output_prefix)
    os.makedirs(os.path.dirname(output_prefix), exist_ok=True)
    started = time.time()
    candidates = []
    for epoch in range(1, args.epochs + 1):
        chunk_order = []
        for dataset_index, (root, manifest) in enumerate(datasets):
            chunk_order.extend((dataset_index, root, record["file"])
                               for record in manifest["chunks"])
        random.Random(args.seed + epoch).shuffle(chunk_order)
        ratio_sum = 0.0
        ratio_count = 0
        clip_count = 0
        approximate_kl_sum = 0.0
        entropy_sum = 0.0
        updated_chunks = 0
        optimizer.zero_grad(set_to_none=True)
        for dataset_index, root, filename in chunk_order:
            manifest = datasets[dataset_index][1]
            episodes, counts, geometry_rows, credit, _baseline = \
                scans[dataset_index]
            with np.load(os.path.join(root, filename), allow_pickle=False) as saved:
                mask = selected_rows(saved, episodes)
                flat = np.flatnonzero(mask.reshape(-1))
                if not len(flat):
                    continue
                lineages = saved["sampled_lineage_id"].astype("U64").reshape(-1)[flat]
                elapsed = saved["public_elapsed_decision"].reshape(-1)[flat]
                observations = saved["policy_observation_stack"].reshape(
                    -1, *saved["policy_observation_stack"].shape[2:])[flat]
                scalars = saved["public_scalars"].reshape(
                    -1, saved["public_scalars"].shape[-1])[flat]
                actions = saved["categorical_actions"].reshape(
                    -1, saved["categorical_actions"].shape[-1])[flat]
                old_logp = saved["behavior_log_probability"].reshape(-1)[flat]
                advantages = credit_for_rows(lineages, elapsed, credit)
                # Each geometry contributes exactly one third of the actor
                # objective. Every retained option-22 row is included; no
                # action, outcome window, or trajectory length is selected.
                weights = np.full(
                    len(lineages),
                    geometry_row_weight(len(datasets), geometry_rows),
                    dtype=np.float32)
            chunk_weight = float(weights.sum())
            if not math.isfinite(chunk_weight) or chunk_weight <= 0.0:
                raise RuntimeError("invalid trajectory-balanced chunk weight")
            for begin in range(0, len(flat), args.microbatch):
                end = min(begin + args.microbatch, len(flat))
                obs = torch.from_numpy(observations[begin:end]).to(device)
                scal = torch.from_numpy(scalars[begin:end]).to(device)
                act = torch.from_numpy(actions[begin:end].astype(
                    np.int64, copy=False)).to(device)
                old = torch.from_numpy(old_logp[begin:end]).to(device)
                advantage = torch.from_numpy(advantages[begin:end]).to(device)
                weight = torch.from_numpy(weights[begin:end]).to(device)
                logits, _value = net(trainer.obs_float(obs), scal)
                new_head_logp = torch.stack(tuple(
                    torch.log_softmax(head, dim=1).gather(
                        1, act[:, index:index + 1]).squeeze(1)
                    for index, head in enumerate(logits)), dim=1)
                new = new_head_logp.sum(dim=1)
                ratio = torch.exp(new - old)
                surrogate, clipped = clipped_outcome_surrogate(
                    ratio, advantage, args.clip)
                # Each geometry contributes exactly one third over all of its
                # retained option-22 rows. Backpropagate every chunk into one
                # epoch-wide on-policy update; normalizing per chunk would
                # accidentally overweight short chunks and the longer-horizon
                # geometry.
                loss = -(surrogate * weight).sum()
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite outcome loss")
                loss.backward()
                with torch.no_grad():
                    ratio_sum += float(ratio.sum().cpu())
                    ratio_count += ratio.numel()
                    clip_count += int((ratio != clipped).sum().cpu())
                    approximate_kl_sum += float((old - new).sum().cpu())
                    entropy_sum += float(sum(
                        torch.distributions.Categorical(logits=head).entropy()
                        .sum() for head in logits).cpu())
            updated_chunks += 1
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        if not torch.isfinite(norm):
            raise RuntimeError("non-finite option-22 gradient norm")
        gradient_norm = float(norm.cpu())
        optimizer.step()
        post_shift = evaluate_post_update_shift(
            net, device, datasets, scans, args.microbatch, args.clip)
        if post_shift["post_update_approximate_kl"] > args.max_kl:
            raise RuntimeError(
                "post-update KL guard rejected candidate: "
                f"{post_shift['post_update_approximate_kl']} > "
                f"{args.max_kl}")
        checkpoint = f"{output_prefix}_epoch{epoch}.pt"
        telemetry = save_candidate(net, checkpoint, baseline_state,
                                   allowed_names, {
            "format": "stage22_outcome_policy_v1",
            "objective": (
                "clipped importance-weighted sparse-transition discounted "
                "policy gradient with per-geometry public-time baseline"),
            "action_label_filtering": False,
            "oracle_or_imitation_actions": False,
            "geometry_feature_or_target": False,
            "holdout_geometries": sorted(args.holdout),
            "training_geometry_indices": list(anchors),
            "datasets": dataset_summary,
            "behavior_policy_parameter_sha256": args.expected_policy_sha256,
            "behavior_checkpoint": os.path.abspath(behavior_path),
            "behavior_checkpoint_sha256": trainer.file_sha256(behavior_path),
            "warm_policy_parameter_sha256": warm_policy_sha256,
            "warm_checkpoint": os.path.abspath(args.warm),
            "warm_checkpoint_sha256": trainer.file_sha256(args.warm),
            "epoch": epoch,
            "learning_rate": args.learning_rate,
            "optimizer": args.optimizer,
            "clip": args.clip,
            "gamma": args.gamma,
            "gae_lambda": GAE_LAMBDA,
            "gae_identity": "lambda1_discounted_return_minus_baseline",
            "max_kl": args.max_kl,
            "microbatch": args.microbatch,
            "seed": args.seed,
            "updated_chunks": updated_chunks,
            "pre_update_mean_importance_ratio":
                ratio_sum / max(1, ratio_count),
            "pre_update_clip_fraction": clip_count / max(1, ratio_count),
            "pre_update_sampled_approximate_kl":
                approximate_kl_sum / max(1, ratio_count),
            "mean_total_head_entropy": entropy_sum / max(1, ratio_count),
            "epoch_preclip_gradient_norm": gradient_norm,
            "max_behavior_logp_recompute_error": behavior_logp_error,
            "elapsed_seconds": time.time() - started,
            "option23_and_pre22_byte_exact": True,
            "inactive_optimizer_moments_absent": True,
            "bounded_float32_sampler_support": True,
            **post_shift,
        })
        candidates.append(telemetry)
        print(json.dumps({
            "epoch": epoch,
            "checkpoint": checkpoint,
            "policy_parameter_sha256": telemetry["policy_parameter_sha256"],
            "kl": telemetry["post_update_approximate_kl"],
            "clip_fraction": telemetry["post_update_clip_fraction"],
            "changed_tensors": telemetry["changed_tensors"],
        }, sort_keys=True), flush=True)
    write_json_atomic(output_prefix + "_training.json", {
        "candidates": candidates,
        "holdout_geometries_never_loaded": sorted(args.holdout),
        "completed": True,
    })


if __name__ == "__main__":
    main()
