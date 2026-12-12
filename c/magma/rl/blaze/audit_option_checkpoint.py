#!/usr/bin/env python3
"""Fail-closed tensor audit for one-option PPO checkpoints."""

import argparse
import hashlib
import json
import os

import torch


OPTION_PREFIXES = (
    "option_down.", "option_up.", "option_biases.", "option_memory.",
    "option_inventory.", "option_search_progress.",
    "option_table_close.")
CRITIC_PREFIXES = ("value.", "value_fc.")


def tensor_hash(named):
    digest = hashlib.sha256()
    for key, value in sorted(named.items()):
        contiguous = value.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(contiguous.dtype).encode())
        digest.update(bytes(contiguous.untyped_storage()))
    return digest.hexdigest()


def audit(before_path, after_path, option):
    before = torch.load(before_path, map_location="cpu", weights_only=True)
    after = torch.load(after_path, map_location="cpu", weights_only=True)
    if set(before) != set(after):
        raise RuntimeError("checkpoint tensor-key sets differ")
    option = int(option)
    allowed_actor = tuple(f"{prefix}{option}" for prefix in OPTION_PREFIXES)
    changed = {}
    forbidden = {}
    for key in sorted(before):
        if torch.equal(before[key], after[key]):
            continue
        delta = float((after[key] - before[key]).abs().max())
        changed[key] = delta
        if not key.startswith(CRITIC_PREFIXES + allowed_actor):
            forbidden[key] = delta
    if forbidden:
        raise RuntimeError(f"option-isolation violation: {forbidden}")
    trained_actor = {
        key: value for key, value in after.items()
        if key.startswith(allowed_actor)}
    protected_actor = {
        key: value for key, value in after.items()
        if (key.startswith(("conv.", "fc.", "policy_logits."))
            or any(key.startswith(prefix) for prefix in OPTION_PREFIXES))
        and not key.startswith(allowed_actor)}
    protected_before = {key: before[key] for key in protected_actor}
    if any(not torch.equal(protected_before[key], protected_actor[key])
           for key in protected_actor):
        raise RuntimeError("protected actor tensors changed")
    unchanged_actor = {
        key: value for key, value in after.items()
        if (key.startswith(("conv.", "fc.", "policy_logits."))
            or any(key.startswith(prefix) for prefix in OPTION_PREFIXES))
        and not key.startswith(allowed_actor)}
    return {
        "before": os.path.abspath(before_path),
        "after": os.path.abspath(after_path),
        "trained_option": option,
        "changed_tensors": changed,
        "changed_tensor_count": len(changed),
        "forbidden_changed_tensors": {},
        "all_actor_outside_trained_option_byte_exact": True,
        "trained_option_actor_tensor_sha256": tensor_hash(trained_actor),
        "protected_actor_byte_exact": True,
        "protected_actor_tensor_sha256_before":
            tensor_hash(protected_before),
        "protected_actor_tensor_sha256_after":
            tensor_hash(protected_actor),
        "unchanged_actor_tensor_sha256": tensor_hash(unchanged_actor),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--option", required=True, type=int)
    parser.add_argument("--output")
    args = parser.parse_args()
    report = audit(args.before, args.after, args.option)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        temporary = args.output + f".tmp.{os.getpid()}"
        os.makedirs(os.path.dirname(os.path.abspath(args.output)),
                    exist_ok=True)
        try:
            with open(temporary, "w") as stream:
                stream.write(text)
            os.replace(temporary, args.output)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    print(text, end="")


if __name__ == "__main__":
    main()
