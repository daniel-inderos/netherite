#!/usr/bin/env python3
"""Regenerate a strict stage-22 bundle from an admitted ore1 cold trace.

Every environment action is read byte-for-byte from the ore1 bundle's
authoritative ABI-15 trace.  The replay neither calls a policy nor invents,
truncates, masks, or overwrites an action.  It captures the first live public
furnace 2 -> 0 transition whose progression state advances to stage 22, then
continues through the complete trace and requires the final world, inventory,
public frame stack, and public-history state to match the parent ore1 bundle.

The result is explicitly replay-derived from the same lineage.  It is useful
as a strict stage-22 restart anchor but never counts as a new independent
geometry or an independent learned-policy success.
"""

import argparse
import hashlib
import json
import os
import shutil
import tempfile

import numpy as np

os.environ.setdefault("DIAMOND_CHAIN", "1")

from blaze import VecBlaze  # noqa: E402
from ppo_chain_cu import (  # noqa: E402
    BLAZE_SNAPSHOT_VERSION,
    CAM_H,
    CAM_W,
    FRONTIER_BUNDLE_VERSION,
    IX_CONTAINER,
    IX_INGOT,
    IX_IRONORE,
    MILE_NAMES,
    NCH,
    NPLANES,
    PublicStaircaseMemory,
    PublicWorkstationMemory,
    diamond_advance_curriculum_stage_numpy,
    file_sha256,
    persist_public_observation_stack,
    sampled_action_row_sha256,
    snapshot_furnace_continuation_metadata,
    write_action_trace_atomic,
    write_json_atomic,
)
from reward_diamond import (  # noqa: E402
    curriculum_stage_at_observation_numpy,
    diamond_units_numpy,
)


HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_T0_ROOT = os.path.join(os.path.dirname(HERE), "out", "snaps")


def _rows_sha256(rows):
    return hashlib.sha256(np.ascontiguousarray(rows).tobytes()).hexdigest()


def _load_complete_trace(meta, meta_path):
    """Fail closed unless every declared authoritative t0 row is present."""
    name = meta.get("full_cold_action_trace")
    if not isinstance(name, str) or os.path.basename(name) != name:
        raise RuntimeError("ore1 trace must be a local basename")
    path = os.path.join(os.path.dirname(os.path.abspath(meta_path)), name)
    if not os.path.exists(path):
        raise RuntimeError(f"missing authoritative ore1 trace: {path}")
    rows = np.load(path, allow_pickle=False)
    if (rows.dtype != np.dtype("<f8") or rows.ndim != 2
            or rows.shape[1] != 15 or not len(rows)
            or not np.isfinite(rows).all()):
        raise RuntimeError("ore1 trace is not finite little-endian ABI-15")
    if meta.get("full_cold_action_trace_starts_t0") is not True:
        raise RuntimeError("ore1 trace does not explicitly start at true t0")
    if int(meta.get("full_cold_action_trace_action_abi", -1)) != 15:
        raise RuntimeError("ore1 trace action ABI is not 15")
    if len(rows) != int(meta.get("full_cold_action_trace_rows", -1)):
        raise RuntimeError("ore1 trace has a missing or extra action row")
    if file_sha256(path) != meta.get("full_cold_action_trace_sha256"):
        raise RuntimeError("ore1 trace file hash mismatch")
    if _rows_sha256(rows) != meta.get("full_cold_action_rows_sha256"):
        raise RuntimeError("ore1 authoritative row-byte hash mismatch")
    declared_last = np.asarray(meta.get("sampled_action_row_15", []),
                               dtype="<f8")
    if declared_last.shape != (15,) or not np.array_equal(rows[-1],
                                                           declared_last):
        raise RuntimeError("ore1 trace does not end at its captured row")
    if int(meta.get("sampled_lineage_decision", -1)) != len(rows):
        raise RuntimeError("ore1 trace does not cover its complete lineage")
    return path, rows


def _frame(cam, depth, edge):
    out = np.empty((NPLANES, CAM_H, CAM_W), dtype=np.uint8)
    out[0] = cam == 17
    out[1] = cam == 18
    out[2] = cam == 16
    out[3] = (cam == 1) | (cam == 4)
    out[4] = (cam == 2) | (cam == 3)
    out[5] = cam == 58
    out[6] = cam != 0
    out[7] = depth
    out[8] = edge
    out[9] = cam == 15
    out[10] = cam == 56
    return out


def _host(env):
    source = env.host_outputs if env.backend == "metal" else {
        "cam": env.cam, "depth": env.depth, "edge": env.edge,
        "pose": env.pose, "status": env.status,
        "inventory": env.inventory, "done": env.done,
    }
    return {key: np.asarray(value).copy() for key, value in source.items()
            if key in ("cam", "depth", "edge", "pose", "status",
                       "inventory", "done")}


def _assert_meta_array(meta, key, actual, dtype=None):
    expected = np.asarray(meta.get(key, []), dtype=dtype)
    if not np.array_equal(expected, np.asarray(actual, dtype=dtype)):
        raise RuntimeError(f"replayed public history differs at {key}")


def _copy_atomic(source, destination):
    temporary = destination + f".tmp.{os.getpid()}"
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def replay_bundle(ore1_meta_path, output_dir, backend="cpu", t0_root=None):
    ore1_meta_path = os.path.abspath(ore1_meta_path)
    output_dir = os.path.abspath(output_dir)
    with open(ore1_meta_path) as stream:
        parent = json.load(stream)
    if (int(parent.get("stage", -1)) != 23
            or int(np.asarray(parent.get("status23", []),
                              dtype=np.int32)[IX_IRONORE]) != 1
            or parent.get("cold_spawn_lineage") is not True
            or parent.get("capture_only_no_updates") is not True
            or parent.get("sampled_action_authoritative") is not True
            or parent.get("source") != "sampled_policy_rollout"):
        raise RuntimeError("parent is not an admitted exact-ore1 cold bundle")
    trace_path, actions = _load_complete_trace(parent, ore1_meta_path)
    parent_dir = os.path.dirname(ore1_meta_path)
    parent_snapshot = os.path.join(parent_dir,
                                   os.path.basename(ore1_meta_path)[:-5]
                                   + ".bsnp")
    parent_stack = os.path.join(
        parent_dir, parent["public_observation_stack"])
    parent_policy = os.path.join(parent_dir,
                                 parent["sampling_policy_checkpoint"])
    for path in (parent_snapshot, parent_stack, parent_policy):
        if not os.path.exists(path):
            raise RuntimeError(f"incomplete parent ore1 bundle: {path}")
    if file_sha256(parent_snapshot) != parent.get("snapshot_sha256"):
        raise RuntimeError("parent ore1 snapshot hash mismatch")
    if file_sha256(parent_stack) != parent.get(
            "public_observation_stack_sha256"):
        raise RuntimeError("parent ore1 public-stack hash mismatch")
    if file_sha256(parent_policy) != parent.get("sampling_policy_sha256"):
        raise RuntimeError("parent ore1 policy hash mismatch")

    seed = int(parent["seed"])
    t0_root = os.path.abspath(t0_root or DEFAULT_T0_ROOT)
    t0_path = os.path.join(t0_root, f"s{seed}_t0.bsnp")
    if not os.path.exists(t0_path):
        raise RuntimeError(f"missing true-t0 snapshot: {t0_path}")

    parent_stack_value = np.load(parent_stack, allow_pickle=False)
    if parent_stack_value.dtype != np.uint8 \
            or parent_stack_value.shape != (NCH, CAM_H, CAM_W):
        raise RuntimeError("parent ore1 public stack has invalid ABI")

    parent_root = os.path.dirname(output_dir)
    os.makedirs(parent_root, exist_ok=True)
    if os.path.exists(output_dir) and os.listdir(output_dir):
        raise RuntimeError(f"refusing to overwrite replay bundle {output_dir}")
    os.makedirs(output_dir, exist_ok=True)

    boundary = None
    with tempfile.TemporaryDirectory(prefix=".stage22-replay-",
                                     dir=parent_root) as temporary:
        boundary_snapshot_tmp = os.path.join(temporary, "stage22.bsnp")
        final_snapshot_tmp = os.path.join(temporary, "ore1-final.bsnp")
        env = VecBlaze(1, backend=backend, output_device="host")
        try:
            env.set_success_item(0)
            env.load_snapshots([t0_path])
            env.assign([0]); env.reset(); env.observe()
            current = _host(env)
            status = current["status"]
            best = status.copy()
            best_units = diamond_units_numpy(status)
            stage = curriculum_stage_at_observation_numpy(
                best, best_units, status)
            workstation = PublicWorkstationMemory(1)
            workstation.observe(status, current["pose"],
                                option_stage=stage)
            workstation_features = workstation.features(
                current["pose"], stage)
            staircase = PublicStaircaseMemory(1)
            staircase.reset(
                np.asarray([0]), np.asarray([0], dtype=np.uint8),
                status, current["cam"], current["depth"], current["pose"],
                stage, inventory=current["inventory"],
                workstation_features=workstation_features)
            initial_frame = _frame(current["cam"][0],
                                   current["depth"][0],
                                   current["edge"][0])
            stack = np.concatenate((initial_frame, initial_frame), axis=0)

            for decision, row in enumerate(actions, 1):
                prior_status = status.copy()
                prior_stage = stage.copy()
                authoritative = row.reshape(1, 15).copy()
                env.step(authoritative, repeat=4)
                if not np.array_equal(authoritative[0], row):
                    raise RuntimeError("VecBlaze mutated an authoritative row")
                current = _host(env)
                if bool(current["done"][0]):
                    raise RuntimeError(
                        f"replay terminated before ore1 at decision {decision}")
                status = current["status"]
                workstation.observe(status, current["pose"],
                                    option_stage=prior_stage)
                workstation_features = workstation.features(
                    current["pose"], prior_stage)
                staircase.observe(
                    status, current["cam"], current["depth"],
                    current["pose"], prior_stage,
                    inventory=current["inventory"],
                    workstation_features=workstation_features)
                next_frame = _frame(current["cam"][0],
                                    current["depth"][0],
                                    current["edge"][0])
                stack[:-NPLANES] = stack[NPLANES:]
                stack[-NPLANES:] = next_frame
                best = np.maximum(best, status)
                best_units = np.maximum(best_units,
                                        diamond_units_numpy(status))
                next_stage = diamond_advance_curriculum_stage_numpy(
                    stage, best, best_units, status, prior_status)

                adjacent_close = (
                    int(prior_status[0, IX_CONTAINER]) == 2
                    and int(status[0, IX_CONTAINER]) == 0
                    and int(prior_stage[0]) < 22
                    and int(next_stage[0]) == 22)
                if adjacent_close:
                    if boundary is not None:
                        raise RuntimeError(
                            "trace contains multiple stage22 adjacent closes")
                    env.capture(0, 1)
                    env.save_snapshot(1, boundary_snapshot_tmp)
                    furnace_state = env.snapshot_furnace_state(1)
                    homing = workstation.homing_state(
                        current["pose"], prior_stage)
                    boundary = {
                        "decision": decision,
                        "row": row.copy(),
                        "pre_status": prior_status[0].copy(),
                        "status": status[0].copy(),
                        "best": best[0].copy(),
                        "best_units": int(best_units[0]),
                        "inventory": current["inventory"][0].copy(),
                        "stack": stack.copy(),
                        "workstation": workstation.export([0])[0].copy(),
                        "workstation_features":
                            workstation_features[0].copy(),
                        "workstation_homing": homing[0].copy(),
                        "staircase_phase": int(staircase.export([0])[0]),
                        "staircase_yaw": float(
                            staircase.export_yaw_anchor([0])[0]),
                        "entry_direction": int(
                            staircase.export_entry_turn_direction([0])[0]),
                        "entry_turns": int(
                            staircase.export_entry_heading_turns([0])[0]),
                        "entry_ready": bool(
                            staircase.export_entry_heading_ready([0])[0]),
                        "furnace_state": furnace_state,
                    }
                stage = next_stage

            if boundary is None:
                raise RuntimeError(
                    "complete ore1 trace contains no adjacent furnace 2->0 "
                    "stage22 boundary")
            env.capture(0, 2)
            env.save_snapshot(2, final_snapshot_tmp)
        finally:
            env.close()

        replayed_final_hash = file_sha256(final_snapshot_tmp)
        if replayed_final_hash != parent["snapshot_sha256"]:
            raise RuntimeError(
                "complete replay final world differs from parent ore1: "
                f"{replayed_final_hash} != {parent['snapshot_sha256']}")
        if not np.array_equal(status[0], np.asarray(
                parent["status23"], dtype=np.int32)):
            raise RuntimeError("complete replay final status differs from ore1")
        if not np.array_equal(current["inventory"][0], np.asarray(
                parent["public_inventory_layout"], dtype=np.int32)):
            raise RuntimeError(
                "complete replay final inventory differs from ore1")
        if not np.array_equal(stack, parent_stack_value):
            raise RuntimeError(
                "complete replay final public frame stack differs from ore1")
        _assert_meta_array(parent, "public_workstation_memory",
                           workstation.export([0])[0], np.float32)
        _assert_meta_array(parent, "public_workstation_features",
                           workstation_features[0], np.float32)
        _assert_meta_array(parent, "public_workstation_homing",
                           workstation.homing_state(
                               current["pose"], stage)[0], np.float32)
        if int(parent["public_staircase_phase"]) != int(
                staircase.export([0])[0]):
            raise RuntimeError("replayed ore1 staircase phase mismatch")

        prefix = actions[:boundary["decision"]].copy()
        snapshot_name = f"seed{seed}_stage22.bsnp"
        meta_name = f"seed{seed}_stage22.json"
        stack_name = f"seed{seed}_stage22.public_stack.npy"
        trace_name = f"seed{seed}_stage22.actions.npy"
        policy_name = f"seed{seed}_stage22.policy.pt"
        snapshot_path = os.path.join(output_dir, snapshot_name)
        meta_path = os.path.join(output_dir, meta_name)
        stack_path = os.path.join(output_dir, stack_name)
        prefix_path = os.path.join(output_dir, trace_name)
        policy_path = os.path.join(output_dir, policy_name)

        os.replace(boundary_snapshot_tmp, snapshot_path)
        write_action_trace_atomic(prefix_path, prefix)
        _copy_atomic(parent_policy, policy_path)
        payload = {
            "bundle_version": FRONTIER_BUNDLE_VERSION,
            "snapshot_version": BLAZE_SNAPSHOT_VERSION,
            "ticks": int(boundary["decision"] * 4),
            "seed": seed,
            "stage": 22,
            "stage_name": MILE_NAMES[22],
            "slot": 0,
            "status_abi": 23,
            "action_abi": 15,
            "status23": boundary["status"].tolist(),
            "historical_best23": boundary["best"].tolist(),
            "diamond_units": boundary["best_units"],
            "public_history_stage": 22,
            "public_workstation_memory": boundary["workstation"].tolist(),
            "public_workstation_features":
                boundary["workstation_features"].tolist(),
            "public_workstation_homing":
                boundary["workstation_homing"].tolist(),
            "public_staircase_phase": boundary["staircase_phase"],
            "public_pillar_landed_support": False,
            "public_staircase_yaw_anchor": boundary["staircase_yaw"],
            "public_entry_turn_direction": boundary["entry_direction"],
            "public_entry_heading_turns": boundary["entry_turns"],
            "public_entry_heading_ready": boundary["entry_ready"],
            "source": "authoritative_sampled_action_replay",
            "sampled_action_authoritative": True,
            "sampled_action_row_15": boundary["row"].tolist(),
            "sampled_action_row_sha256":
                sampled_action_row_sha256(boundary["row"]),
            "sampled_lineage_id": parent["sampled_lineage_id"],
            "sampled_lineage_generation":
                int(parent.get("sampled_lineage_generation", 0)),
            "sampled_lineage_decision": boundary["decision"],
            "cold_spawn_lineage": True,
            "pre_status23": boundary["pre_status"].tolist(),
            "pre_container": 2,
            "post_container": 0,
            "public_inventory_layout": boundary["inventory"].tolist(),
            "serialized_furnace_state": boundary["furnace_state"],
            "sampling_policy_checkpoint": policy_name,
            "sampling_policy_sha256": file_sha256(policy_path),
            "policy_parameter_sha256": parent["policy_parameter_sha256"],
            "loaded_policy_parameter_sha256":
                parent["loaded_policy_parameter_sha256"],
            "reward_spec_sha256": parent.get("reward_spec_sha256"),
            "capture_only_no_updates": True,
            "full_cold_action_trace": trace_name,
            "full_cold_action_trace_rows": len(prefix),
            "full_cold_action_trace_sha256": file_sha256(prefix_path),
            "full_cold_action_rows_sha256": _rows_sha256(prefix),
            "full_cold_action_trace_starts_t0": True,
            "full_cold_action_trace_action_abi": 15,
            "snapshot_sha256": file_sha256(snapshot_path),
            "world_snapshot_sha256": file_sha256(snapshot_path),
            "replay_derived_from_authoritative_t0_trace": True,
            "replay_counts_as_independent_lineage": False,
            "replay_parent_ore1_lineage_id":
                parent["sampled_lineage_id"],
            "replay_parent_ore1_snapshot_sha256":
                parent["snapshot_sha256"],
            "replay_parent_ore1_action_trace_sha256":
                parent["full_cold_action_trace_sha256"],
            "replay_boundary_action_prefix_sha256":
                file_sha256(prefix_path),
            "replay_final_ore1_snapshot_sha256": replayed_final_hash,
            "replay_final_matches_parent_ore1": True,
            "replay_action_rows_invented": 0,
            "replay_action_rows_overwritten": 0,
            "replay_parent_action_trace": os.path.basename(trace_path),
        }
        payload.update(snapshot_furnace_continuation_metadata(
            boundary["furnace_state"], boundary["inventory"],
            boundary["status"][IX_INGOT]))
        persist_public_observation_stack(
            snapshot_path, payload, boundary["stack"])
        if payload["public_observation_stack"] != stack_name:
            raise RuntimeError("unexpected public-stack output name")
        write_json_atomic(meta_path, payload)

    report = {
        "output": output_dir,
        "boundary_decision": boundary["decision"],
        "boundary_snapshot_sha256": payload["snapshot_sha256"],
        "boundary_trace_sha256": payload["full_cold_action_trace_sha256"],
        "parent_ore1_snapshot_sha256": parent["snapshot_sha256"],
        "parent_ore1_trace_rows": len(actions),
        "parent_ore1_trace_sha256": parent["full_cold_action_trace_sha256"],
        "final_world_exact": True,
        "final_inventory_exact": True,
        "final_public_stack_exact": True,
        "actions_invented": 0,
        "actions_overwritten": 0,
        "backend": backend,
    }
    print(json.dumps(report, sort_keys=True))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ore1-meta", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--backend", choices=("cpu", "metal"),
                        default="cpu")
    parser.add_argument("--t0-root", default=DEFAULT_T0_ROOT)
    args = parser.parse_args()
    replay_bundle(args.ore1_meta, args.output_dir, args.backend,
                  args.t0_root)


if __name__ == "__main__":
    main()
