#!/usr/bin/env python3
"""Focused exact round-trip gate for policy-generated frontier snapshots."""
import argparse
import hashlib
import json
import os
import tempfile

import numpy as np

from blaze import VecBlaze
from metal_test_utils import (RlSnapHead, write_furnace_v3_snapshot,
                              write_legacy_furnace_snapshot,
                              write_overflow_snapshot)

os.environ.setdefault("DIAMOND_CHAIN", "1")
from ppo_chain_cu import (                            # noqa: E402
    FURNACE_CLOSE_CONTINUITY_STAGE,
    FURNACE_CLOSE_FRONTIER_DEC,
    curriculum_truncation_mask,
    route_training_same_option_restarts)

HERE = os.path.dirname(os.path.abspath(__file__))
SNAP = os.path.join(os.path.dirname(HERE), "out", "snaps", "s3_t0.bsnp")


def observed(env):
    env.observe()
    host = env.host_outputs if env.backend == "metal" else {
        "cam": env.cam, "depth": env.depth, "edge": env.edge,
        "scal": env.scal, "rew": env.rew, "done": env.done,
        "pose": env.pose, "status": env.status, "inventory": env.inventory,
    }
    return {key: np.asarray(value).copy() for key, value in host.items()}


def gate(backend):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "captured.bsnp")
        source = VecBlaze(2, backend=backend, output_device="host")
        try:
            source.load_snapshots([SNAP])
            source.assign([0, 0])
            source.reset()
            # Advance only lane zero, then capture its genuine live state.
            actions = np.zeros((2, 15), dtype=np.float64)
            actions[:, 9:11] = -1
            actions[:, 13:15] = -1
            actions[0, 0] = 1
            actions[0, 2] = 15
            source.step(actions, repeat=4)
            source.capture(0, 1)
            source.save_snapshot(1, path)
            source.assign([1, 1])
            source.reset()
            expected = observed(source)
        finally:
            source.close()

        restored = VecBlaze(2, backend=backend, output_device="host")
        try:
            restored.load_snapshots([path])
            restored.assign([0, 0])
            restored.reset()
            actual = observed(restored)
        finally:
            restored.close()
        for key in expected:
            assert np.array_equal(expected[key], actual[key]), key
        print(f"PASS {backend}: captured .bsnp exact no-tick round trip")


def overflow_gate(backend):
    """A persisted capture must retain 48 active plus queued FIFO items."""
    with tempfile.TemporaryDirectory() as tmp:
        initial = write_overflow_snapshot(os.path.join(tmp, "full.bsnp"))
        path = os.path.join(tmp, "captured-overflow.bsnp")
        action = np.zeros((1, 15), dtype=np.float64)
        action[:, 9:11] = -1
        action[:, 13:15] = -1
        action[:, 0] = 1
        action[:, 7] = 1

        source = VecBlaze(1, backend=backend, output_device="host")
        try:
            source.load_snapshots([initial])
            source.assign([0]); source.reset()
            for _ in range(15):
                source.step(action, repeat=1)
            source.capture(0, 1)
            source.save_snapshot(1, path)
            with open(path, "rb") as f:
                head = RlSnapHead.from_buffer_copy(
                    f.read(__import__("ctypes").sizeof(RlSnapHead)))
            total = int(head.n_items & 0xffff)
            active = int(head.n_items >> 16)
            assert head.version == 3, head.version
            assert active == 48 and total > active, (active, total)
            source.assign([1]); source.reset()
            for _ in range(30):
                source.step(action, repeat=1)
            expected = observed(source)
        finally:
            source.close()

        restored = VecBlaze(1, backend=backend, output_device="host")
        try:
            restored.load_snapshots([path])
            restored.assign([0]); restored.reset()
            for _ in range(30):
                restored.step(action, repeat=1)
            actual = observed(restored)
        finally:
            restored.close()
        for key in expected:
            assert np.array_equal(expected[key], actual[key]), key
        assert int(actual["status"][0, 7]) == 1
        print(f"PASS {backend}: v3 48+FIFO persistent exact round trip")


def furnace_gate(producer_backend):
    """Same sampled open+smelt row must survive capture, disk, and restore."""
    with tempfile.TemporaryDirectory() as tmp:
        initial = write_furnace_v3_snapshot(
            os.path.join(tmp, "furnace-empty-v3.bsnp"))
        captured = os.path.join(tmp, f"furnace-{producer_backend}.bsnp")
        action = np.zeros((1, 15), dtype=np.float64)
        action[:, 9:11] = -1
        action[:, 13:15] = -1
        action[:, 11] = 1  # sampled interact opens the placed furnace
        action[:, 12] = 1  # same sampled row moves ore+coal into live slots

        producer = VecBlaze(
            1, backend=producer_backend, output_device="host")
        try:
            producer.load_snapshots([initial])
            producer.assign([0]); producer.reset()
            sampled_before = action.copy()
            producer.step(action, repeat=1)
            assert np.array_equal(action, sampled_before)
            post_transition = observed(producer)
            assert int(post_transition["status"][0, 11]) == 2
            assert int(post_transition["status"][0, 7]) == 0
            assert int(post_transition["status"][0, 14]) == 0
            producer.capture(0, 1)
            exact_furnace = producer.snapshot_furnace_state(1)
            active = [value for value in exact_furnace["furnaces"]
                      if value["active"]]
            assert len(active) == 1
            assert active[0]["input"] == {"item": 15, "count": 1,
                                           "meta": 0}
            assert active[0]["fuel"] == {"item": 0, "count": 0,
                                          "meta": 0}
            assert active[0]["output"] == {"item": 0, "count": 0,
                                            "meta": 0}
            assert active[0]["burn_time"] == 1600
            assert active[0]["current_burn_time"] == 1600
            assert active[0]["cook_time"] == 1
            assert active[0]["total_cook"] == 200
            producer.save_snapshot(1, captured)
            producer.assign([1]); producer.reset()
            live = observed(producer)
        finally:
            producer.close()

        with open(captured, "rb") as f:
            head = RlSnapHead.from_buffer_copy(
                f.read(__import__("ctypes").sizeof(RlSnapHead)))
        assert int(head.version) == 3

        cpu = VecBlaze(1, backend="cpu", output_device="host")
        metal = VecBlaze(1, backend="metal", output_device="host")
        try:
            for env in (cpu, metal):
                env.load_snapshots([captured])
                env.assign([0]); env.reset()
            cpu_initial = observed(cpu)
            metal_initial = observed(metal)
            for key in cpu_initial:
                assert np.array_equal(cpu_initial[key], metal_initial[key]), key
                assert np.array_equal(cpu_initial[key], live[key]), key

            idle = np.zeros((1, 15), dtype=np.float64)
            idle[:, 9:11] = -1
            idle[:, 13:15] = -1
            cpu.step(idle, repeat=205)
            metal.step(idle, repeat=205)
            extract = idle.copy()
            extract[:, 12] = 1
            cpu.step(extract, repeat=1)
            metal.step(extract, repeat=1)
            for key in ("cam", "depth", "edge", "scal", "rew", "done",
                        "pose", "status", "inventory"):
                assert np.array_equal(
                    np.asarray(getattr(cpu, key)),
                    np.asarray(getattr(metal, key))), key
            assert int(np.asarray(cpu.status)[0, 15]) == 1
        finally:
            cpu.close(); metal.close()
        print(f"PASS {producer_backend}: sampled open+coal-consume v3 "
              "CPU/Metal serialize-reset-reobserve continuation exact")


def stage21_trainer_reset_gate(backend):
    """Exercise the trainer's real stage-21 cutoff route and masked reset."""
    with tempfile.TemporaryDirectory() as tmp:
        initial = write_furnace_v3_snapshot(
            os.path.join(tmp, "furnace-empty-v3.bsnp"))
        captured = os.path.join(tmp, "verified-stage21-v3.bsnp")
        sampled = np.zeros((1, 15), dtype=np.float64)
        sampled[:, 9:11] = -1
        sampled[:, 13:15] = -1
        sampled[:, 11] = 1
        sampled[:, 12] = 1
        sampled_before = sampled.copy()

        producer = VecBlaze(1, backend=backend, output_device="host")
        try:
            producer.load_snapshots([initial])
            producer.assign([0]); producer.reset()
            producer.step(sampled, repeat=1)
            assert np.array_equal(sampled, sampled_before)
            producer.capture(0, 1)
            expected_furnace = producer.snapshot_furnace_state(1)
            producer.save_snapshot(1, captured)
        finally:
            producer.close()
        lineage_hash = hashlib.sha256(open(captured, "rb").read()).hexdigest()

        env = VecBlaze(3, backend=backend, output_device="host")
        try:
            env.load_snapshots([initial, captured])
            env.assign([1, 0, 0]); env.reset()
            before = observed(env)
            assert int(before["status"][0, 11]) == 2

            # This is the same fixed public-age predicate and destination
            # helper used by the trainer's live reset block. Lane 0 is the
            # verified stage-21 start; lanes 1/2 are cold and another option.
            ep = np.asarray([128, 128, 128], dtype=np.int32)
            age = np.asarray([
                FURNACE_CLOSE_FRONTIER_DEC, 0, 0], dtype=np.int32)
            starts = np.asarray([21, 0, 20], dtype=np.int32)
            public = np.asarray([21, 0, 20], dtype=np.int32)
            terminated = np.zeros(3, dtype=bool)
            trunc = curriculum_truncation_mask(
                ep, age, starts, public, terminated)
            assert trunc.tolist() == [True, False, False]
            furnace_restart = (trunc & (starts == 21)
                               & (public ==
                                  FURNACE_CLOSE_CONTINUITY_STAGE))
            sampled_seeds = np.asarray([0], dtype=np.int64)
            sampled_stages = np.asarray([7], dtype=np.int64)
            routed_seeds, routed_stages = \
                route_training_same_option_restarts(
                    sampled_seeds, sampled_stages, np.asarray([0]),
                    np.asarray([0]), furnace_restart,
                    np.zeros(3, dtype=bool))
            assert routed_seeds.tolist() == [0]
            assert routed_stages.tolist() == [21]

            # The production slot formula maps seed 0, stage 21 to its same
            # verified bundle. This miniature has only t0 + that one bundle,
            # so local slot 1 represents the identical production slot.
            production_slot = 1 + 0 * (42 - 1) + (21 - 1)
            assert production_slot == 21
            assignments = np.asarray([1, 0, 0], dtype=np.int32)
            env.assign(assignments.tolist())
            mask = np.asarray([1, 0, 0], dtype=np.uint8)
            env.reset(mask)
            after = observed(env)
            assert int(after["status"][0, 11]) == 2
            for key in before:
                assert np.array_equal(before[key][1:], after[key][1:]), key

            # Recapture the restored live lane and compare all 16 furnace
            # records/counters. The bundle hash is the immutable world/action
            # lineage identity; a reset may not rewrite or relabel it.
            env.capture(0, 1)
            actual_furnace = env.snapshot_furnace_state(1)
            assert actual_furnace == expected_furnace
            assert hashlib.sha256(open(captured, "rb").read()).hexdigest() \
                == lineage_hash
            assert np.array_equal(sampled, sampled_before)
        finally:
            env.close()
        print(f"PASS {backend}: actual stage21 cutoff routes to verified "
              "open-furnace v3 bundle; controls and lineage exact")


def legacy_furnace_fail_closed_gate(backend):
    with tempfile.TemporaryDirectory() as tmp:
        legacy = write_legacy_furnace_snapshot(
            os.path.join(tmp, "legacy-furnace.bsnp"))
        truncated = write_furnace_v3_snapshot(
            os.path.join(tmp, "truncated-v3.bsnp"))
        with open(truncated, "rb") as f:
            raw = f.read()
        with open(truncated, "wb") as f:
            f.write(raw[:-1])
        for path, message in ((legacy, "legacy snapshot has furnace"),
                              (truncated, "missing/invalid v3 furnace")):
            env = VecBlaze(1, backend=backend, output_device="host")
            try:
                try:
                    env.load_snapshots([path])
                except RuntimeError as exc:
                    assert message in str(exc), str(exc)
                else:
                    raise AssertionError(f"accepted unsafe snapshot {path}")
            finally:
                env.close()
        print(f"PASS {backend}: old/truncated furnace snapshots fail closed")


def stage35_frontier_gate(backend, snapshot_path, metadata_path):
    """A stage-35 world must restore its exact public material/tool payload."""
    with open(metadata_path) as f:
        metadata = json.load(f)
    with tempfile.TemporaryDirectory() as tmp:
        roundtrip_path = os.path.join(tmp, "stage35-roundtrip.bsnp")
        source = VecBlaze(1, backend=backend, output_device="host")
        try:
            source.load_snapshots([snapshot_path])
            source.assign([0]); source.reset()
            expected = observed(source)
            status = expected["status"][0]
            inventory = expected["inventory"][0]
            units = int(status[17] + 3 * status[18:23].sum())
            assert np.array_equal(
                status, np.asarray(metadata["status23"], dtype=np.int32))
            expected_units = int(metadata.get(
                "diamond_material_count", metadata.get(
                    "current_diamond_units", metadata["diamond_units"])))
            assert int(status[10]) == 278
            assert int(status[11]) == int(metadata["status23"][11])
            assert units == expected_units
            pick = inventory[
                (inventory[:, 0] == 278) & (inventory[:, 1] > 0)]
            diamond = inventory[
                (inventory[:, 0] == 264) & (inventory[:, 1] > 0)]
            assert pick.shape == (1, 3)
            if int(status[17]):
                assert int(diamond[:, 1].sum()) == int(status[17])
            source.capture(0, 1)
            source.save_snapshot(1, roundtrip_path)
        finally:
            source.close()

        restored = VecBlaze(1, backend=backend, output_device="host")
        try:
            restored.load_snapshots([roundtrip_path])
            restored.assign([0]); restored.reset()
            actual = observed(restored)
        finally:
            restored.close()
        for key in expected:
            assert np.array_equal(expected[key], actual[key]), key
        if "public_inventory_layout" in metadata:
            assert np.array_equal(
                inventory,
                np.asarray(metadata["public_inventory_layout"],
                           dtype=np.int32))
            assert int(metadata["held_tool_damage"]) == int(pick[0, 2])
        print(f"PASS {backend}: stage35 held diamond pick + {units} "
              "represented units exact no-tick round trip")


def external_snapshot_cpu_metal_parity_gate(snapshot_path, metadata_path,
                                             certify=False):
    """Reset/reobserve one durable v3 bundle on CPU and Metal, without tick."""
    with open(metadata_path) as stream:
        metadata = json.load(stream)
    snapshot_sha256 = hashlib.sha256(
        open(snapshot_path, "rb").read()).hexdigest()
    assert metadata["snapshot_sha256"] == snapshot_sha256
    outputs = {}
    furnaces = {}
    for backend in ("cpu", "metal"):
        env = VecBlaze(1, backend=backend, output_device="host")
        try:
            env.load_snapshots([snapshot_path])
            env.assign([0]); env.reset()
            outputs[backend] = observed(env)
            furnaces[backend] = env.snapshot_furnace_state(0)
        finally:
            env.close()
    for key in outputs["cpu"]:
        assert np.array_equal(outputs["cpu"][key], outputs["metal"][key]), key
    assert furnaces["cpu"] == furnaces["metal"]
    assert furnaces["cpu"] == metadata["serialized_furnace_state"]
    assert np.array_equal(
        outputs["cpu"]["status"][0],
        np.asarray(metadata["status23"], dtype=np.int32))
    assert np.array_equal(
        outputs["cpu"]["inventory"][0],
        np.asarray(metadata["public_inventory_layout"], dtype=np.int32))
    digest = hashlib.sha256()
    for key in sorted(outputs["cpu"]):
        value = np.ascontiguousarray(outputs["cpu"][key])
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(value.tobytes())
    certificate = {
        "cpu_metal_reset_parity": True,
        "cpu_metal_reset_parity_snapshot_sha256": snapshot_sha256,
        "cpu_metal_reset_observation_sha256": digest.hexdigest(),
        "cpu_metal_reset_furnace_sha256": hashlib.sha256(json.dumps(
            furnaces["cpu"], sort_keys=True,
            separators=(",", ":")).encode()).hexdigest(),
        "cpu_metal_reset_without_tick": True,
    }
    if certify:
        metadata.update(certificate)
        directory = os.path.dirname(os.path.abspath(metadata_path))
        with tempfile.NamedTemporaryFile(
                "w", dir=directory, delete=False,
                prefix=".parity-", suffix=".json") as stream:
            json.dump(metadata, stream, indent=2, sort_keys=True)
            stream.write("\n")
            temporary = stream.name
        os.replace(temporary, metadata_path)
    print("PASS CPU/Metal external v3 reset-reobserve parity "
          f"snapshot={snapshot_sha256} obs="
          f"{certificate['cpu_metal_reset_observation_sha256']}")
    return certificate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("cpu", "metal"), default="cpu")
    parser.add_argument("--stage35-snapshot")
    parser.add_argument("--stage35-meta")
    parser.add_argument("--external-snapshot")
    parser.add_argument("--external-meta")
    parser.add_argument("--certify-external", action="store_true")
    args = parser.parse_args()
    if bool(args.external_snapshot) != bool(args.external_meta):
        parser.error("--external-snapshot and --external-meta must be paired")
    if args.external_snapshot:
        external_snapshot_cpu_metal_parity_gate(
            args.external_snapshot, args.external_meta,
            certify=args.certify_external)
        return
    gate(args.backend)
    overflow_gate(args.backend)
    legacy_furnace_fail_closed_gate(args.backend)
    furnace_gate(args.backend)
    stage21_trainer_reset_gate(args.backend)
    if bool(args.stage35_snapshot) != bool(args.stage35_meta):
        parser.error("--stage35-snapshot and --stage35-meta must be paired")
    if args.stage35_snapshot:
        stage35_frontier_gate(
            args.backend, args.stage35_snapshot, args.stage35_meta)


if __name__ == "__main__":
    main()
