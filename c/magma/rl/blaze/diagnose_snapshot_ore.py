#!/usr/bin/env python3
"""Offline-only native snapshot ore validation.

This tool is deliberately not imported by the trainer, reward, curriculum,
evaluator, replay, or video paths. It distinguishes an exploration failure
from a malformed/generated-region failure by reading an exact .bsnp after a
run has stopped. Reachability means a six-neighbor mining path inside the
captured region that does not cross bedrock or liquid; every other block is
mineable by the held iron pick. Nothing from this scan is serialized into a
frontier or checkpoint.
"""
import argparse
import ctypes
import json
import math
from collections import deque

import numpy as np


class RlSnapHead(ctypes.LittleEndianStructure):
    _pack_ = 1
    _fields_ = [
        ("magic", ctypes.c_char * 4), ("version", ctypes.c_uint),
        ("seed", ctypes.c_longlong), ("tick", ctypes.c_longlong),
        ("ox", ctypes.c_int), ("oz", ctypes.c_int),
        ("px", ctypes.c_double), ("py", ctypes.c_double),
        ("pz", ctypes.c_double), ("box", ctypes.c_double * 6),
        ("yaw", ctypes.c_float), ("pitch", ctypes.c_float),
        ("mx", ctypes.c_double), ("my", ctypes.c_double),
        ("mz", ctypes.c_double), ("on_ground", ctypes.c_int),
        ("collided_h", ctypes.c_int), ("collided_v", ctypes.c_int),
        ("is_collided", ctypes.c_int), ("fall_distance", ctypes.c_float),
        ("sprinting", ctypes.c_int),
        ("sprint_toggle_timer", ctypes.c_int),
        ("jump_factor_sprint", ctypes.c_int), ("jump_ticks", ctypes.c_int),
        ("prev_move_forward", ctypes.c_float), ("prev_sneak", ctypes.c_int),
        ("health", ctypes.c_float), ("food", ctypes.c_int),
        ("saturation", ctypes.c_float), ("exhaustion", ctypes.c_float),
        ("food_timer", ctypes.c_int), ("dig_progress", ctypes.c_float),
        ("dig_hx", ctypes.c_int), ("dig_hy", ctypes.c_int),
        ("dig_hz", ctypes.c_int), ("dig_hitting", ctypes.c_int),
        ("dig_delay", ctypes.c_int), ("atk_prev", ctypes.c_int),
        ("rc_delay", ctypes.c_int), ("use_prev", ctypes.c_int),
        ("hurt_vel_reset", ctypes.c_int),
        ("server_motion_x", ctypes.c_double),
        ("server_motion_z", ctypes.c_double),
        ("container", ctypes.c_int), ("container_wx", ctypes.c_int),
        ("container_wy", ctypes.c_int), ("container_wz", ctypes.c_int),
        ("world_dirty", ctypes.c_int), ("hotbar_sel", ctypes.c_int),
        ("inv", (ctypes.c_int * 3) * 37), ("n_items", ctypes.c_uint),
        ("rx0", ctypes.c_int), ("ry0", ctypes.c_int),
        ("rz0", ctypes.c_int), ("rnx", ctypes.c_int),
        ("rny", ctypes.c_int), ("rnz", ctypes.c_int),
    ]


HEAD_SIZE = 752
ITEM_SIZE = 76
DIAMOND_ORE = 56
BEDROCK = 7
LIQUIDS = (8, 9, 10, 11)
assert ctypes.sizeof(RlSnapHead) == HEAD_SIZE


def scan(path):
    data = open(path, "rb").read()
    head = RlSnapHead.from_buffer_copy(data[:HEAD_SIZE])
    if bytes(head.magic) != b"BSNP" or head.version not in (1, 2, 3):
        raise ValueError(f"invalid native snapshot header: {path}")
    if head.version >= 2:
        active_items = int(head.n_items >> 16)
        total_items = int(head.n_items & 0xffff)
    else:
        active_items = total_items = int(head.n_items)
    if (active_items > 48 or total_items > 80
            or active_items > total_items
            or total_items - active_items > 32):
        raise ValueError(
            f"invalid native snapshot item counts: active={active_items} "
            f"total={total_items}")
    shape = (head.rnx, head.rny, head.rnz)
    volume = math.prod(shape)
    offset = HEAD_SIZE + total_items * ITEM_SIZE
    packed = np.frombuffer(data, "<u2", volume, offset)
    ids = (packed >> 4).reshape(shape)
    diamonds = np.argwhere(ids == DIAMOND_ORE)
    world_player = np.array(
        [head.px + head.ox, head.py, head.pz + head.oz], dtype=np.float64)
    origin = np.array([head.rx0, head.ry0, head.rz0], dtype=np.int64)
    start = np.floor(world_player).astype(np.int64) - origin
    if np.any(start < 0) or np.any(start >= np.asarray(shape)):
        raise ValueError(f"player outside captured region: {start}, {shape}")

    # Bedrock is the only genuinely impassable/mining-proof cell here.
    # Liquids remain traversable in the real magma environment (and the
    # seed-2 preserved pose is itself in water), so treating them as walls
    # would manufacture a false unreachable result.
    blocked = (ids == BEDROCK)
    if blocked[tuple(start)]:
        raise ValueError(f"player start cell is blocked: {start.tolist()}")

    distance = np.full(shape, -1, dtype=np.int32)
    distance[tuple(start)] = 0
    queue = deque([tuple(int(v) for v in start)])
    while queue:
        x, y, z = queue.popleft()
        next_distance = int(distance[x, y, z]) + 1
        for nx, ny, nz in ((x - 1, y, z), (x + 1, y, z),
                           (x, y - 1, z), (x, y + 1, z),
                           (x, y, z - 1), (x, y, z + 1)):
            if (0 <= nx < shape[0] and 0 <= ny < shape[1]
                    and 0 <= nz < shape[2]
                    and distance[nx, ny, nz] < 0
                    and not blocked[nx, ny, nz]):
                distance[nx, ny, nz] = next_distance
                queue.append((nx, ny, nz))

    world_centers = diamonds.astype(np.float64) + origin + 0.5
    delta = world_centers - world_player if len(diamonds) else \
        np.empty((0, 3), dtype=np.float64)
    euclidean = np.linalg.norm(delta, axis=1) if len(delta) else \
        np.empty(0, dtype=np.float64)
    reachable_mask = np.array(
        [distance[tuple(cell)] >= 0 for cell in diamonds], dtype=bool)

    # Diagnostic-only occupancy along the snapshot's public facing direction.
    # This explains staircase failures without exposing a block query to any
    # learned-policy consumer. Minecraft forward is (-sin(yaw), 0, cos(yaw));
    # round to the dominant cardinal axis so each sample names an exact column.
    yaw_radians = math.radians(float(head.yaw))
    forward = np.asarray([-math.sin(yaw_radians), 0.0,
                          math.cos(yaw_radians)])
    if abs(forward[0]) >= abs(forward[2]):
        step = np.asarray([1 if forward[0] >= 0 else -1, 0, 0])
    else:
        step = np.asarray([0, 0, 1 if forward[2] >= 0 else -1])
    player_block = np.floor(world_player).astype(np.int64)
    forward_columns = []
    for amount in range(0, 13):
        column_world = player_block + amount * step
        cells = []
        for dy in range(-1, 4):
            cell = column_world + np.asarray([0, dy, 0]) - origin
            block_id = (int(ids[tuple(cell)])
                        if np.all(cell >= 0)
                        and np.all(cell < np.asarray(shape)) else -1)
            cells.append(block_id)
        forward_columns.append({
            "distance": amount,
            "world_xz": [int(column_world[0]), int(column_world[2])],
            "block_ids_y_minus1_to_plus3": cells,
        })

    def nearest(mask, by_path=False):
        candidates = np.flatnonzero(mask)
        if not len(candidates):
            return None
        if by_path:
            path_lengths = np.asarray(
                [distance[tuple(diamonds[index])] for index in candidates])
            index = int(candidates[np.argmin(path_lengths)])
        else:
            index = int(candidates[np.argmin(euclidean[candidates])])
        return {
            "block": (diamonds[index] + origin).astype(int).tolist(),
            "center": world_centers[index].tolist(),
            "distance_3d": float(euclidean[index]),
            "distance_horizontal": float(np.hypot(delta[index, 0],
                                                   delta[index, 2])),
            "distance_vertical": float(abs(delta[index, 1])),
            "mining_path_steps": int(distance[tuple(diamonds[index])]),
        }

    return {
        "diagnostic_only": True,
        "policy_reward_curriculum_eval_replay_consumers": 0,
        "path": path,
        "seed": int(head.seed),
        "tick": int(head.tick),
        "snapshot_version": int(head.version),
        "active_items": active_items,
        "total_items": total_items,
        "player_pose_world": [*world_player.tolist(),
                              float(head.yaw), float(head.pitch)],
        "region": {"origin": origin.tolist(), "shape": list(shape)},
        "diamond_blocks": int(len(diamonds)),
        "player_start_block_id": int(ids[tuple(start)]),
        "liquid_blocks": int(sum(np.count_nonzero(ids == liquid)
                                 for liquid in LIQUIDS)),
        "reachable_diamond_blocks": int(reachable_mask.sum()),
        "nearest_diamond": nearest(np.ones(len(diamonds), dtype=bool)),
        "nearest_reachable_diamond": nearest(reachable_mask),
        # Same-band alternatives are diagnostic-only. They answer whether a
        # bounded horizontal search has a physically closer target than the
        # observed ascent attempt; neither coordinates nor distances leave
        # this report or enter any learned-policy consumer.
        "nearest_reachable_diamond_dy_le_1": nearest(
            reachable_mask & (np.abs(delta[:, 1]) <= 1.0)),
        "nearest_reachable_diamond_dy_le_2": nearest(
            reachable_mask & (np.abs(delta[:, 1]) <= 2.0)),
        "shortest_path_reachable_diamond_dy_le_1": nearest(
            reachable_mask & (np.abs(delta[:, 1]) <= 1.0), by_path=True),
        "shortest_path_reachable_diamond_dy_le_2": nearest(
            reachable_mask & (np.abs(delta[:, 1]) <= 2.0), by_path=True),
        "diagnostic_forward_step": step.tolist(),
        "diagnostic_forward_columns": forward_columns,
        "reachability_contract":
            "6-neighbor in-region real-magma path excluding bedrock only; "
            "liquid is traversable",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshots", nargs="+")
    args = parser.parse_args()
    print(json.dumps([scan(path) for path in args.snapshots], indent=2,
                     sort_keys=True))


if __name__ == "__main__":
    main()
