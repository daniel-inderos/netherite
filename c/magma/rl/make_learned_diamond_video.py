#!/usr/bin/env python3
"""Create an annotated MP4 from a learned-policy real-magma replay."""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "blaze"))

from make_diamond_video import (CAM_H, CAM_W, GAME_H, GAME_W, PANEL_SCALE,
                                fonts, inventory_lines, panel_img)  # noqa: E402
from make_videos import MAGMA, OUT, encode                         # noqa: E402
from reward_diamond import (CURRICULUM_NAMES,                     # noqa: E402
                            advance_curriculum_stage_numpy,
                            diamond_units_numpy)

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else int(
    os.environ.get("DIAMOND_SEED", "2"))
FRAME_EVERY = int(os.environ.get("DIAMOND_VIDEO_EVERY", "20"))
FPS = int(os.environ.get("DIAMOND_VIDEO_FPS", "20"))


def status23(obs):
    status = np.zeros(23, dtype=np.int32)
    status[:9] = np.asarray(obs["inv_counts"], dtype=np.int32)
    selected = int(obs["hotbar_sel"])
    status[9] = selected
    status[10] = (int(obs["hotbar_ids"][selected])
                  if int(obs["hotbar_counts"][selected]) > 0 else 0)
    status[11] = int(obs["container"])
    status[13:17] = np.asarray(obs["inv_iron"], dtype=np.int32)
    status[17:23] = np.asarray(obs["inv_diamond"], dtype=np.int32)
    return status


def main():
    stem_name = os.environ.get(
        "ACTION_STEM", f"diamond_learned_actions_s{SEED}")
    stem = os.path.join(OUT, stem_name)
    with open(stem + ".json") as f:
        actions = json.load(f)
    with open(stem + ".meta.json") as f:
        meta = json.load(f)
    if int(meta["seed"]) != SEED:
        raise AssertionError(f"metadata seed {meta['seed']} != {SEED}")

    final_capture = ((len(actions) + FRAME_EVERY - 1) // FRAME_EVERY) \
        * FRAME_EVERY
    replay_actions = actions + [{} for _ in
                                range(final_capture - len(actions) + 1)]
    fdir = os.path.join(OUT, f"{stem_name}_frames")
    cdir = os.path.join(OUT, f"{stem_name}_composite")
    for path in (fdir, cdir):
        shutil.rmtree(path, ignore_errors=True)
        os.makedirs(path)

    proc = subprocess.Popen(
        [os.path.join(MAGMA, "magma_game"), "--rl", "--render", "off",
         "--pace", "unlimited", "--seed", str(SEED), "--mobs", "off",
         "--width", str(GAME_W), "--height", str(GAME_H),
         "--frames-out", fdir, "--frame-offset", "0",
         "--frame-every", str(FRAME_EVERY)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, bufsize=1)

    def read_obs():
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"learned replay died: {proc.stderr.read()}")
            if line.startswith("{"):
                return json.loads(line)

    sampled = {}
    best = np.zeros((1, 23), dtype=np.int32)
    best_units = np.zeros(1, dtype=np.int32)
    option = np.full(1, -1, dtype=np.int64)
    initial_obs = read_obs()
    prior_current = status23(initial_obs)[None, :]
    for tick, original in enumerate(replay_actions):
        action = dict(original)
        action["cam"] = 1 if tick % FRAME_EVERY == 0 else 0
        proc.stdin.write(json.dumps(action) + "\n")
        proc.stdin.flush()
        obs = read_obs()
        current = status23(obs)[None, :]
        best = np.maximum(best, current)
        best_units = np.maximum(best_units, diamond_units_numpy(current))
        option = advance_curriculum_stage_numpy(
            option, best, best_units, current, prior_current)
        prior_current = current.copy()
        if tick % FRAME_EVERY == 0:
            sampled[tick] = (obs, max(0, int(option[0])), original)
    proc.stdin.close()
    rc = proc.wait(timeout=180)
    if rc:
        raise RuntimeError(f"learned replay rc={rc}: {proc.stderr.read()}")

    final_status = status23(obs)
    if not np.all(final_status[18:23] > 0):
        raise AssertionError(
            f"video replay lacks full diamond tool set: {final_status.tolist()}")
    if not np.array_equal(final_status,
                          np.asarray(meta["final_status23"], np.int32)):
        raise AssertionError("video replay final status differs from rollout")

    bold, small = fonts()
    gap = 10
    panel_w, panel_h = CAM_W * PANEL_SCALE, CAM_H * PANEL_SCALE
    width, height = GAME_W + gap + panel_w, 550
    frame_ticks = sorted(int(name[6:12]) for name in os.listdir(fdir)
                         if name.startswith("frame_"))
    for ordinal, tick in enumerate(frame_ticks):
        game = Image.open(os.path.join(fdir, f"frame_{tick:06d}.ppm"))
        canvas = Image.new("RGB", (width, height), (15, 17, 20))
        canvas.paste(game, (0, height - GAME_H))
        obs, stage, sampled_action = sampled[tick]
        canvas.paste(Image.fromarray(panel_img(obs)),
                     (GAME_W + gap, height - panel_h))
        draw = ImageDraw.Draw(canvas)
        label = CURRICULUM_NAMES[min(stage, len(CURRICULUM_NAMES) - 1)] \
            .replace("_", " ")
        draw.text((12, 8),
                  f"Learned neural policy | option {stage:02d}: {label}",
                  fill=(255, 232, 132), font=bold)
        line1, line2 = inventory_lines(obs)
        draw.text((12, 36), line1, fill=(215, 215, 215), font=small)
        draw.text((12, 56), line2, fill=(150, 235, 235), font=small)
        draw.text((GAME_W + gap, 8), "public semantic camera (64x36)",
                  fill=(190, 190, 190), font=small)
        draw.text((GAME_W + gap, 30),
                  f"policy: {meta['policy']} | {meta['mode']}",
                  fill=(100, 235, 235), font=small)
        if "inventory_source" in sampled_action:
            draw.text(
                (GAME_W + gap, 50),
                f"sampled swap: slot {sampled_action['inventory_source']} "
                f"-> hotbar {sampled_action['inventory_hotbar']}",
                fill=(255, 190, 105), font=small)
        canvas.save(os.path.join(cdir, f"c_{ordinal:06d}.png"))

    last = len(frame_ticks) - 1
    source = os.path.join(cdir, f"c_{last:06d}.png")
    for offset in range(1, 3 * FPS + 1):
        shutil.copyfile(source,
                        os.path.join(cdir, f"c_{last + offset:06d}.png"))
    mp4 = os.path.join(OUT, f"{stem_name}.mp4")
    encode(cdir, mp4, fps=FPS)
    print(f"learned all-tools video PASS: {mp4}")


if __name__ == "__main__":
    main()
