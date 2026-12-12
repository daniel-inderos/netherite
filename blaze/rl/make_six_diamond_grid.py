"""Replay six spawn-to-diamond traces and render a synchronized 3x2 MP4."""
import bisect
import hashlib
import json
import math
import os
import shutil
import subprocess

from PIL import Image, ImageDraw, ImageFont


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "out")
MAGMA = os.path.join(ROOT, "magma", "magma_game")
SEEDS = (2, 3, 14, 16, 27, 46)
FRAME_EVERY = 20
FPS = 20
SOURCE_W, SOURCE_H = 480, 270
TILE_W, TILE_H = 640, 360
VIDEO_W, VIDEO_H = 1920, 1080
GRID_Y = 150
FINAL_FREEZE = 3 * FPS
DOWNLOAD = os.path.expanduser(
    "~/Downloads/netherite_six_seed_diamonds_grid.mp4")


def font(size, bold=False):
    names = (["/System/Library/Fonts/Supplemental/Arial Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
             if bold else
             ["/System/Library/Fonts/Supplemental/Arial.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"])
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


TITLE = font(38, True)
SUBTITLE = font(20)
LABEL = font(21, True)
SMALL = font(16)


def read_obs(proc):
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("magma replay ended before returning an observation")
        if line.startswith("{"):
            return json.loads(line)


def replay(seed):
    action_path = os.path.join(OUT, f"diamond_actions_s{seed}.json")
    meta_path = os.path.join(OUT, f"diamond_actions_s{seed}.meta.json")
    actions = json.load(open(action_path))
    meta = json.load(open(meta_path))
    frame_dir = os.path.join(OUT, f"diamond_grid_frames_s{seed}")
    shutil.rmtree(frame_dir, ignore_errors=True)
    os.makedirs(frame_dir)
    cmd = [MAGMA, "--rl", "--render", "off", "--pace", "unlimited",
           "--seed", str(seed), "--mobs", "off", "--width", str(SOURCE_W),
           "--height", str(SOURCE_H), "--frames-out", frame_dir,
           "--frame-offset", "0", "--frame-every", str(FRAME_EVERY)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, bufsize=1)
    obs = read_obs(proc)
    for action in actions:
        proc.stdin.write(json.dumps(action, separators=(",", ":")) + "\n")
        proc.stdin.flush()
        obs = read_obs(proc)
    proc.stdin.close()
    try:
        rc = proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise RuntimeError(f"seed {seed} replay did not exit")
    if rc:
        raise RuntimeError(f"seed {seed} replay failed rc={rc}: " +
                           proc.stderr.read()[-1000:])
    diamonds = obs.get("inv_diamond", [0])[0]
    if diamonds < 1:
        raise RuntimeError(f"seed {seed} replay ended without a diamond")
    frames = sorted(
        int(name[6:12]) for name in os.listdir(frame_dir)
        if name.startswith("frame_") and name.endswith(".ppm"))
    if not frames:
        raise RuntimeError(f"seed {seed} replay produced no frames")
    print(f"verified seed {seed}: {len(actions)} ticks, {diamonds} diamond(s), "
          f"{len(frames)} frames", flush=True)
    return {"seed": seed, "actions": len(actions), "diamonds": diamonds,
            "meta": meta, "frame_dir": frame_dir, "frames": frames}


def stage_at(run, tick):
    if tick >= run["actions"]:
        return "DIAMOND OBTAINED"
    for stage in run["meta"]["stages"]:
        if tick < stage["end"]:
            return stage["name"].replace("_", " ").upper()
    return "DIAMOND SEARCH"


def source_frame(run, tick):
    wanted = min(tick, run["actions"])
    pos = bisect.bisect_right(run["frames"], wanted) - 1
    frame_id = run["frames"][max(0, pos)]
    path = os.path.join(run["frame_dir"], f"frame_{frame_id:06d}.ppm")
    with Image.open(path) as image:
        return image.convert("RGB").resize((TILE_W, TILE_H), Image.Resampling.LANCZOS)


def compose_frame(runs, tick):
    canvas = Image.new("RGB", (VIDEO_W, VIDEO_H), (9, 12, 17))
    draw = ImageDraw.Draw(canvas)
    draw.text((55, 28), "SIX SEEDS. SIX DIAMONDS.", font=TITLE,
              fill=(244, 248, 251))
    draw.text((57, 82),
              "Scripted survival agents | synchronized game ticks | 20x speed",
              font=SUBTITLE, fill=(153, 166, 178))
    for index, run in enumerate(runs):
        x = (index % 3) * TILE_W
        y = GRID_Y + (index // 3) * TILE_H
        tile = source_frame(run, tick)
        canvas.paste(tile, (x, y))
        done = tick >= run["actions"]
        draw.rectangle((x, y, x + TILE_W - 1, y + 47),
                       fill=(10, 14, 19))
        draw.text((x + 15, y + 11), f"SEED {run['seed']}", font=LABEL,
                  fill=(247, 249, 250))
        label = stage_at(run, tick)
        box = draw.textbbox((0, 0), label, font=SMALL)
        draw.text((x + TILE_W - (box[2] - box[0]) - 15, y + 15), label,
                  font=SMALL, fill=(90, 232, 151) if done else (242, 196, 91))
        draw.rectangle((x, y, x + TILE_W - 1, y + TILE_H - 1),
                       outline=(57, 203, 125) if done else (56, 67, 79),
                       width=4 if done else 2)
    seconds = tick / 20.0
    draw.text((57, 912), f"GAME TIME  {int(seconds // 60):02d}:{seconds % 60:04.1f}",
              font=LABEL, fill=(226, 232, 238))
    draw.text((57, 955),
              "Each panel begins at spawn. A completed panel freezes on its success frame.",
              font=SUBTITLE, fill=(153, 166, 178))
    draw.text((57, 999), "Minecraft 1.11.2-compatible Netherite/Magma simulation",
              font=SMALL, fill=(102, 116, 128))
    return canvas


def main():
    if not os.path.isfile(MAGMA):
        raise RuntimeError(f"missing executable: {MAGMA}")
    runs = [replay(seed) for seed in SEEDS]
    max_tick = max(run["actions"] for run in runs)
    frame_count = math.ceil(max_tick / FRAME_EVERY) + 1 + FINAL_FREEZE
    os.makedirs(os.path.dirname(DOWNLOAD), exist_ok=True)
    partial = DOWNLOAD + ".partial.mp4"
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{VIDEO_W}x{VIDEO_H}", "-r", str(FPS), "-i", "-",
         "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", partial],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for index in range(frame_count):
        sample_index = min(index, frame_count - FINAL_FREEZE - 1)
        tick = min(sample_index * FRAME_EVERY, max_tick)
        ffmpeg.stdin.write(compose_frame(runs, tick).tobytes())
        if index and index % 100 == 0:
            print(f"composed {index}/{frame_count} frames", flush=True)
    ffmpeg.stdin.close()
    rc = ffmpeg.wait()
    if rc:
        raise RuntimeError("ffmpeg failed: " +
                           ffmpeg.stderr.read().decode("utf-8", "replace")[-2000:])
    os.replace(partial, DOWNLOAD)
    digest = hashlib.sha256(open(DOWNLOAD, "rb").read()).hexdigest()
    report = {"output": DOWNLOAD, "sha256": digest, "fps": FPS,
              "width": VIDEO_W, "height": VIDEO_H,
              "runs": [{key: run[key] for key in
                         ("seed", "actions", "diamonds")} for run in runs]}
    report_path = os.path.join(OUT, "six_diamond_grid_report.json")
    with open(report_path, "w") as stream:
        json.dump(report, stream, indent=2)
    print(f"wrote {DOWNLOAD}", flush=True)
    print(f"sha256 {digest}", flush=True)


if __name__ == "__main__":
    main()
