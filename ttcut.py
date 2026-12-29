#!/usr/bin/env python3
"""ttcut: cut table tennis videos down to the active rallies.

Pipeline (see projektkonzept_tischtennis_auto_cut.md):
  analyze   decode only the keyframes (every 0.5 s on the Canon R5 C), run a
            YOLO pose model, decide per keyframe whether a rally is going on
  segments  smooth the per-frame decisions into rally segments
  cut       cut the segments with ffmpeg stream copy and concatenate them
  preview   draw the zone polygons on a frame to tune zones.json
  label     write a proposal of the true rallies to correct by hand
  eval      compare the detected rallies with hand-made labels
  from-edit labels for eval from a video you cut by hand
  learn     train a detector for a camera position from labelled videos
  review    correct the detected rallies in the browser
  improve   train a better detector from all checked videos
  points    work out the score without a scoreboard in the picture
  run       analyze + segments + cut for one or more input files
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict, replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path

# COCO keypoint indices used by YOLO pose models
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16

ANALYSIS_WIDTH = 960
EVENT_PREFIX = "@TTCUT "


# --------------------------------------------------------------------------
# progress and debug logs
# --------------------------------------------------------------------------

class _Tee:
    """Copies everything written to stdout/stderr into the human debug log
    (progress lines ending in \r are left out)."""

    def __init__(self, stream, rep: "Reporter"):
        self.stream, self.rep = stream, rep

    def write(self, text):
        self.stream.write(text)
        self.rep.human_text(text)
        return len(text)

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


class Reporter:
    """Structured events for the GUI (--events: one '@TTCUT {json}' line per
    event on stdout) and two debug logs next to the output:
    <name>.debug.log (for humans: the console output with timestamps) and
    <name>.debug.jsonl (for tools/AI: one JSON object per line)."""

    def __init__(self):
        self.gui = False
        self.jsonl = None
        self.human = None
        self.t0 = time.time()
        self.lock = threading.Lock()
        self._partial = ""

    def open(self, base: Path | None, gui: bool) -> None:
        self.gui = gui
        if base is not None:
            self.jsonl = open(f"{base}.debug.jsonl", "w", encoding="utf-8")
            self.human = open(f"{base}.debug.log", "w", encoding="utf-8")
            sys.stdout = _Tee(sys.stdout, self)
            sys.stderr = _Tee(sys.stderr, self)

    def human_text(self, text: str) -> None:
        if not self.human:
            return
        with self.lock:
            buf = self._partial + text
            *lines, self._partial = buf.split("\n")
            for line in lines:
                line = line.rsplit("\r", 1)[-1]      # keep only the final state of a progress line
                if line.startswith(EVENT_PREFIX):
                    continue
                self.human.write(f"[{self.elapsed()}] {line}\n")
            self.human.flush()

    def elapsed(self) -> str:
        t = int(time.time() - self.t0)
        return f"{t // 3600:d}:{t // 60 % 60:02d}:{t % 60:02d}"

    def event(self, kind: str, _gui: bool = True, **data) -> None:
        rec = {"ts": datetime.now().isoformat(timespec="milliseconds"),
               "elapsed_s": round(time.time() - self.t0, 3), "event": kind, **data}
        line = json.dumps(rec, ensure_ascii=False, default=str)
        with self.lock:
            if self.jsonl:
                self.jsonl.write(line + "\n")
                self.jsonl.flush()
        if self.gui and _gui:
            out = sys.stdout.stream if isinstance(sys.stdout, _Tee) else sys.stdout
            out.write(EVENT_PREFIX + line + "\n")
            out.flush()

    def close(self) -> None:
        for f in (self.jsonl, self.human):
            if f:
                f.close()
        self.jsonl = self.human = None


REP = Reporter()


def fmt_eta(sec: float | None) -> str:
    if sec is None or sec != sec or sec < 0:
        return "?"
    sec = int(sec)
    return f"{sec // 3600}:{sec // 60 % 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"


def environment_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "cwd": os.getcwd(),
            "argv": sys.argv}
    for mod in ("ultralytics", "torch", "cv2", "numpy", "PIL"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:  # noqa: BLE001
            info[mod] = None
    try:
        import torch
        info["cuda"] = torch.cuda.is_available() and torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        info["cuda"] = None
    try:
        info["ffmpeg"] = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.split("\n")[0]
    except OSError:
        info["ffmpeg"] = None
    return info


QUIET = {"creationflags": 0x08000000} if os.name == "nt" else {}    # CREATE_NO_WINDOW


def gpu_load() -> dict | None:
    """Load in percent of the parts of the graphics card, None without NVIDIA."""
    keys = {"encoder": "utilization.encoder", "decoder": "utilization.decoder", "gpu": "utilization.gpu",
            "clock": "clocks.video", "max_clock": "clocks.max.video"}
    # clocks.max.video and the encoder load are unknown to some drivers: then ask for less
    for names in (list(keys), ["encoder", "decoder", "gpu", "clock"], ["gpu", "clock"]):
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=name," + ",".join(keys[n] for n in names),
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10, **QUIET)
        except (OSError, subprocess.SubprocessError):
            return None
        if r.returncode == 0 and r.stdout.strip():
            name, *vals = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
            return {"name": name, **{n: int(x) for n, x in zip(names, vals) if x.isdigit()}}
    return None


def cpu_seconds(proc=None) -> float | None:
    """Processor time: on Windows of this finished process, else of all finished children."""
    try:
        if os.name != "nt":
            import resource
            r = resource.getrusage(resource.RUSAGE_CHILDREN)
            return r.ru_utime + r.ru_stime
        if proc is None:
            return 0.0
        import ctypes
        t = [ctypes.c_ulonglong() for _ in range(4)]             # created, ended, kernel, user in 100 ns
        ok = ctypes.windll.kernel32.GetProcessTimes(ctypes.c_void_p(int(proc._handle)), *(ctypes.byref(x) for x in t))
        return (t[2].value + t[3].value) / 1e7 if ok else None
    except Exception:  # noqa: BLE001 - only for the log
        return None


class Step:
    """Measures one step of a run for the debug logs: duration, load of the
    computer and what is added to `info` (bytes, media_s, fps ...)."""
    done: list[dict] = []

    def __init__(self, name: str, **info):
        self.name, self.info = name, info
        self.over = threading.Event()
        self.loads: list[dict] = []

    def watch(self) -> None:
        try:
            import psutil                        # comes with ultralytics
            psutil.cpu_percent()
        except Exception:  # noqa: BLE001
            psutil = None
        gpu = True
        while not self.over.wait(2):
            one = {"cpu": psutil.cpu_percent()} if psutil else {}
            if gpu:
                load = gpu_load()
                gpu = load is not None
                one.update({k: x for k, x in (load or {}).items() if k in ("encoder", "decoder", "gpu")})
            self.loads.append(one)

    def __enter__(self):
        self.t0 = time.time()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, kind, *_) -> None:
        sec = time.time() - self.t0
        self.over.set()
        self.thread.join(1)
        d = {"step": self.name, "seconds": round(sec, 2), "ok": kind is None, **self.info}
        if d.get("bytes") and d["ok"]:
            d["mb_per_s"] = round(d["bytes"] / 1e6 / max(0.01, sec), 1)
        if d.get("media_s") and d["ok"]:
            d["realtime"] = round(d["media_s"] / max(0.01, sec), 2)
        loads = list(self.loads)
        for k in ("cpu", "encoder", "decoder", "gpu"):
            vals = [x[k] for x in loads if k in x]
            if vals:
                d[f"{k}_load"] = {"mean": round(sum(vals) / len(vals)), "max": round(max(vals))}
        Step.done.append(d)
        REP.event("step", **d)


def media_info(path: Path) -> dict:
    """Size, length, bit rates and formats of a video for the logs."""
    d: dict = {"file": path.name}
    try:
        d["bytes"] = path.stat().st_size
        info = json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration,bit_rate:stream=codec_type,codec_name,profile,"
             "width,height,pix_fmt,avg_frame_rate,bit_rate,sample_rate,channels", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=60, check=True).stdout)
        d["seconds"] = round(float(info["format"]["duration"]), 2)
        for st in info["streams"]:
            if st.get("codec_type") in ("video", "audio") and st["codec_type"] not in d:
                d[st["codec_type"]] = {k: x for k, x in st.items() if k != "codec_type"}
    except Exception as e:  # noqa: BLE001 - only for the log
        d["error"] = str(e)
    return d


def media_text(d: dict) -> str:
    def mbit(st: dict) -> float:
        return int(st["bit_rate"]) / 1e6 if str(st.get("bit_rate", "")).isdigit() else 0.0
    out = [f"{d['file']}: {d.get('bytes', 0) / 1e9:.2f} GB", fmt_eta(d.get("seconds"))]
    v, a = d.get("video"), d.get("audio")
    if v:
        num, _, den = v.get("avg_frame_rate", "0/1").partition("/")
        fps = float(num) / float(den) if den.isdigit() and int(den) else 0.0
        out.append(f"{v.get('codec_name')} {v.get('width')}x{v.get('height')} {v.get('pix_fmt')} {fps:.2f} fps {mbit(v):.0f} Mbit/s")
    if a:
        out.append(f"Ton {a.get('codec_name')} {a.get('channels')} Kanäle {1000 * mbit(a):.0f} kbit/s")
    return ", ".join(out)


def summary(videos: list[Path], output: Path, started: float) -> None:
    """All measured steps, the files and the whole duration, at the end of both logs."""
    total = time.time() - started
    src = [media_info(v) for v in videos]
    wrote = [d for d in Step.done if d["step"] in ("Zusammenfügen", "Einbrennen")]
    out = media_info(output) if wrote and all(d["ok"] for d in Step.done) and output.is_file() else None
    REP.event("summary", seconds=round(total, 1), sources=src, output=out, steps=Step.done)
    lines = [f"--- Zusammenfassung, Gesamtdauer {fmt_eta(total)} ---", *("Original  " + media_text(d) for d in src)]
    if out:
        lines.append("Ergebnis  " + media_text(out))
    names = {"cpu": "Prozessor", "encoder": "Video Encode", "decoder": "Video Decode", "gpu": "GPU"}
    for d in Step.done:
        t = [f"{d['step']}{' ' + d['file'] if d.get('file') else ''}: {d['seconds']:.1f} s"]
        t += [f"{d['bytes'] / 1e9:.2f} GB, {d['mb_per_s']:.0f} MB/s"] if d.get("mb_per_s") else []
        t += [f"{d['fps']:.0f} fps"] if d.get("fps") else []
        t += [f"{d['realtime']:.2f}x Echtzeit"] if d.get("realtime") else []
        t += [f"ffmpeg {d['cpu_s'] / max(0.01, d['seconds']):.1f} Kerne"] if d.get("cpu_s") else []
        t += [f"Ton allein etwa {d['sound_s']:.0f} s"] if d.get("sound_s") else []
        t += [f"{what} {d[k + '_load']['mean']} %" for k, what in names.items() if f"{k}_load" in d]
        t += [str(d["note"])] if d.get("note") else []
        lines.append(("" if d["ok"] else "ABGEBROCHEN ") + ", ".join(t))
        for part in d.get("parts", []):
            lines.append(f"    {part['name']}: {part['seconds']:.1f} s"
                         + (f", {part['realtime']:.2f}x Echtzeit" if part.get("realtime") else "")
                         + (f", {part['bytes'] / 1e9:.2f} GB" if part.get("bytes") else ""))
    print("\n".join(lines), file=sys.stderr)


def run_ffmpeg(cmd: list[str], **kw) -> float | None:
    """Run ffmpeg, put its error output into the logs and fail with it.
    Returns the processor time it took."""
    before = cpu_seconds()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace", **kw)
    try:
        r = subprocess.CompletedProcess(cmd, None, *proc.communicate())
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    r.returncode = proc.returncode
    after = cpu_seconds(proc)
    if r.stderr.strip():
        print(r.stderr.rstrip(), file=sys.stderr)
    if r.returncode:
        REP.event("ffmpeg_error", cmd=cmd, returncode=r.returncode, stderr=r.stderr[-4000:])
        raise subprocess.CalledProcessError(r.returncode, cmd, stderr=r.stderr)
    return None if before is None or after is None else round(after - before, 2)


class Watch:
    """Progress of a step that only writes files: compares the bytes written
    with the bytes expected, twice a second, in a thread of its own."""

    def __init__(self, phase: str, expected: float, files):
        self.phase, self.expected, self.files = phase, max(1.0, expected), files
        self.info: dict = {}
        self.over = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def size(self) -> int:
        n = 0
        for f in list(self.files()):
            try:
                n += os.stat(f).st_size
            except OSError:
                pass
        return n

    def run(self) -> None:
        seen = [(time.time(), 0)]
        while not self.over.wait(0.5):
            now, n = time.time(), self.size()
            seen = [x for x in seen if now - x[0] < 15] + [(now, n)]     # speed of the last 15 s
            rate = (n - seen[0][1]) / max(0.1, now - seen[0][0])
            REP.event("progress", phase=self.phase, bytes=n, expected=round(self.expected), rate=round(rate),
                      eta_s=max(0.0, self.expected - n) / rate if rate > 0 else None, **self.info)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.over.set()
        self.thread.join(5)


class Progress:
    """Analysis progress over all videos to analyse: keyframes done, rate, ETA."""

    def __init__(self, total_frames: int, n_videos: int):
        self.total = max(1, total_frames)
        self.done = 0
        self.n_videos = n_videos
        self.t0 = None      # set at the first frame: model loading does not count

    def tick(self) -> None:
        self.done += 1
        if self.t0 is None:
            self.t0, self.first = time.time(), self.done

    def rate(self) -> float:
        if self.t0 is None:
            return 0.0
        dt = time.time() - self.t0
        return (self.done - self.first) / dt if dt > 0 else 0.0

    def eta(self) -> float | None:
        r = self.rate()
        return (self.total - self.done) / r if r > 0 else None


class LiveScore:
    """Live set/rally count during the analysis, and the score when the
    match file gives who won each rally."""

    def __init__(self, p: "Params", match=None, expected: list | None = None):
        self.p = p
        self.states = None
        self.expected = expected or []
        if match is not None and match.sets:
            from scoreboard import score_sets
            self.states, _ = score_sets(match)

    def status(self, rows: list[dict], set_offset: int) -> dict:
        phases = rally_phases(rows, self.p) if rows else []
        sets = split_sets(phases, self.p.set_gap) if phases else [[]]
        idx = set_offset + len(sets) - 1          # 0-based over all videos
        rallies = len(sets[-1])
        out = {"set": idx + 1, "rallies": rallies, "rallies_video": len(phases),
               "sets_in_video": [len(st) for st in sets]}
        if idx < len(self.expected):
            a, b = self.expected[idx]
            out["expected"] = f"{a}:{b}"
            out["expected_points"] = a + b
        if self.states and idx < len(self.states):
            st = self.states[idx][min(rallies, len(self.states[idx]) - 1)]
            out["score"] = f"{st.top_points}:{st.bottom_points}"
            out["games"] = f"{st.top_games}:{st.bottom_games}"
            out["server"] = st.server
        return out


# --------------------------------------------------------------------------
# ffmpeg helpers
# --------------------------------------------------------------------------

def probe_video(path: Path) -> tuple[int, int, float]:
    """Return width, height and duration in seconds."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height:format=duration",
         "-of", "json", str(path)],
        check=True, capture_output=True, text=True).stdout
    info = json.loads(out)
    st = info["streams"][0]
    return int(st["width"]), int(st["height"]), float(info["format"]["duration"])


def keyframe_times(path: Path) -> list[float]:
    """Presentation times of all video keyframes, read from the packet index
    (no decoding, takes a few seconds even for long files)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True).stdout
    times = []
    for line in out.splitlines():
        parts = line.split(",")
        if len(parts) >= 2 and "K" in parts[1] and parts[0] not in ("", "N/A"):
            times.append(float(parts[0]))
    return sorted(times)


def resolve_device(device: str) -> str:
    """'auto' picks the first CUDA GPU when torch sees one, else the CPU."""
    if device != "auto":
        return device
    try:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def hwaccel_args(hwaccel: str) -> list[str]:
    """ffmpeg input options for hardware decoding ('none', 'cuda', 'auto', ...).
    Decoded frames are copied back to system memory, so the CPU filter chain
    stays the same."""
    return [] if hwaccel in ("", "none") else ["-hwaccel", hwaccel]


def iter_keyframes(path: Path, width: int, hwaccel: str = "none"):
    """Yield (index, BGR frame) for every keyframe, scaled to `width`.

    Only the I-frames are decoded (-skip_frame nokey), which is several times
    faster than decoding the full 4K/60p stream.
    """
    import numpy as np

    src_w, src_h, _ = probe_video(path)
    height = round(src_h * width / src_w / 2) * 2
    cmd = ["ffmpeg", "-v", "error", *hwaccel_args(hwaccel), "-skip_frame", "nokey", "-i", str(path),
           "-map", "0:v:0", "-vf", f"scale={width}:{height}", "-fps_mode", "passthrough",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    size = width * height * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    try:
        i = 0
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield i, np.frombuffer(buf, np.uint8).reshape(height, width, 3)
            i += 1
    finally:
        proc.stdout.close()
        proc.wait()


# --------------------------------------------------------------------------
# zones and pose logic
# --------------------------------------------------------------------------

def load_zones(path: Path) -> dict:
    """zones.json: polygons in normalized image coordinates (0..1)."""
    cfg = json.loads(path.read_text())
    if len(cfg.get("sides", {})) < 2:
        sys.exit(f"{path}: need at least two sides under 'sides'")
    return cfg


def point_in_polygon(x: float, y: float, poly: list[list[float]]) -> bool:
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def angle(a, b, c) -> float:
    """Angle at b in degrees between the segments b-a and b-c."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n = math.hypot(*v1) * math.hypot(*v2)
    if n == 0:
        return 180.0
    cos = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / n))
    return math.degrees(math.acos(cos))


@dataclass
class Person:
    foot_x: float      # normalized
    foot_y: float
    knee_angle: float  # smallest visible hip-knee-ankle angle, 180 = straight
    crouch: bool
    conf: float


def person_from_pose(box, kpts, kconf, img_w, img_h, cfg) -> Person:
    """box: x1,y1,x2,y2 in pixels; kpts: 17x2 pixels; kconf: 17 confidences."""
    kmin = cfg.get("keypoint_conf", 0.4)
    ankles = [kpts[i] for i in (L_ANKLE, R_ANKLE) if kconf[i] >= kmin]
    if ankles:
        fx = sum(p[0] for p in ankles) / len(ankles)
        fy = max(p[1] for p in ankles)
    else:  # feet outside the frame or hidden: bottom centre of the box
        fx, fy = (box[0] + box[2]) / 2, box[3]
    angles = []
    for hip, knee, ankle in ((L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE)):
        if min(kconf[hip], kconf[knee], kconf[ankle]) >= kmin:
            angles.append(angle(kpts[hip], kpts[knee], kpts[ankle]))
    knee = min(angles) if angles else 180.0
    return Person(fx / img_w, fy / img_h, knee, knee <= cfg.get("crouch_knee_angle", 155), 0.0)


def judge_frame(persons: list[Person], cfg: dict) -> tuple[bool, dict]:
    """A rally is on when every side has at least `min_ready_per_side` players
    in its zone, and a player in ready stance (crouched) on every side, or
    with "ready_sides": "any" on at least one side (for camera positions
    where the table hides the legs of the far player)."""
    need = cfg.get("min_ready_per_side", 1)
    any_side = cfg.get("ready_sides", "all") == "any"
    detail = {}
    present = True
    ready_sides = 0
    for name, poly in cfg["sides"].items():
        inside = [p for p in persons if point_in_polygon(p.foot_x, p.foot_y, poly)]
        ready = [p for p in inside if p.crouch]
        detail[f"{name}_in"] = len(inside)
        detail[f"{name}_ready"] = len(ready)
        present &= len(inside) >= need
        ready_sides += bool(ready)
    active = present and (ready_sides >= 1 if any_side else ready_sides == len(cfg["sides"]))
    return active, detail


# --------------------------------------------------------------------------
# analyze
# --------------------------------------------------------------------------

def analyze(video: Path, zones: dict, model_name: str, out_csv: Path, width: int,
            device: str = "auto", hwaccel: str = "none", progress: Progress | None = None,
            live: LiveScore | None = None, set_offset: int = 0, video_no: int = 1,
            times: list[float] | None = None) -> list[dict]:
    from ultralytics import YOLO

    device = resolve_device(device)
    half = device.startswith("cuda")
    print(f"{video.name}: model on {device}{' (fp16)' if half else ''}, decoding with hwaccel={hwaccel}",
          file=sys.stderr)
    model = YOLO(model_name)
    times = times if times is not None else keyframe_times(video)
    progress = progress or Progress(len(times), 1)
    REP.event("analyze_start", video=str(video), video_no=video_no, keyframes=len(times), device=device,
              fp16=half, hwaccel=hwaccel, model=model_name, width=width, zones=zones)
    rows = []
    poses = []
    person_conf = zones.get("person_conf", 0.35)
    t_start = None
    last = 0.0
    for i, frame in iter_keyframes(video, width, hwaccel):
        if i >= len(times):
            break
        h, w = frame.shape[:2]
        res = model.predict(frame, classes=[0], conf=min(POSE_CONF, person_conf),
                            device=device, quantize=16 if half else None, verbose=False)[0]
        persons = []
        frame_poses = []
        if res.keypoints is not None and len(res.boxes):
            boxes = res.boxes.xyxy.cpu().numpy()
            kp = res.keypoints.xy.cpu().numpy()
            kc = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else None
            for b, k, c, bc in zip(boxes, kp, kc if kc is not None else [[1.0] * 17] * len(boxes),
                                   res.boxes.conf.cpu().numpy()):
                frame_poses.append(pack_pose(b, k, c, float(bc), w, h))
                if bc < person_conf:
                    continue
                p = person_from_pose(b, k, c, w, h, zones)
                p.conf = float(bc)
                persons.append(p)
        poses.append({"t": round(times[i], 3), "p": frame_poses})
        active, detail = judge_frame(persons, zones)
        row = {"t": round(times[i], 3), "active": int(active), "persons": len(persons), **detail}
        rows.append(row)
        progress.tick()
        if REP.jsonl:
            REP.event("frame", False, video_no=video_no, i=i, **row,
                      people=[{"foot": [round(pp.foot_x, 3), round(pp.foot_y, 3)], "knee": round(pp.knee_angle),
                               "crouch": pp.crouch, "conf": round(pp.conf, 2)} for pp in persons])
        now = time.time()
        if t_start is None:
            t_start = now
        if now - last >= 0.5 or i == len(times) - 1:
            last = now
            dt = now - t_start
            fps = i / dt if dt > 0 else 0.0
            info = {"video": video.name, "video_no": video_no, "videos": progress.n_videos,
                    "frame": i + 1, "frames": len(times), "t": times[i], "duration": times[-1],
                    "fps": round(fps, 2), "realtime": round(times[i] / dt, 2) if dt > 0 else 0,
                    "done": progress.done, "total": progress.total,
                    "eta_s": progress.eta(), "active": int(active)}
            if live:
                info.update(live.status(rows, set_offset))
            REP.event("progress", phase="analyze", **info)
            sc = f"  Satz {info['set']} Ballwechsel {info['rallies']}" if live else ""
            sc += f" ({info['score']})" if live and "score" in info else ""
            print(f"\r{video.name}: {i + 1}/{len(times)} keyframes  {fps:5.1f} fps  "
                  f"{info['realtime']:.1f}x  ETA {fmt_eta(info['eta_s'])}{sc}   ", end="", file=sys.stderr)
    print(file=sys.stderr)
    REP.event("analyze_end", video=str(video), video_no=video_no, frames=len(rows),
              seconds=round(time.time() - (t_start or time.time()), 1))
    if not rows:
        sys.exit(f"{video}: no keyframes decoded (ffmpeg problem? see the debug log)")
    with out_csv.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    poses_path(out_csv).write_text(json.dumps({"version": 1, "width": width, "model": model_name,
                                               "frames": poses}, separators=(",", ":")))
    return rows


# --------------------------------------------------------------------------
# learned detector: pose features + logistic regression, trained on labels
# (e.g. from a hand-cut first set via from-edit), per camera position
# --------------------------------------------------------------------------

POSE_CONF = 0.25          # detections down to this confidence are kept in the pose file
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 0, 5, 6, 7, 8, 9, 10
POSE_FEATURES = ["pres", "top", "height", "cx", "torso", "lean", "knee", "elbow", "wrist", "move", "armmove"]


def poses_path(csv_path: Path) -> Path:
    """<video>.ttcut.csv -> <video>.ttcut.poses.json"""
    return csv_path.with_suffix(".poses.json")


def pack_pose(box, kpts, kconf, conf: float, w: int, h: int) -> list:
    """One person as a flat list: conf, box (4), 17 keypoints x/y, 17 confidences; normalised."""
    out = [round(conf, 3), *(round(float(v), 4) for v in (box[0] / w, box[1] / h, box[2] / w, box[3] / h))]
    for x, y in kpts:
        out += [round(float(x) / w, 4), round(float(y) / h, 4)]
    return out + [round(float(c), 2) for c in kconf]


def unpack_pose(v: list) -> tuple[float, list[float], list[tuple[float, float]], list[float]]:
    kp = [(v[5 + 2 * i], v[6 + 2 * i]) for i in range(17)]
    return v[0], v[1:5], kp, v[39:56]


def side_player(frame_poses: list, poly: list, zones: dict):
    """The biggest person whose foot point (lower ankle, else bottom of the
    box) is in the side's zone."""
    kmin = zones.get("keypoint_conf", 0.4)
    best = None
    for v in frame_poses:
        conf, box, kp, kc = unpack_pose(v)
        if conf < zones.get("person_conf", 0.35):
            continue
        ankles = [kp[i] for i in (L_ANKLE, R_ANKLE) if kc[i] >= kmin]
        fx, fy = ((sum(a[0] for a in ankles) / len(ankles), max(a[1] for a in ankles)) if ankles
                  else ((box[0] + box[2]) / 2, box[3]))
        if point_in_polygon(fx, fy, poly) and (best is None or box[3] - box[1] > best[1][3] - best[1][1]):
            best = (conf, box, kp, kc)
    return best


def player_features(pl, prev, kmin: float) -> dict:
    """Posture of one player, scaled by the height of the box. Both body
    sides are combined (min/max), so left- and right-handers look alike."""
    nan = float("nan")
    if pl is None:
        return {"pres": 0.0}
    _, box, kp, kc = pl
    bh = max(1e-3, box[3] - box[1])
    ok = lambda *ix: min(kc[i] for i in ix) >= kmin
    mid = lambda a, b: ((kp[a][0] + kp[b][0]) / 2, (kp[a][1] + kp[b][1]) / 2)
    sh, hip = mid(L_SH, R_SH), mid(L_HIP, R_HIP)
    knees = [angle(kp[a], kp[b], kp[c]) for a, b, c in ((L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE)) if ok(a, b, c)]
    elbows = [angle(kp[a], kp[b], kp[c]) for a, b, c in ((L_SH, L_EL, L_WR), (R_SH, R_EL, R_WR)) if ok(a, b, c)]
    wrists = [kp[i][1] for i in (L_WR, R_WR) if kc[i] >= kmin]
    f = {"pres": 1.0, "top": box[1], "height": bh, "cx": (box[0] + box[2]) / 2,
         "torso": (hip[1] - sh[1]) / bh if ok(L_SH, R_SH, L_HIP, R_HIP) else nan,
         "lean": abs(hip[0] - sh[0]) / bh if ok(L_SH, R_SH, L_HIP, R_HIP) else nan,
         "knee": min(knees) if knees else nan,
         "elbow": min(elbows) if elbows else nan,
         "wrist": (min(wrists) - sh[1]) / bh if wrists and ok(L_SH, R_SH) else nan}
    if prev is not None:
        _, pbox, pkp, _ = prev
        f["move"] = math.hypot((kp[L_HIP][0] + kp[R_HIP][0] - pkp[L_HIP][0] - pkp[R_HIP][0]) / 2,
                               (kp[L_HIP][1] + kp[R_HIP][1] - pkp[L_HIP][1] - pkp[R_HIP][1]) / 2) / bh
        f["armmove"] = max(math.hypot(kp[i][0] - pkp[i][0], kp[i][1] - pkp[i][1]) for i in (L_WR, R_WR)) / bh
    return f


def pose_rows(frames: list[dict], zones: dict) -> list[dict]:
    rows = []
    prev: dict = {}
    for fr in frames:
        row = {"t": fr["t"]}
        for side, poly in zones["sides"].items():
            pl = side_player(fr["p"], poly, zones)
            for k, val in player_features(pl, prev.get(side), zones.get("keypoint_conf", 0.4)).items():
                row[f"{side}_{k}"] = val
            prev[side] = pl
        rows.append(row)
    return rows


def feature_matrix(rows: list[dict], names: list[str]):
    """Standardised per video (so the model does not depend on distances and
    sizes in one particular recording), missing values = video mean, plus the
    mean over the neighbouring keyframes and a bias column."""
    import numpy as np
    import warnings
    x = np.array([[r.get(k, np.nan) for k in names] for r in rows], float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # columns that are all missing
        mu = np.nanmean(x, 0)
        sd = np.nanstd(x, 0)
    mu = np.nan_to_num(mu)
    sd = np.where(np.nan_to_num(sd) > 1e-6, np.nan_to_num(sd), 1.0)
    z = np.nan_to_num((x - mu) / sd)
    ctx = (np.vstack([z[:1], z[:-1]]) + z + np.vstack([z[1:], z[-1:]])) / 3
    return np.hstack([z, ctx, np.ones((len(z), 1))])


def fit_logreg(x, y, l2: float = 1.0, iters: int = 3000, lr: float = 0.1):
    import numpy as np
    w = np.zeros(x.shape[1])
    for _ in range(iters):
        pr = 1 / (1 + np.exp(-x @ w))
        w -= lr * (x.T @ (pr - y) + l2 * w) / len(y)
    return w


def load_detector(path: str | Path | None) -> dict | None:
    if not path:
        return None
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("kind") != "ttcut-pose-logreg":
        sys.exit(f"{path}: not a ttcut detector file")
    return d


def detector_scores(csv_path: Path, det: dict):
    import numpy as np
    pp = poses_path(csv_path)
    if not pp.exists():
        sys.exit(f"{pp} missing: the analysis was made by an older ttcut without poses; "
                 f"analyze again (run --reanalyze)")
    frames = json.loads(pp.read_text())["frames"]
    rows = pose_rows(frames, det["zones"])
    s = 1 / (1 + np.exp(-feature_matrix(rows, det["features"]) @ np.array(det["weights"])))
    return [r["t"] for r in rows], s


def read_csv(path: Path, detector: dict | None = None) -> list[dict]:
    """Per keyframe t and active: from the rule (CSV) or, with a learned
    detector, from its score on the stored poses."""
    if detector:
        times, s = detector_scores(path, detector)
        th = detector["threshold"]
        return [{"t": t, "active": int(v > th), "score": float(v)} for t, v in zip(times, s)]
    with path.open() as f:
        return [{"t": float(r["t"]), "active": int(r["active"])} for r in csv.DictReader(f)]


def _rows_for_training(videos: list[Path], zones: dict, points: list[int | None]):
    import numpy as np
    data = []
    for v, pts in zip(videos, points):
        csv_path = v.with_suffix(".ttcut.csv")
        pp = poses_path(csv_path)
        if not pp.exists():
            sys.exit(f"{pp} missing: run 'analyze' (or run --reanalyze) on {v} first")
        truth_path = v.with_suffix(".truth.csv")
        truth = read_labels(truth_path) if truth_path.exists() else None
        if truth is None and pts is None:
            sys.exit(f"{v}: neither labels ({truth_path.name}, from 'from-edit' or 'label') "
                     f"nor a set score (--expect)")
        rows = pose_rows(json.loads(pp.read_text())["frames"], zones)
        y = np.array([any(s <= r["t"] <= e for s, e in truth) for r in rows], float) if truth else None
        data.append({"video": v, "rows": rows, "y": y, "truth": truth, "points": pts,
                     "kf": keyframe_times(v), "dur": probe_video(v)[2]})
    return data


def learn(videos: list[Path], zones: dict, out: Path, set_gap: float,
          expected: list[tuple[int, int]] | None = None, count_weight: float = 5.0) -> dict:
    """Fit the detector on labelled videos (<video>.truth.csv) and pick
    threshold and smoothing. Labelled videos are split into two halves in
    time: the model is fitted on one and the settings are scored on the
    other, so the reported numbers are not measured on the training data.
    `expected` (one set score per video, in order) adds videos without labels:
    for them the number of detected rallies should match the points."""
    import numpy as np

    names = [f"{side}_{f}" for side in zones["sides"] for f in POSE_FEATURES]
    points = [a + b for a, b in expected] if expected else []
    points += [None] * (len(videos) - len(points))
    data = _rows_for_training(videos, zones, points)
    labelled = [d for d in data if d["truth"]]
    if not labelled:
        sys.exit("learn needs at least one video with labels (<video>.truth.csv)")
    for d in data:
        d["x"] = feature_matrix(d["rows"], names)
    for d in labelled:
        d["x"] = feature_matrix(d["rows"], names)
        mid = d["rows"][len(d["rows"]) // 2]["t"]
        d["halves"] = [np.array([r["t"] < mid for r in d["rows"]]), np.array([r["t"] >= mid for r in d["rows"]])]
        d["truth_h"] = [[iv for iv in d["truth"] if iv[1] < mid], [iv for iv in d["truth"] if iv[0] >= mid]]

    def fit_on(mask_of):
        x = np.vstack([d["x"][mask_of(d)] for d in labelled])
        y = np.concatenate([d["y"][mask_of(d)] for d in labelled])
        return fit_logreg(x, y)

    def score(d, w):
        return 1 / (1 + np.exp(-d["x"] @ w))

    grid = [(th, g, ml, pre, post) for th in (0.4, 0.5, 0.6, 0.7) for g in (1.0, 1.5, 2.0, 2.5)
            for ml in (1.0, 1.5, 2.0, 3.0) for pre, post in ((0, 0), (0.5, 0.5), (0, 1), (0.5, 1), (1, 1))]

    def cost(rows, s, truth, d, c):
        th, g, ml, pre, post = c
        p = Params(max_gap=g, min_len=ml, pre=pre, post=post, set_gap=set_gap)
        act = [{"t": r["t"], "active": int(v > th)} for r, v in zip(rows, s)]
        ph = rally_phases(act, p)
        segs = build_segments(act, d["kf"], d["dur"], p, ph)
        r = evaluate(truth, segs)
        return r["rally_seconds_missing"] + r["pause_seconds_kept"] + 5 * abs(len(ph) - len(truth)), r, len(ph)

    def n_rallies(d, s, c):
        # counted like the check against the result and the scoreboard: detected rallies (phases)
        th, g, ml, pre, post = c
        p = Params(max_gap=g, min_len=ml, pre=pre, post=post, set_gap=set_gap)
        return len(rally_phases([{"t": r["t"], "active": int(v > th)} for r, v in zip(d["rows"], s)], p))

    # cross-validation over the halves: fit on one half, score the settings on the other
    folds = []
    for h in (0, 1):
        w = fit_on(lambda d: d["halves"][1 - h])
        for d in labelled:
            m = d["halves"][h]
            folds.append((d, [r for r, k in zip(d["rows"], m) if k], score(d, w)[m], d["truth_h"][h]))
    w_all = fit_on(lambda d: np.ones(len(d["rows"]), bool))
    counted = [(d, score(d, w_all)) for d in data if d["points"] is not None]

    def total_cost(c):
        t = sum(cost(rows, s, tr, d, c)[0] for d, rows, s, tr in folds)
        return t + count_weight * sum(abs(n_rallies(d, s, c) - d["points"]) for d, s in counted)
    best = min(grid, key=total_cost)
    cv = {"rally_seconds": 0.0, "missing_s": 0.0, "pause_kept_s": 0.0, "rallies": 0, "detected": 0, "found": 0}
    for d, rows, s, tr in folds:
        _, r, n = cost(rows, s, tr, d, best)
        cv["rally_seconds"] += r["rally_seconds"]
        cv["missing_s"] += r["rally_seconds_missing"]
        cv["pause_kept_s"] += r["pause_seconds_kept"]
        cv["rallies"] += r["rallies"]
        cv["found"] += r["found"]
        cv["detected"] += n
    cv = {k: round(v, 1) if isinstance(v, float) else v for k, v in cv.items()}

    w = w_all
    th, g, ml, pre, post = best
    counts = [{"video": d["video"].name, "points": d["points"], "detected": n_rallies(d, s, best)} for d, s in counted]
    det = {"kind": "ttcut-pose-logreg", "version": 1, "features": names, "weights": [round(float(v), 5) for v in w],
           "threshold": th, "params": {"max_gap": g, "min_len": ml, "pre": pre, "post": post},
           "zones": zones, "trained_on": [d["video"].name for d in labelled],
           "labelled_rallies": sum(len(d["truth"]) for d in labelled), "cross_validation": cv, "counts": counts,
           "created": datetime.now().isoformat(timespec="seconds")}
    out.write_text(json.dumps(det, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{out}: trained on {len(labelled)} labelled video(s) with {det['labelled_rallies']} rallies"
          + (f", smoothing also checked on {len(counted)} set score(s)" if counted else ""))
    print(f"  threshold {th}, max_gap {g}, min_len {ml}, pre {pre}, post {post}")
    print(f"  cross-validation (fitted on one half, measured on the other): {cv['found']}/{cv['rallies']} rallies "
          f"found, {cv['detected']} detected, {cv['missing_s']}s of {cv['rally_seconds']}s missing, "
          f"{cv['pause_kept_s']}s pause kept")
    for c in counts:
        print(f"  {c['video']}: {c['detected']} rallies detected, {c['points']} points")
    return det


# --------------------------------------------------------------------------
# segments (state machine / smoothing)
# --------------------------------------------------------------------------

@dataclass
class Params:
    step: float = 0.5        # spacing of the analysed keyframes
    max_gap: float = 2.5     # merge active phases closer than this
    min_len: float = 1.5     # drop phases shorter than this (false alarm)
    pre: float = 0.5         # padding before a rally (measured against a hand-made edit)
    post: float = 2.0        # padding after a rally: the hand-made edit lets rallies end later
    set_gap: float = 40.0    # a pause longer than this starts a new set
    min_set_rallies: int = 11  # a complete set has at least 11 points
    detector: str | None = None  # learned detector file instead of the rule in the CSV


def rally_phases(rows: list[dict], p: Params) -> list[tuple[float, float]]:
    """Detected rallies without padding: merged and filtered active phases."""
    raw = []
    start = None
    for r in rows:
        if r["active"] and start is None:
            start = r["t"]
        elif not r["active"] and start is not None:
            raw.append([start, r["t"]])
            start = None
    if start is not None:
        raw.append([start, rows[-1]["t"] + p.step])

    merged = []
    for s, e in raw:
        if merged and s - merged[-1][1] < p.max_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged if e - s >= p.min_len]


def build_segments(rows: list[dict], keyframes: list[float], duration: float, p: Params,
                   phases: list[tuple[float, float]] | None = None) -> list[tuple[float, float]]:
    """Rallies with padding, snapped to keyframes; these are cut."""
    out = []
    for s, e in (rally_phases(rows, p) if phases is None else phases):
        s = snap_down(max(0.0, s - p.pre), keyframes)
        e = snap_up(min(duration, e + p.post), keyframes, duration)
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def starts_by_hand(rallies: list[tuple[float, float]], breaks: dict[float, bool], late: float = 0.0) -> dict[int, bool]:
    """{number of a rally: a set begins with it, or certainly not}. A time set
    by hand means the rally there; if that is gone, the next one."""
    out = {}
    for t, on in sorted(breaks.items()):
        i = next((i for i, r in enumerate(rallies) if r[1] + late > t), None)
        if i is not None:
            out[i] = on
    return out


def split_sets(segs: list[tuple[float, float]], set_gap: float, breaks: dict[float, bool] | None = None) -> list[list[tuple[float, float]]]:
    """Group segments into sets: a pause longer than set_gap starts a new one,
    unless breaks (set by hand, see starts_by_hand) say otherwise."""
    sets: list[list[tuple[float, float]]] = []
    said = starts_by_hand(segs, breaks or {})
    for i, seg in enumerate(segs):
        if not sets or said.get(i, seg[0] - sets[-1][-1][1] > set_gap):
            sets.append([])
        sets[-1].append(seg)
    return sets


def snap_down(t: float, keyframes: list[float]) -> float:
    cand = [k for k in keyframes if k <= t + 1e-6]
    return cand[-1] if cand else 0.0


def snap_up(t: float, keyframes: list[float], duration: float) -> float:
    cand = [k for k in keyframes if k >= t - 1e-6]
    return cand[0] if cand else duration


# --------------------------------------------------------------------------
# cut
# --------------------------------------------------------------------------

def media_duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", str(path)], check=True, capture_output=True, text=True).stdout
    return float(out.strip())


AUDIO_MIX = {"mono": "0.5*c0+0.5*c1", "left": "c0", "right": "c1"}
DENOISE = {"light": 4, "strong": 12}                     # noise reduction in dB
HUM = ["highpass=f=80"] * 2                              # 24 dB per octave: ventilation and motors hum at 40 to 50 Hz
VOLUME = {"low": -24, "medium": -20, "high": -16}        # loudness in LUFS


@dataclass
class Sound:
    """What to do with the sound; with the defaults it is copied."""
    mix: str = "keep"            # keep, mono, left, right
    denoise: str = "keep"        # keep or a key of DENOISE
    volume: str = "keep"         # keep or a key of VOLUME
    hum: bool = False            # take away the hum


def loudness(pcm: bytes, af: str) -> float:
    """Loudness (LUFS) of 48 kHz stereo float samples after a filter chain."""
    err = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-f", "f32le", "-ar", "48000", "-ac", "2", "-i", "pipe:0",
                          "-af", f"{af},ebur128=framelog=quiet", "-f", "null", "-"], input=pcm,
                         capture_output=True).stderr.decode(errors="replace")
    found = re.findall(r"I:\s+(-?[\d.]+|-?inf|nan) LUFS", err)
    try:
        return max(-70.0, float(found[-1]))
    except (IndexError, ValueError):
        raise RuntimeError(f"Lautstärke nicht messbar: {err[-300:]}") from None


def audio_args(sound: Sound, clips: list[Path], speed: dict | None = None) -> list[str]:
    """Audio codec and filters for joining the clips. Noise and loudness are
    measured in some of the clips first. speed gets how fast the sound is
    worked out, for the log."""
    if sound == Sound():
        return ["-c:a", "copy"]
    import numpy as np
    channels = {audio_channels(c) for c in clips[:1] + clips[-1:]}
    if not channels <= {1, 2}:
        print("Ton: weder Mono noch Stereo, bleibt unverändert", file=sys.stderr)
        return ["-c:a", "copy"]
    some = b"".join(subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(c), "-map", "0:a:0", "-f", "f32le",
                                    "-ar", "48000", "-ac", "2", "-"], capture_output=True).stdout
                    for c in clips[::max(1, len(clips) // 12)])
    x = np.frombuffer(some, np.float32).reshape(-1, 2)

    def noise(v) -> float:                       # level of the quietest tenth, in pieces of 10 ms
        e = np.sqrt((v[:len(v) // 480 * 480].reshape(-1, 480) ** 2).mean(1))
        return float(20 * np.log10(max(1e-6, np.percentile(e, 10))))
    dual = {k: f"pan=stereo|c0={m}|c1={m}" for k, m in AUDIO_MIX.items()}
    left, right = loudness(some, dual["left"]), loudness(some, dual["right"])
    mix = sound.mix if channels == {2} else "keep"
    chain, late = [dual[mix]] if mix != "keep" else [], 240       # samples the filters come late (limiter)
    if sound.hum:
        chain += HUM
    if sound.denoise != "keep":
        v = {"mono": x.mean(1), "left": x[:, 0], "right": x[:, 1],
             "keep": x[:, 0] if left >= right else x[:, 1]}[mix]
        # afftdn wants the noise between -80 and -20 dB: bring it to -50 first
        chain += [*([] if sound.hum else HUM[:1]), f"volume={-50 - noise(v):.1f}dB",
                  f"afftdn=nr={DENOISE[sound.denoise]}:nf=-45"]
        late += 1200
    before = loudness(some, "anull")
    target = VOLUME.get(sound.volume, before)
    gain = target - loudness(some, ",".join(chain) or "anull")
    if before <= -70:                            # silence
        return ["-c:a", "copy"]
    text = {"keep": "Kanäle unverändert", "mono": "beide Kanäle gemischt", "left": "nur linker Kanal",
            "right": "nur rechter Kanal"}[mix]
    print(f"Ton: links {left:.0f} LUFS, rechts {right:.0f} LUFS; {text}"
          + (", Brummen entfernt" if sound.hum else "")
          + {"light": ", Rauschen leicht gemindert", "strong": ", Rauschen stark gemindert"}.get(sound.denoise, "")
          + f"; Lautstärke {before:.0f} -> {target:.0f} LUFS",
          file=sys.stderr)
    REP.event("audio", **asdict(sound), left=left, right=right, before=before, target=target, gain_db=round(gain, 1))
    # aresample: the clips do not end exactly with an audio frame, without it sound and picture drift apart
    args = ["-af", ",".join(["aresample=48000:async=1000", *chain, f"volume={gain:.1f}dB",
                             "alimiter=limit=0.89:level=disabled", f"atrim=start_sample={late}", "asetpts=PTS-STARTPTS"]),
            "-c:a", "aac", "-b:a", "256k"]
    if speed is not None:                        # how long would the sound alone take? 30 s are enough to know
        bit = some[:30 * 48000 * 8]
        t0 = time.time()
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", "48000", "-ac", "2", "-i", "pipe:0",
                        *args, "-f", "null", "-"], input=bit, capture_output=True)
        speed["sound_realtime"] = round(len(bit) / 384000 / max(0.01, time.time() - t0), 1)
    return args


def audio_channels(path: Path) -> int:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip().strip(",")
    return int(out) if out.isdigit() else 0


def chapter_metadata(chapters: list[tuple[str, float, float]]) -> str:
    """ffmetadata text with one chapter per (title, start, end) in seconds."""
    lines = [";FFMETADATA1"]
    for title, s, e in chapters:
        lines += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={round(s * 1000)}", f"END={round(e * 1000)}",
                  "title=" + title.replace("=", "\\=").replace(";", "\\;").replace("#", "\\#")]
    return "\n".join(lines) + "\n"


@dataclass
class SetPlan:
    video: Path
    segments: list[tuple[float, float]]   # padded, keyframe-snapped: what is cut
    rallies: list[tuple[float, float]]    # detected rallies without padding


@dataclass
class Clip:
    video: Path
    start: float        # in the source video
    end: float
    out_start: float    # in the joined output
    out_end: float


def plan_video(video: Path, csv_path: Path, p: Params, single_set: bool = False,
               reviewed: list[tuple[float, float]] | None = None) -> list[SetPlan]:
    """The sets of one video. single_set: the whole video is one set (long
    pauses inside, e.g. the change of ends at 5 points in the deciding set,
    do not split it). Starts of sets set by hand count in any case. reviewed: rallies corrected by hand, cut as they are
    (only snapped outwards to keyframes)."""
    _, _, dur = probe_video(video)
    if reviewed is not None:
        rows, rallies, p = [], reviewed, replace(p, pre=0.0, post=0.0)
    else:
        rows = read_csv(csv_path, load_detector(p.detector))
        rallies = rally_phases(rows, p)
    from points import read_breaks
    said = starts_by_hand(rallies, read_breaks(video), p.post)
    keyframes, gap = keyframe_times(video), float("inf") if single_set else p.set_gap
    plans, cuts = [], [0, *(i for i, on in said.items() if on and i), len(rallies)]
    for a, b in zip(cuts, cuts[1:]):             # what lies between starts set by hand never shares a segment
        segs = build_segments(rows, keyframes, dur, p, rallies[a:b])
        if plans and segs:
            end = plans[-1].segments[-1][1]
            segs = [(max(s, end), e) for s, e in segs if e > end]
            if not segs:                         # all within one keyframe step of the set before
                plans[-1].rallies.extend(rallies[a:b])
                continue
        joined = {(s + e) / 2: False for s, e in segs if any(not on and s <= rallies[i][0] < e for i, on in said.items())}
        sets = split_sets(segs, gap, joined)
        for k, st in enumerate(sets):
            inside = [r for r in rallies[a:b] if (k == 0 or st[0][0] <= r[0]) and (st is sets[-1] or r[0] < st[-1][1])]
            plans.append(SetPlan(video, st, inside))
    return plans


# --------------------------------------------------------------------------
# review by hand ("Schnitt pruefen"), training samples, improving the detector
# --------------------------------------------------------------------------

REVIEW_MARK = "# aus 'Schnitt pruefen'"


def review_path(video: Path) -> Path:
    return video.with_suffix(".ttcut.review.json")


def read_review(video: Path) -> dict | None:
    """{"rallies": [(start, end, let), ...], "done": bool} or None. let: a let
    serve (Netzangabe), left out of the cut but a rally for learning."""
    try:
        d = json.loads(review_path(video).read_text(encoding="utf-8"))
        return {"rallies": sorted((float(r[0]), float(r[1]), len(r) > 2 and bool(r[2])) for r in d["rallies"]), "done": bool(d["done"])}
    except FileNotFoundError:
        return None
    except (ValueError, KeyError, TypeError) as e:
        sys.exit(f"{review_path(video)} is damaged ({e}); delete it to start the review again")


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def padded_phases(phases: list[tuple[float, float]], p: Params, dur: float) -> list[tuple[float, float]]:
    """Rallies with padding as they are cut, but kept apart where the padding overlaps."""
    out = []
    for i, (s, e) in enumerate(phases):
        s = max(0.0, s - p.pre, out[-1][1] if out else 0.0)
        e = min(dur, e + p.post)
        if i + 1 < len(phases):
            e = min(e, max(phases[i][1], phases[i + 1][0] - p.pre))
        out.append((round(s, 2), round(e, 2)))
    return out


def doubtful(rows: list[dict], phases: list[tuple[float, float]], threshold: float) -> list[dict]:
    """Places worth a look: short or weak rallies, and pauses in which the
    detector was close to seeing a rally."""
    out = []
    for s, e in phases:
        sc = [r["score"] for r in rows if s <= r["t"] <= e]
        if e - s < 2.5 or (sc and sum(sc) / len(sc) < threshold + 0.1):
            out.append({"t": s, "why": "unsicherer Ballwechsel"})
    run: list[dict] = []
    for r in [*rows, {"t": float("inf"), "score": 0.0}]:
        if r["score"] > threshold - 0.2 and not any(s - 1 <= r["t"] <= e + 1 for s, e in phases):
            run.append(r)
        else:
            if len(run) >= 3:
                out.append({"t": run[0]["t"], "why": "vielleicht fehlt hier ein Ballwechsel"})
            run = []
    return sorted(out, key=lambda d: d["t"])


def sample_path(folder: Path, video: Path) -> Path:
    safe = re.sub(r"[^\w.-]+", "_", f"{video.resolve().parent.name}_{video.stem}")
    return folder / f"{safe}.json"


@lru_cache(maxsize=None)
def _keyframes_cached(video: Path) -> list[float]:
    return keyframe_times(video)


def write_sample(folder: Path, video: Path, truth: list[tuple[float, float]], zones: dict,
                 match: str | None = None) -> Path:
    """Everything learning needs from one corrected video (poses, not
    pictures), so it still works when the video is moved or deleted."""
    csv_path = video.with_suffix(".ttcut.csv")
    folder.mkdir(parents=True, exist_ok=True)
    out = sample_path(folder, video) if match is None else folder / f"{match}_{video.stem}.json"
    write_atomic(out, json.dumps({
        "kind": "ttcut-sample", "version": 1, "video": video.name,
        "match": match or video.resolve().parent.name, "zones": zones, "truth": truth,
        "keyframes": _keyframes_cached(video), "duration": probe_video(video)[2],
        "rule": [r["active"] for r in read_csv(csv_path)],
        "frames": json.loads(poses_path(csv_path).read_text())["frames"]}, separators=(",", ":"), ensure_ascii=False))
    return out


def review(videos: list[Path], p: Params, zones: dict, training: Path, expected: list[tuple[int, int]],
           hwaccel: str, open_browser: bool = True, port: int = 0, names=("oben", "unten"),
           find_board: bool = False, need_board: bool = False, guess: dict | None = None,
           encoder: str = "libx264", colors=("#41ee15", "#2e22d3"), auto_colors: bool = False) -> str:
    """Correct the detected rallies in the browser. Every change is stored in
    <video>.ttcut.review.json; videos marked as checked also get labels
    (<video>.truth.csv) and a training sample. Returns 'cut' or 'close'."""
    from review import serve
    det = load_detector(p.detector)
    points = [a + b for a, b in expected] if len(expected) == len(videos) else [None] * len(videos)
    items = []
    for v, pts in zip(videos, points):
        rows = read_csv(need_csv(v, None), det)
        th = det["threshold"] if det else 0.5
        for r in rows:
            r.setdefault("score", float(r["active"]))
        w, h, dur = probe_video(v)
        small = min(1920, w)                             # size of the copy made for the browser
        phases = rally_phases(rows, p)
        found = padded_phases(phases, p, dur)
        old, labels = read_review(v), v.with_suffix(".truth.csv")
        rallies = old["rallies"] if old else read_labels(labels) if labels.exists() else found
        items.append({"path": v, "name": v.name, "duration": dur, "detected": found, "rallies": rallies,
                      "done": bool(old and old["done"]), "points": pts, "threshold": th,
                      "names": list(names), "colors": list(colors), "need_board": need_board, "size": (small, 2 * round(h * small / w / 2)),
                      "results": [expected[videos.index(v)]] if len(expected) == len(videos) else expected,
                      "one_set": len(expected) == len(videos),
                      "scores": [[round(r["t"], 2), round(r["score"], 3)] for r in rows],
                      "doubtful": doubtful(rows, phases, th) if det else []})

    # Finding the keyframes reads the whole video file: samples are written in the background.
    checked: dict[int, list[tuple]] = {}
    pool = ThreadPoolExecutor(max_workers=1)

    def sample(i: int, rallies: list[tuple]) -> None:
        if checked.get(i) != rallies:
            return                                       # corrected again in the meantime
        try:
            out = write_sample(training, videos[i], [(s, e) for s, e, _ in rallies], zones)
            if i not in checked:
                out.unlink(missing_ok=True)
        except Exception as e:  # noqa: BLE001 - the review itself is saved
            print(f"{videos[i].name}: training sample not written: {e}", file=sys.stderr)

    def save(i: int, rallies: list[tuple[float, float, bool]], done: bool) -> None:
        v, labels = videos[i], videos[i].with_suffix(".truth.csv")
        write_atomic(review_path(v), json.dumps({"rallies": rallies, "done": done}))
        ours = labels.exists() and labels.read_text(encoding="utf-8", errors="replace").startswith(REVIEW_MARK)
        if done:
            if labels.exists() and not ours:             # e.g. from a hand-made edit: keep a copy
                backup = labels.with_name(labels.name + ".bak")
                if not backup.exists():
                    shutil.copy2(labels, backup)
            write_atomic(labels, REVIEW_MARK + "\n" + "".join(
                f"{s:.2f},{e:.2f}{'  # Netzangabe' if let else ''}\n" for s, e, let in rallies))
            checked[i] = rallies
            pool.submit(sample, i, rallies)
        else:                                            # no longer checked: do not learn from it
            checked.pop(i, None)
            if ours:
                backup = labels.with_name(labels.name + ".bak")
                if backup.exists():
                    os.replace(backup, labels)
                else:
                    labels.unlink()
            sample_path(training, v).unlink(missing_ok=True)

    try:
        solve = follow = None
        if guess and guess.get("ball"):
            def follow(state: dict[Path, list[tuple]], leave: bool = False, **kw) -> int:
                import ball
                played = {v: [r for r in rs if not (len(r) > 2 and r[2])] for v, rs in state.items()}      # without lets
                return ball.leave(played) or 0 if leave else ball.follow(played, hwaccel, **kw)
        if guess:
            seen: dict = {}                              # jersey colours, looked for once

            def solve(state: list[list[tuple]]) -> dict:
                """The score for the rallies as they are on the page."""
                import points
                played = [[(r[0], r[1]) for r in rs if not (len(r) > 2 and r[2])] for rs in state]    # without lets
                parts = [points.Part(v, st, True) for v, rs in zip(videos, played)
                         for st in split_sets(rs, float("inf") if len(expected) == len(videos) else p.set_gap, points.read_breaks(v)) if st]
                g = points.guess(parts, p, zones, guess["best_of"], expected, guess["first_server"],
                                 one_set_per_video=len(expected) == len(videos), names=names, log=lambda t: None,
                                 **points.by_hand(videos))
                if auto_colors and g["sets"] and g["sets"][0]["x_top"] is not None:
                    who = g["sets"][0]["x_top"]
                    if who not in seen:
                        seen[who] = jerseys(g, p, zones)
                    g["colors"] = [seen[who]["top"], seen[who]["bottom"]] if seen[who] else None
                return g
        return serve(items, save, hwaccel_args(hwaccel), open_browser, port, find_board, solve, encoder, follow)
    finally:
        pool.shutdown()


IMPROVE_TOLERANCE = 0.5     # s, one keyframe step


def improve(training: Path, detector: Path | None, zones: dict, out: Path, miss_weight: float = 2.0) -> bool:
    """Fit a detector on all training samples of this camera position. It is
    only written if it beats the current detector (or the rule) on videos
    neither of them was trained on: every video is scored by a model fitted
    on the others, with the smoothing picked on the others too. The current
    detector also competes with only its padding adjusted to the corrections.
    Missing play counts miss_weight times as much as pause kept; deviations up
    to IMPROVE_TOLERANCE do not count, because corrections start from the
    current detector's proposal and small differences are left as they are."""
    import numpy as np
    old = load_detector(detector)
    zones = old["zones"] if old else zones
    data = []
    # the shipped basis samples first: an own sample of the same video replaces them below
    for f in sorted(training.glob("*.json"), key=lambda f: (not f.name.startswith("basis_"), f.name)):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("kind") != "ttcut-sample" or not d["truth"]:
            continue
        if d["zones"]["sides"] != zones["sides"]:
            print(f"  {f.name}: other zones (camera position), not used")
            continue
        data = [o for o in data if (o["video"], o["duration"]) != (d["video"], d["duration"])] + [d]
    if len(data) < 2:
        sys.exit(f"{len(data)} geprüfte(s) Video(s) mit diesen Zonen in {training}: zum Verbessern sind mindestens 2 nötig")
    new = [d for d in data if not old or d["video"] not in old["trained_on"]]
    if not new:
        sys.exit("Keine neuen geprüften Videos: das Modell kennt schon alle. Erst weitere Videos prüfen.")

    names = [f"{side}_{f}" for side in zones["sides"] for f in POSE_FEATURES]
    for d in data:
        d["rows"] = pose_rows(d["frames"], zones)
        d["x"] = feature_matrix(d["rows"], names)
        d["truth"] = [tuple(iv) for iv in d["truth"]]
        d["y"] = np.array([any(s <= r["t"] <= e for s, e in d["truth"]) for r in d["rows"]], float)

    def fit(ds):
        return fit_logreg(np.vstack([d["x"] for d in ds]), np.concatenate([d["y"] for d in ds]))

    def measure(d, active, p):
        rows = [{"t": r["t"], "active": int(a)} for r, a in zip(d["rows"], active)]
        ph = rally_phases(rows, p)
        segs = build_segments(rows, d["keyframes"], d["duration"], p, ph)
        r = evaluate(d["truth"], segs)
        core, wide = [], []
        for s, e in d["truth"]:
            t = min(IMPROVE_TOLERANCE, (e - s) / 2)
            core.append((s + t, e - t))
            s, e = s - IMPROVE_TOLERANCE, e + IMPROVE_TOLERANCE
            if wide and s <= wide[-1][1]:
                s, e = wide.pop()[0], e
            wide.append((s, e))
        r["rally_seconds_missing"] = sum(e - s - covered((s, e), segs) for s, e in core)
        r["pause_seconds_kept"] = sum(e - s - covered((s, e), wide) for s, e in segs)
        r["cost"] = (miss_weight * r["rally_seconds_missing"] + r["pause_seconds_kept"]
                     + 5 * abs(len(ph) - len(d["truth"])))
        return r

    grid = [(th, Params(max_gap=g, min_len=ml, pre=pre, post=post)) for th in (0.3, 0.4, 0.5, 0.6, 0.7)
            for g in (1.0, 1.5, 2.0, 2.5) for ml in (1.0, 1.5, 2.0, 3.0)
            for pre, post in ((0, 0), (0.5, 0.5), (0, 1), (0.5, 1), (1, 1), (0.5, 1.5), (0.5, 2))]

    def held_out(same_group):
        """Per video the result of a model that saw no video of its group."""
        for d in data:
            rest = [o for o in data if not same_group(o, d)]
            s = 1 / (1 + np.exp(-d["x"] @ fit(rest)))
            d["costs"] = [measure(d, s > th, p) for th, p in grid]
        res = {}
        for d in data:
            rest = [o for o in data if not same_group(o, d)]
            k = min(range(len(grid)), key=lambda k: sum(o["costs"][k]["cost"] for o in rest))
            res[id(d)] = d["costs"][k]
        return res

    def total(rs):
        rs = list(rs)
        return {"cost": sum(r["cost"] for r in rs), "rallies": sum(r["rallies"] for r in rs),
                "found": sum(r["found"] for r in rs), "missing_s": round(sum(r["rally_seconds_missing"] for r in rs), 1),
                "rally_s": round(sum(r["rally_seconds"] for r in rs), 1),
                "pause_kept_s": round(sum(r["pause_seconds_kept"] for r in rs), 1)}

    def show(label, t):
        print(f"  {label}: {t['found']}/{t['rallies']} Ballwechsel gefunden, {t['missing_s']} von {t['rally_s']} s "
              f"Spielzeit fehlen, {t['pause_kept_s']} s Pause zu viel")

    print(f"{len(data)} geprüfte Videos, {sum(len(d['truth']) for d in data)} Ballwechsel, davon neu: "
          + ", ".join(d["video"] for d in new))
    matches = {d["match"] for d in data}
    if len(matches) > 1:
        show(f"zur Einordnung, je Spiel ohne dieses Spiel gelernt ({len(matches)} Spiele)",
             total(held_out(lambda a, b: a["match"] == b["match"]).values()))
    res = held_out(lambda a, b: a is b)          # last: d["costs"] is used for the final choice
    t_pad = p_pad = None
    if old:
        p_old = Params(**old["params"])
        pads = [replace(p_old, pre=pre, post=post) for pre in (0, 0.5, 1) for post in (0, 0.5, 1, 1.5, 2)]
        base = {}
        for d in data:
            s = 1 / (1 + np.exp(-feature_matrix(d["rows"], old["features"]) @ np.array(old["weights"])))
            base[id(d)] = measure(d, s > old["threshold"], p_old)
            d["pads"] = [measure(d, s > old["threshold"], p) for p in pads]

        def best_pad(ds):
            return min(range(len(pads)), key=lambda k: sum(d["pads"][k]["cost"] for d in ds))
        t_pad = total(d["pads"][best_pad([o for o in data if o is not d])] for d in new)
        p_pad = pads[best_pad(data)]
    else:
        base = {id(d): measure(d, d["rule"], Params()) for d in new}
    t_old, t_new = total(base[id(d)] for d in new), total(res[id(d)] for d in new)
    print("Vergleich auf den neuen Videos, jedes von einem Modell bewertet, das es nicht kennt "
          f"(Abweichungen bis {IMPROVE_TOLERANCE} s zählen nicht):")
    show("bisher" if old else "Regel", t_old)
    if t_pad:
        show("bisher mit angepasstem Vor-/Nachlauf", t_pad)
    show("neu   ", t_new)
    padding = bool(t_pad and t_pad["cost"] < t_old["cost"] and t_pad["cost"] <= t_new["cost"])
    better = padding or t_new["cost"] < t_old["cost"]
    if padding:
        # trained_on stays: the weights have not seen the new videos
        write_atomic(out, json.dumps({
            **old, "params": {**old["params"], "pre": p_pad.pre, "post": p_pad.post},
            "compared": {"old": t_old, "padding": t_pad, "new": t_new},
            "created": datetime.now().isoformat(timespec="seconds")}, indent=1, ensure_ascii=False))
        print(f"Das bisherige Modell mit {p_pad.pre} s Vorlauf und {p_pad.post} s Nachlauf ist besser: {out}")
    elif better:
        th, p = grid[min(range(len(grid)), key=lambda k: sum(d["costs"][k]["cost"] for d in data))]
        write_atomic(out, json.dumps({
            "kind": "ttcut-pose-logreg", "version": 1, "features": names,
            "weights": [round(float(v), 5) for v in fit(data)], "threshold": th,
            "params": {"max_gap": p.max_gap, "min_len": p.min_len, "pre": p.pre, "post": p.post},
            "zones": zones, "trained_on": sorted({d["video"] for d in data} | set(old["trained_on"] if old else [])),
            "labelled_rallies": sum(len(d["truth"]) for d in data),
            "cross_validation": total(res.values()), "compared": {"old": t_old, "new": t_new},
            "created": datetime.now().isoformat(timespec="seconds")}, indent=1, ensure_ascii=False))
        print(f"Das neue Modell ist besser: {out}")
    else:
        print("Das neue Modell ist nicht besser, das bisherige bleibt.")
    REP.event("improve", better=better, padding=padding, old=t_old, adjusted=t_pad, new=t_new, detector=str(out) if better else None)
    return better


def encoder_args(encoder: str, on_gpu: bool = False) -> list[str]:
    presets = {
        "libx264": ["-preset", "veryfast", "-crf", "20"],
        "libx265": ["-preset", "fast", "-crf", "22"],
        "h264_nvenc": ["-preset", "p3", "-tune", "hq", "-multipass", "disabled", "-rc", "vbr", "-cq", "21", "-b:v", "0"],
        "hevc_nvenc": ["-preset", "p3", "-tune", "hq", "-multipass", "disabled", "-rc", "vbr", "-cq", "23", "-b:v", "0"],
    }
    return ["-c:v", encoder, *presets.get(encoder, []), *([] if on_gpu else ["-pix_fmt", "yuv420p"])]


BOARD_INPUT = ["-f", "concat", "-safe", "0", "-i", "scoreboard.txt"]


def grade_filter(saturation: float, contrast: float, warmth: float = 0, tint: float = 0) -> str:
    """ffmpeg filter for white balance, more colour and contrast, all in percent.
    The same sum as graded() in gui.py. Contrast spreads around the middle grey
    and takes the colours along, as it would in RGB. White balance comes first
    and adds colour in proportion to the brightness, so black stays black:
    warmth means more red and less blue, tint more of both (less green)."""
    balance = ""
    if warmth or tint:
        # share of the brightness -> Cr and Cb (BT.709), in steps of the whole range as colorcorrect counts
        r = (tint + warmth) / 100 / 1.5748 * 224 / 255
        b = (tint - warmth) / 100 / 1.8556 * 224 / 255
        # it goes from the "low" value at Y = 0 to the "high" one at 255; the video has black at 16, white at 235
        low, high = -16 / 219, 239 / 219
        balance = f"colorcorrect=rl={r * low:.5f}:bl={b * low:.5f}:rh={r * high:.5f}:bh={b * high:.5f},"
    k = 1 + contrast / 100
    c = k * (1 + saturation / 100)
    uv = f"'clip((val-128)*{c:.4f}+128,16,240)'"
    return f"scale=out_range=tv,format=yuv420p,{balance}lutyuv=y='clip((val-125.5)*{k:.4f}+125.5,16,235)':u={uv}:v={uv}"


def burn_args(joined: str, layers: list[tuple[list[str], int, int]], encoder: str, hwaccel: str,
              gpu: bool, grade: str = "") -> list[str]:
    """ffmpeg inputs, filter and encoder to draw pictures into the video.
    layers: input arguments and position (x, y) of each picture. gpu: the
    frames never leave the graphics card (NVDEC, overlay_cuda, NVENC),
    otherwise every frame is copied to the CPU for the overlay. grade: filter
    for the video below the pictures; only the CPU can do that, so with gpu
    the frames make a detour."""
    graph = []
    if gpu:
        graph = ["[0:v]scale_cuda=format=yuv420p" + (f",hwdownload,format=yuv420p,{grade},hwupload_cuda" if grade else "") + "[v0]"]
    elif grade:
        graph = [f"[0:v]{grade}[v0]"]
    last = "v0" if graph else "0:v"
    for i, (_, x, y) in enumerate(layers, 1):
        graph.append(f"[{i}:v]scale=out_color_matrix=bt709:out_range=tv,format=yuva420p"
                     + (",hwupload_cuda" if gpu else "") + f"[p{i}]")
        graph.append(f"[{last}][p{i}]overlay{'_cuda' if gpu else ''}=x={x}:y={y}:eof_action=repeat[v{i}]")
        last = f"v{i}"
    source = ["-init_hw_device", "cuda=gpu", "-filter_hw_device", "gpu", "-hwaccel", "cuda", "-hwaccel_device", "gpu",
              "-hwaccel_output_format", "cuda", "-extra_hw_frames", "8"] if gpu else hwaccel_args(hwaccel)
    return [*source, "-i", joined, *(a for inp, _, _ in layers for a in inp), "-filter_complex", ";".join(graph),
            "-map", f"[{last}]", *encoder_args(encoder, on_gpu=gpu)]


def gpu_works(args: list[str], cwd: Path) -> bool:
    """Try one second: depends on the card, the driver, ffmpeg and the video."""
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", *args, "-t", "1", "-f", "null", "-"], cwd=cwd,
                           capture_output=True, text=True, errors="replace", timeout=60)
        err = r.stderr.strip()[-600:] if r.returncode else ""
    except (OSError, subprocess.SubprocessError) as e:
        err = str(e)
    if err:
        print(f"Einbrennen ganz auf der Grafikkarte geht hier nicht, nehme den langsameren Weg ({err})",
              file=sys.stderr)
    REP.event("burn_gpu", ok=not err, error=err)
    return not err


def leftovers(folder: Path) -> list[tuple[Path, int]]:
    """Temporary folders of runs that were killed, with their size."""
    out = []
    for d in folder.glob("ttcut-*"):
        try:
            if d.is_dir() and ((d / "list.txt").exists() or any(d.glob("*_0000.mp4"))):
                out.append((d, sum(f.stat().st_size for f in d.iterdir() if f.is_file())))
        except OSError:
            continue
    return out


def expected_bytes(plans: list[SetPlan]) -> float:
    return sum(sum(e - s for s, e in pl.segments) / max(1.0, probe_video(pl.video)[2]) * pl.video.stat().st_size
               for pl in plans)


def check_space(plans: list[SetPlan], folder: Path) -> None:
    """Stop before cutting when the disk cannot hold the clips and the joined
    (or burnt-in) video at the same time."""
    need = 2.05 * expected_bytes(plans)
    free = shutil.disk_usage(folder).free
    REP.event("space", need_gb=round(need / 1e9, 1), free_gb=round(free / 1e9, 1))
    old = [(d, n) for d, n in leftovers(folder) if n]
    hint = "".join(f"\n  {d}  ({n / 1e9:.1f} GB)" for d, n in old)
    if hint:
        hint = "\nÜbrig von abgebrochenen Läufen, kann gelöscht werden, wenn gerade kein anderer Schnitt läuft:" + hint
    if free < need:
        sys.exit(f"Zu wenig Platz in {folder}: gebraucht werden etwa {need / 1e9:.0f} GB, frei sind {free / 1e9:.0f} GB." + hint)
    if hint:
        print(hint.strip(), file=sys.stderr)


def cut(plans: list[SetPlan], output: Path, keep_clips: bool, overlay=None, title: str | None = None,
        sound: Sound = Sound()) -> None:
    """Cut the segments of all sets (numbered across all videos, each one a
    chapter) and join them with stream copy. With overlay (a callable getting
    the clip list, the joined file and the temp dir) the joined video is
    re-encoded with the scoreboard and/or logo burnt in."""
    check_space(plans, output.resolve().parent)
    tmp = Path(tempfile.mkdtemp(prefix="ttcut-", dir=output.resolve().parent))
    if not keep_clips:
        REP.event("tempdir", path=str(tmp))      # the GUI removes it when it kills this process
    clips: list[Path] = []
    clip_map: list[Clip] = []
    chapters = []
    pos = 0.0
    try:
        n_clips = sum(len(pl.segments) for pl in plans)
        size = expected_bytes(plans)
        todo = [(n, plan, s, e) for n, plan in enumerate(plans, 1) for s, e in plan.segments]
        per_file: dict[str, dict] = {}
        with Step("Schneiden") as step, Watch("cut", size, lambda: tmp.glob("*_????.mp4")) as watch:
            for i, (n, plan, s, e) in enumerate(todo):
                if i == 0 or todo[i - 1][0] != n:
                    set_start = pos
                clip = tmp / f"{plan.video.stem}_{len(clips):04d}.mp4"
                t0 = time.time()
                run_ffmpeg(["ffmpeg", "-v", "error", "-y", "-ss", f"{s:.3f}", "-to", f"{e:.3f}",
                            "-i", str(plan.video), "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy",
                            "-avoid_negative_ts", "make_zero", "-write_tmcd", "0", str(clip)])
                clips.append(clip)
                watch.info = {"done": len(clips), "total": n_clips}
                print(f"\rcutting clip {len(clips)}/{n_clips}", end="", file=sys.stderr)
                d = media_duration(clip)
                clip_map.append(Clip(plan.video, s, e, pos, pos + d))
                pos += d
                part = per_file.setdefault(str(plan.video), {"name": plan.video.name, "seconds": 0.0, "bytes": 0})
                part["seconds"] += time.time() - t0
                part["bytes"] += clip.stat().st_size
                step.info.update(bytes=sum(x["bytes"] for x in per_file.values()), media_s=round(pos, 1),
                                 parts=list(per_file.values()), note=f"{len(clips)} Clips")
                if i + 1 == len(todo) or todo[i + 1][0] != n:
                    chapters.append((f"Satz {n}", set_start, pos))
        print(file=sys.stderr)
        if not clips:
            sys.exit("no rally segments found, nothing to cut")
        lst = tmp / "list.txt"
        lst.write_text("".join(f"file '{c.name}'\n" for c in clips))
        meta = tmp / "chapters.txt"
        meta.write_text(chapter_metadata(chapters), encoding="utf-8")
        joined = tmp / "joined.mp4" if overlay else output.resolve()
        REP.event("chapters", chapters=[{"title": t, "start": round(a, 3), "end": round(b, 3)}
                                        for t, a, b in chapters])
        speed: dict = {}
        with Step("Ton messen") as step:
            audio = audio_args(sound, clips, speed)
            step.info["note"] = "Ton wird kopiert" if "copy" in audio else "Ton wird neu berechnet"
        # faststart writes the whole file once more: not needed for a temporary one
        size = sum(c.stat().st_size for c in clips)
        with Step("Zusammenfügen", bytes=size, media_s=round(pos, 1), **speed) as step, \
                Watch("join", size, lambda: [joined]):
            if speed:
                step.info["sound_s"] = round(pos / speed["sound_realtime"], 1)
            step.info["cpu_s"] = run_ffmpeg(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                        "-f", "ffmetadata", "-i", meta.name, "-map", "0:v", "-map", "0:a?", "-map_chapters", "1",
                        *(["-metadata", f"title={title}"] if title else []),
                        "-c:v", "copy", *audio, *([] if overlay else ["-movflags", "+faststart"]), str(joined)], cwd=tmp)
        if overlay:
            if not keep_clips:                   # already in joined.mp4: make room for the result
                for c in clips:
                    c.unlink(missing_ok=True)
            overlay(clip_map, joined, tmp, chapters)
    except (subprocess.CalledProcessError, OSError) as e:
        code = getattr(e, "returncode", None) or -(e.errno or 0)
        if code in (-28, 228, 2 ** 32 - 28):     # ENOSPC as ffmpeg returns it on Linux and Windows
            sys.exit(f"Die Festplatte ist voll ({output.resolve().parent}). Die Zwischendateien werden jetzt gelöscht.")
        raise
    finally:
        if keep_clips:
            print(f"clips kept in {tmp}", file=sys.stderr)
        else:
            shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------
# scoreboard burn-in
# --------------------------------------------------------------------------

def to_output_time(clips: list[Clip], video: Path, t: float) -> float:
    """Map a time in a source video to the joined output."""
    best = None
    for c in clips:
        if c.video != video:
            continue
        if c.start <= t <= c.end:
            return c.out_start + (t - c.start)
        if c.start <= t:
            best = c.out_end
    return best if best is not None else 0.0


def scoreboard_events(plans: list[SetPlan], match, clips: list[Clip]) -> list[tuple[float, object]]:
    """(output time, score state) changes: 0:0 when a set starts, the new
    score when a rally ends."""
    from scoreboard import score_sets

    if len(plans) != len(match.sets):
        sys.exit(f"scoreboard: {len(plans)} set(s) detected but {len(match.sets)} given in the match file; "
                 f"adjust --set-gap or the match file")
    states, problems = score_sets(match)
    for pr in problems:
        print(f"scoreboard: WARNING {pr}", file=sys.stderr)
    events = []
    for n, (plan, seq, st) in enumerate(zip(plans, match.sets, states), 1):
        if len(plan.rallies) != len(seq):
            sys.exit(f"scoreboard: set {n} ({plan.video.name}): {len(plan.rallies)} rallies detected, "
                     f"{len(seq)} points in the match file; check the detection with 'segments'/'eval' "
                     f"or the points in the match file")
        events.append((to_output_time(clips, plan.video, plan.segments[0][0]), st[0]))
        for (_, end), state in zip(plan.rallies, st[1:]):
            events.append((to_output_time(clips, plan.video, end), state))
    events.sort(key=lambda e: e[0])
    out = []
    for t, state in events:
        if out and out[-1][1] == state:
            continue
        out.append((t, state))
    if out:
        out[0] = (0.0, out[0][1])
    return out


def board_left(board: dict, results) -> str | None:
    """Which player has the left number on the scoreboard in the hall: chosen
    on the review page, else the one whose set result it shows."""
    if board.get("left") in ("top", "bottom"):
        return board["left"]
    from board import side_of
    return side_of(board["final"], results)


def paired_with_board(plan: SetPlan, board: dict, left: str) -> tuple[SetPlan, str, int] | None:
    """The only set of a video as the scoreboard showed it, if not every
    point has its rally: the plan with one rally per point, the points (T/B)
    and how many rallies and points are left over. None if they do not
    belong together. A point without a rally comes together with the one
    before, a rally without a point (a let) does not count."""
    from board import split
    from points import board_fits
    fits, off, at, points = board_fits(board, plan.rallies)
    if not fits or not at or len(split(board["points"])) != 1:
        return None
    rally = {j: plan.rallies[i] for i, j in at.items()}
    seq, rallies, last, turned = "", [], plan.rallies[min(at)][0], False
    x = y = j = 0
    for p in split(board["points"])[0]:
        if x + y == p[2] + p[3]:                     # the numbers changed places in the deciding set
            turned = not turned
            continue
        a, b = (p[3], p[2]) if turned else (p[2], p[3])
        seq += "T" if (a > x) == (left == "top") else "B"
        start, last = rally.get(j, (last, last))
        rallies.append((start, last))
        x, y, j = a, b, j + 1
    return SetPlan(plan.video, plan.segments, rallies), seq, off


OLD_BOARD = "Tafel mit einer älteren Version gelesen"


def points_from_boards(plans: list[SetPlan], expected: list[tuple[int, int]]) -> tuple[list[str], list[str], dict[int, tuple]]:
    """The point sequence (T/B) of every set as read from the scoreboard in
    the hall, what is missing for it, and {number of the set:
    paired_with_board()} where only the number of rallies is another one."""
    from review import BOARD_VERSION, board_path
    seqs, problems, paired = [], [], {}
    for n, plan in enumerate(plans, 1):
        name = f"Satz {n} ({plan.video.name})"
        seqs.append("")
        try:
            board = json.loads(board_path(plan.video).read_text(encoding="utf-8"))
            if board.get("none"):
                raise FileNotFoundError
            if board.get("version") != BOARD_VERSION:
                problems.append(f"{name}: {OLD_BOARD}. Bitte „Schnitt prüfen…“ einmal öffnen, dann wird sie neu gelesen")
                continue
            pts = board["points"]
            left = board_left(board, [expected[n - 1]] if len(expected) == len(plans) else expected)
        except FileNotFoundError:
            problems.append(f"{name}: Spielstand fehlt. In „Schnitt prüfen…“ die Tafel markieren oder die Punktfolge eintragen")
            continue
        except (ValueError, KeyError, TypeError) as e:
            problems.append(f"{name}: {board_path(plan.video).name} ist beschädigt ({e}), Tafel bitte neu markieren")
            continue
        if board.get("sets", 1) > 1:             # these count in points.guess(), together with the rallies
            problems.append(f"{name}: Die Tafel zeigt {board['sets']} Sätze, sie passen nicht zu den Ballwechseln")
        elif sum(p.video == plan.video for p in plans) > 1:
            problems.append(f"{name}: Im Video sind mehrere Sätze, auf der Tafel wurde nur einer gelesen")
        elif left is None:
            problems.append(f"{name}: In „Schnitt prüfen…“ auswählen, wer links auf der Tafel steht")
        elif len(pts) != len(plan.rallies):
            problems.append(f"{name}: {len(plan.rallies)} Ballwechsel, aber {len(pts)} Punkte auf der Tafel. "
                            "Die Abweichungen stehen in „Schnitt prüfen…“ unter „Stellen zum Anschauen“")
            if found := paired_with_board(plan, board, left):
                paired[n] = found
        else:
            was = 0
            for p in pts:
                seqs[-1] += "T" if (p[2] > was) == (left == "top") else "B"
                was = p[2]
    return seqs, problems, paired


def guess_points(plans: list[SetPlan], p: Params, zones: dict, reviewed: set[Path], expected, best_of: int,
                 first_server: str | None, one_set_per_video: bool, names=("oben", "unten"), quiet: bool = False, ball: str | None = None) -> dict:
    """The score worked out from serves, changes of ends, poses and the ball
    (points.py). ball: how to decode the videos to follow the ball first, None: do not."""
    import points
    parts = [points.Part(pl.video, pl.rallies if pl.video in reviewed else
                         padded_phases(pl.rallies, p, probe_video(pl.video)[2]), pl.video in reviewed) for pl in plans]
    if ball is not None:
        follow_ball(parts, ball)
    g = points.guess(parts, p, zones, best_of, expected, first_server, one_set_per_video=one_set_per_video, names=names,
                     log=lambda t: None if quiet else print(t, file=sys.stderr), **points.by_hand({pl.video for pl in plans}))
    if not quiet:
        REP.event("guess", **g)
    return g


def follow_ball(parts: list, hwaccel: str) -> None:
    """Follow the ball in the rallies of the parts (ball.py). Never fails: without it the winners are guessed from the poses."""
    import ball
    rallies: dict[Path, list] = {}
    for q in parts:
        rallies.setdefault(q.video, []).extend(q.spans)

    def report(share: float, left: float | None) -> None:
        REP.event("progress", phase="ball", share=round(share, 4), eta_s=left)
        print(f"\rBall verfolgen: {100 * share:3.0f} %  ETA {fmt_eta(left)}   ", end="", file=sys.stderr)

    try:
        if ball.follow(rallies, hwaccel, report, left_too=False):
            print(file=sys.stderr)
        for v in rallies:
            d = ball.read_ball(v) or {}
            REP.event("ball", video=v.name, table=d.get("table"), why=d.get("why"), used=ball.trusted(d or None), rallies=len(d.get("seen", [])), bounces=len(d.get("bounces", [])))
    except Exception as e:  # noqa: BLE001
        print(f"\nBall nicht verfolgt: {e}", file=sys.stderr)


def jerseys(g: dict, p: Params, zones: dict) -> dict:
    """Jersey colours for the scoreboard, see points.jersey_colors(). Never fails: they are not essential."""
    import points
    try:
        colors = points.jersey_colors(g, p, zones)
    except Exception as e:  # noqa: BLE001
        print(f"Trikotfarben nicht erkannt: {e}", file=sys.stderr)
        return {}
    if colors:
        print(f"Trikotfarben: oben {colors['top']}, unten {colors['bottom']}", file=sys.stderr)
        REP.event("jerseys", **colors)
    else:
        print("Trikotfarben nicht sicher erkannt (Doppel, oder nicht klar, wer oben steht): "
              "es bleiben die eingestellten", file=sys.stderr)
    return colors


def plans_from_guess(plans: list[SetPlan], g: dict, p: Params, reviewed: set[Path]) -> list[SetPlan]:
    """One plan per guessed set and one rally per point, as the scoreboard
    needs it. What is cut stays the same."""
    inside = lambda s, e, segs: sum(max(0.0, min(e, b) - max(s, a)) for a, b in segs) > (e - s) / 2
    seen = [[(pt["start"], pt["end"]) for pt in q["points"] if pt["start"] is not None] for q in g["sets"]]
    # as many sets does not mean the same sets: the changes of ends can divide the match elsewhere than the pauses
    same = len(g["sets"]) == len(plans) and all(
        pl.video == Path(q["video"]) and all(inside(*r, pl.segments) for r in (rs[0], rs[-1]))
        for pl, q, rs in zip(plans, g["sets"], seen))
    out = []
    for n, q in enumerate(g["sets"]):
        video = Path(q["video"])
        times = [t for r in seen[n] for t in r]
        if same:
            segs = plans[n].segments
        else:                                     # divided differently: by the middle of every clip
            mine = [(min(t["start"] for t in o["points"] if t["start"] is not None), k) for k, o in enumerate(g["sets"])
                    if o["video"] == q["video"]]
            owner = lambda s: max((m for m in mine if m[0] <= (s[0] + s[1]) / 2), default=min(mine))[1]
            segs = [s for pl in plans if pl.video == video for s in pl.segments if owner(s) == n]
        rallies, last = [], times[0]
        for pt in q["points"]:
            if pt["start"] is not None:
                s, e = pt["start"], pt["end"]
                last = e                          # points.py gives the end without the padding
                if not inside(s, e, segs):
                    print(f"{video.name}: der Ballwechsel bei {fmt_time(s)} zählt als Punkt, fehlt aber im Schnitt", file=sys.stderr)
                rallies.append((s, last))
            else:
                rallies.append((last, last))      # no rally seen for this point: together with the one before
        out.append(SetPlan(video, segs, rallies))
    return out


def encode_with_progress(cmd: list[str], total: float, cwd: Path) -> dict:
    """Run an encoding ffmpeg with -progress pipe:1 and report percent, fps,
    speed and ETA. Returns numbers for the log, with "passed": (seconds since
    the start, time in the video)."""
    before = cpu_seconds()
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            errors="replace")
    err: list[str] = []
    t_err = threading.Thread(target=lambda: err.extend(proc.stderr), daemon=True)
    t_err.start()
    t_start = time.time()
    cur: dict = {}
    seen = [(t_start, 0.0)]
    passed = [(0.0, 0.0)]
    for line in proc.stdout:
        k, _, val = line.strip().partition("=")
        cur[k] = val
        if k != "progress":
            continue
        try:
            t = int(cur.get("out_time_us", "0")) / 1e6
        except ValueError:
            t = 0.0
        speed = cur.get("speed", "").rstrip("x").strip()
        speed_f = float(speed) if speed not in ("", "N/A") else 0.0
        now = time.time()
        passed.append((now - t_start, max(t, passed[-1][1])))
        seen = [x for x in seen if now - x[0] < 20] + [(now, t)]          # speed of the last 20 s
        rate = (t - seen[0][1]) / max(0.1, now - seen[0][0])
        eta = max(0.0, total - t) / rate if rate > 0 else None
        fps = cur.get("fps", "0")
        REP.event("progress", phase="encode", t=round(t, 2), duration=round(total, 2),
                  fps=float(fps) if fps.replace(".", "", 1).isdigit() else 0.0, realtime=speed_f, eta_s=eta,
                  finishing=val == "end")
        print(f"\rencoding {t:7.1f}/{total:.1f}s  {fps} fps  {speed_f:.2f}x  ETA {fmt_eta(eta)}   ",
              end="", file=sys.stderr)
    rc = proc.wait()
    t_err.join(2)
    print(file=sys.stderr)
    if err:
        print("".join(err).rstrip(), file=sys.stderr)
    if rc:
        REP.event("ffmpeg_error", cmd=cmd, returncode=rc, stderr="".join(err)[-4000:])
        raise subprocess.CalledProcessError(rc, cmd)
    after = cpu_seconds(proc)
    frames = int(cur["frame"]) if cur.get("frame", "").isdigit() else 0
    return {"passed": passed, "frames": frames, "fps": round(frames / max(0.01, time.time() - t_start), 1),
            "cpu_s": None if before is None or after is None else round(after - before, 2)}


def encode_parts(chapters, passed: list[tuple[float, float]]) -> list[dict]:
    """How long each set took to encode."""
    def at(t: float) -> float:
        for (w0, t0), (w1, t1) in zip(passed, passed[1:]):
            if t <= t1:
                return w0 + (w1 - w0) * (t - t0) / (t1 - t0) if t1 > t0 else w0
        return passed[-1][0]
    out = []
    for name, a, b in chapters:
        sec = at(b) - at(a)
        out.append({"name": name, "seconds": round(sec, 1), "media_s": round(b - a, 1),
                    "realtime": round((b - a) / sec, 2) if sec > 0 else None})
    return out


def burn_in(plans: list[SetPlan], output: Path, encoder: str, hwaccel: str, match_file: Path | None = None,
            width_ratio: float = 0.35, position: str = "tl", font: str | None = None, font_bold: str | None = None,
            title: str | None = None, sets: list[str] | None = None,
            logo: tuple[Path, float, str] | None = None, grade: str = "",
            colors: dict | None = None):
    """Returns the overlay callable for cut(): scoreboard (with match_file)
    and/or logo (file, part of the video height, corner). grade: see grade_filter()."""
    from scoreboard import Renderer, board_place, load_logo, load_match

    match = load_match(match_file) if match_file else None
    if match and title:
        match.title = title
    if match and colors:
        match.top_color, match.bottom_color = colors["top"], colors["bottom"]
    if match and sets:                           # the board counts, not the reported results
        match.sets, match.set_scores = sets, None

    def scoreboard(clips: list[Clip], tmp: Path, vw: int, vh: int, total: float) -> tuple[list[str], int, int]:
        events = scoreboard_events(plans, match, clips)
        r = Renderer(match, round(vw * width_ratio), font, font_bold)
        cache: dict = {}
        lines = []
        for i, (t, state) in enumerate(events):
            if state not in cache:
                cache[state] = tmp / f"sb_{len(cache):04d}.png"
                r.render(state, cache[state])
            end = events[i + 1][0] if i + 1 < len(events) else total
            lines.append(f"file '{cache[state].name}'\nduration {max(0.001, end - t):.3f}\n")
        lines.append(f"file '{cache[events[-1][1]].name}'\n")   # concat demuxer: repeat the last one
        (tmp / "scoreboard.txt").write_text("".join(lines))
        REP.event("scoreboard", events=[{"t": round(t, 3), "score": f"{st.top_points}:{st.bottom_points}",
                                         "games": f"{st.top_games}:{st.bottom_games}", "server": st.server,
                                         "flag": st.flag} for t, st in events])
        return BOARD_INPUT, *board_place(vw, vh, *r.size(), position)

    def run(clips: list[Clip], joined: Path, tmp: Path, chapters: list[tuple[str, float, float]] = ()) -> None:
        vw, vh, total = probe_video(joined)
        layers = []
        if match:
            layers.append(scoreboard(clips, tmp, vw, vh, total))
        if logo:
            img = load_logo(logo[0], vh, logo[1])
            img.save(tmp / "logo.png")
            layers.append((["-i", "logo.png"], *board_place(vw, vh, *img.size, logo[2])))
        fast = encoder.endswith("_nvenc") and gpu_works(burn_args(joined.name, layers, encoder, hwaccel, True, grade), tmp)
        what = " and ".join(w for w, on in (("scoreboard", match), ("logo", logo), ("colours", grade)) if on)
        print(f"burning in {what} with {encoder}" + (", everything on the graphics card" if fast else ""),
              file=sys.stderr)
        with Step("Einbrennen", bytes=joined.stat().st_size, media_s=round(total, 1), encoder=encoder, on_gpu=fast,
                  size=f"{vw}x{vh}", note=f"{encoder}, " + ("ganz auf der Grafikkarte" if fast and not grade else
                                            "Farbe und Kontrast auf dem Prozessor" if grade else "über den Prozessor")) as step:
            done = encode_with_progress(["ffmpeg", "-v", "error", "-nostats", "-progress", "pipe:1", "-y",
                              *burn_args(joined.name, layers, encoder, hwaccel, fast, grade),
                              "-map", "0:a?", "-map_chapters", "0", "-map_metadata", "0",
                              "-c:a", "copy", "-movflags", "+faststart", str(output.resolve())],
                             total, tmp)
            step.info["parts"] = encode_parts(chapters, done.pop("passed"))
            step.info.update(done, output_bytes=output.stat().st_size)

    return run


# --------------------------------------------------------------------------
# labels and evaluation
# --------------------------------------------------------------------------

def fmt_time(t: float) -> str:
    m, sec = divmod(t, 60)
    return f"{int(m)}:{sec:04.1f}"


def parse_time(v: str) -> float:
    """Accept seconds ('83.5'), m:ss ('1:23.5') or h:mm:ss."""
    t = 0.0
    for part in v.strip().split(":"):
        t = t * 60 + float(part)
    return t


def read_labels(path: Path) -> list[tuple[float, float]]:
    """One rally per line: 'start,end' (seconds or m:ss.s). '#' starts a comment."""
    out = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            s, e = (parse_time(x) for x in line.replace(";", ",").split(","))
        except ValueError:
            sys.exit(f"{path}:{n}: expected 'start,end', got {line!r}")
        if e <= s:
            sys.exit(f"{path}:{n}: end before start")
        out.append((s, e))
    return sorted(out)


def write_labels(path: Path, video: Path, phases: list[tuple[float, float]], set_gap: float) -> None:
    lines = [f"# Ballwechsel in {video.name}: eine Zeile pro Ballwechsel, 'start,ende' in m:ss.s",
             "# Vorschlag aus der Erkennung: Anfang = Aufschlag, Ende = Ball tot. Bitte korrigieren,",
             "# fehlende Ballwechsel ergaenzen, falsche loeschen. Kommentare mit '#'."]
    for i, set_phases in enumerate(split_sets(phases, set_gap), 1):
        lines.append(f"# Satz {i} (erkannt: {len(set_phases)} Ballwechsel)")
        lines += [f"{fmt_time(s)},{fmt_time(e)}" for s, e in set_phases]
    path.write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------
# labels from a hand-made edit
# --------------------------------------------------------------------------

THUMB_W, THUMB_H = 96, 54


def _thumbs(cmd: list[str], mask: tuple[float, float, float, float] | None = None):
    """Small grey thumbnails, normalised for correlation; `mask` (x, y, w, h,
    relative) is blanked, e.g. an overlay that only the edit has."""
    import numpy as np
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, THUMB_H, THUMB_W).astype(np.float32)
    if mask:
        x, y, w, h = mask
        a[:, int(y * THUMB_H):int((y + h) * THUMB_H) + 1, int(x * THUMB_W):int((x + w) * THUMB_W) + 1] = 0
    a = a.reshape(len(a), -1)
    a -= a.mean(1, keepdims=True)
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-6
    return a


def edit_pieces(edited: Path, sources: list[Path], fps: float = 10.0, min_piece: float = 1.2,
                mask: tuple[float, float, float, float] | None = None) -> list[dict]:
    """Find where every part of a hand-made edit comes from: each frame of
    the edit (sampled at `fps`) is matched against the keyframes of the
    source videos by image correlation on small grey thumbnails; runs with a
    constant offset (source time - edit time) are one piece of the edit."""
    import numpy as np

    src, meta = [], []
    for v in sources:
        kt = keyframe_times(v)
        a = _thumbs(["ffmpeg", "-v", "error", "-skip_frame", "nokey", "-i", str(v), "-map", "0:v:0",
                     "-vf", f"scale={THUMB_W}:{THUMB_H},format=gray", "-fps_mode", "passthrough",
                     "-f", "rawvideo", "-"], mask)
        n = min(len(a), len(kt))
        src.append(a[:n])
        meta += [(v, t) for t in kt[:n]]
        print(f"{v.name}: {n} keyframes", file=sys.stderr)
    man = _thumbs(["ffmpeg", "-v", "error", "-i", str(edited), "-map", "0:v:0",
                   "-vf", f"fps={fps},scale={THUMB_W}:{THUMB_H},format=gray", "-f", "rawvideo", "-"], mask)
    sim = man @ np.concatenate(src).T
    best, score = sim.argmax(1), sim.max(1)
    step = 1.0 / fps
    # per edit frame: source video and offset (source time - edit time);
    # a running median over 0.9 s removes single frames that match a similar
    # moment elsewhere (static camera), a cut shows as a jump of the offset
    vids = np.array([sources.index(meta[b][0]) for b in best])
    offs = np.array([meta[b][1] - i * step for i, b in enumerate(best)])
    key = vids * 100000.0 + offs                      # median over video and offset at once
    k = 4
    pad = np.concatenate([np.full(k, key[0]), key, np.full(k, key[-1])])
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1), axis=1)
    out: list[dict] = []
    for i, mk in enumerate(med):
        v = sources[int(round(mk / 100000.0))]
        off = mk - sources.index(v) * 100000.0
        m = i * step
        cur = out[-1] if out else None
        if cur and cur["video"] == v and abs(off - cur["offset"]) < 0.75:
            cur.update(edit_end=m, src_end=m + cur["offset"], n=cur["n"] + 1, sim=cur["sim"] + float(score[i]))
        else:
            out.append({"video": v, "offset": off, "edit_start": m, "edit_end": m,
                        "src_start": m + off, "src_end": m + off, "n": 1, "sim": float(score[i])})
    joined: list[dict] = []
    for pc in (pc for pc in out if pc["n"] * step >= min_piece):
        last = joined[-1] if joined else None
        if last and last["video"] == pc["video"] and abs(pc["offset"] - last["offset"]) < 0.75 \
                and pc["edit_start"] - last["edit_end"] < 2.0:
            last.update(edit_end=pc["edit_end"], src_end=pc["src_end"], n=last["n"] + pc["n"],
                        sim=last["sim"] + pc["sim"])
        else:
            joined.append(pc)
    out = joined
    for pc in out:
        pc["src_end"] += step
        pc["edit_end"] += step
        pc["sim"] = round(pc["sim"] / pc["n"], 3)
    covered = sum(pc["edit_end"] - pc["edit_start"] for pc in out)
    print(f"{edited.name}: {len(out)} pieces, {covered:.0f}s of {len(man) * step:.0f}s assigned, "
          f"mean similarity {float(score.mean()):.2f}", file=sys.stderr)
    return out


# scoreboard of the edit (layout of scoreboard.py / tabletennis_scoreboard_obs):
# box = the two number columns (games, points), relative to the video
SCORE_BOX = (0.195, 0.883, 0.070, 0.086)


def read_edit_score(edited: Path, box=SCORE_BOX, fps: float = 10.0, threshold: float = 7.0) -> list[list[tuple[float, str]]]:
    """Who won each rally, from the scoreboard burnt into the edit: a change
    of the top points cell is a point for top (T), of the bottom cell for
    bottom (B); both at once (with the games) starts the next set. Returns
    per set the list of (edit time, 'T'/'B')."""
    import numpy as np

    w, h, _ = probe_video(edited)
    x, y, bw, bh = (round(box[0] * w), round(box[1] * h), round(box[2] * w), round(box[3] * h))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(edited), "-map", "0:v:0",
                          "-vf", f"fps={fps},format=gray,crop={bw}:{bh}:{x}:{y}", "-f", "rawvideo", "-"],
                         check=True, capture_output=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, bh, bw).astype(np.int16)
    n = len(a)
    cols = slice(bw * 58 // 100, bw * 98 // 100)          # the points column
    top, bottom = a[:, bh * 10 // 100: bh * 42 // 100, cols], a[:, bh * 58 // 100: bh * 95 // 100, cols]

    def changes(r):
        # difference over 0.6 s, so that fades count fully; one peak per change
        f = r.reshape(n, -1)
        d = np.zeros(n)
        d[3:-3] = np.abs(f[6:] - f[:-6]).mean(1)
        out: list[int] = []
        for i in np.argsort(-d):
            if d[i] < threshold:
                break
            if all(abs(int(i) - j) > 10 for j in out):
                out.append(int(i))
        return out

    ev = sorted([(i, "T") for i in changes(top)] + [(i, "B") for i in changes(bottom)])
    sets: list[list[tuple[float, str]]] = [[]]
    k = 0
    while k < len(ev):
        i, side = ev[k]
        if k + 1 < len(ev) and ev[k + 1][0] - i <= 4 and ev[k + 1][1] != side:
            if sets[-1]:
                sets.append([])              # both cells at once: new set, 0:0
            k += 2
            continue
        sets[-1].append((round(i / fps, 2), side))
        k += 1
    return [st for st in sets if st]


def write_edit_labels(edited: Path, sources: list[Path], pieces: list[dict], set_gap: float, force: bool) -> None:
    for v in sources:
        mine = [(pc["src_start"], pc["src_end"]) for pc in pieces if pc["video"] == v]
        out = v.with_suffix(".truth.csv")
        if not mine:
            print(f"{v.name}: not in the edit, no labels written")
            continue
        if out.exists() and not force:
            sys.exit(f"{out} exists, use --force to overwrite")
        lines = [f"# Ballwechsel in {v.name}, aus dem Handschnitt {edited.name} abgeleitet",
                 "# (Schnittpunkte des Handschnitts, also mit dessen Vor- und Nachlauf; Genauigkeit ~0.5 s).",
                 "# Eine Zeile pro Ausschnitt 'start,ende' in m:ss.s; Kommentare mit '#'."]
        for i, st in enumerate(split_sets(mine, set_gap), 1):
            lines.append(f"# Satz {i}: {len(st)} Ausschnitte")
            lines += [f"{fmt_time(a)},{fmt_time(b)}" for a, b in st]
        out.write_text("\n".join(lines) + "\n")
        print(f"{out}: {len(mine)} pieces")
    other = [pc for pc in pieces if pc["video"] not in sources]
    if other:
        print(f"WARNING: {len(other)} pieces matched no source", file=sys.stderr)


def overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def covered(iv: tuple[float, float], others: list[tuple[float, float]]) -> float:
    """Seconds of iv covered by the (non-overlapping) intervals in others."""
    return sum(overlap(iv, o) for o in others)


def evaluate(truth: list[tuple[float, float]], segs: list[tuple[float, float]], hit_ratio: float = 0.5) -> dict:
    """Compare cut segments with labelled rallies.

    A rally counts as found when at least hit_ratio of it is in the cut,
    a segment counts as false when it overlaps no labelled rally at all."""
    found = [t for t in truth if covered(t, segs) >= hit_ratio * (t[1] - t[0])]
    missed = [t for t in truth if t not in found]
    cut_start = [t for t in found if covered((t[0], t[0] + 1.0), segs) < 0.99]
    cut_end = [t for t in found if covered((t[1] - 1.0, t[1]), segs) < 0.99]
    false = [s for s in segs if covered(s, truth) == 0]
    rally_s = sum(e - s for s, e in truth)
    kept_s = sum(e - s for s, e in segs)
    rally_in_cut = sum(covered(t, segs) for t in truth)
    return {
        "rallies": len(truth), "found": len(found), "missed": missed,
        "start_cut_off": cut_start, "end_cut_off": cut_end, "false_segments": false,
        "rally_seconds": rally_s, "rally_seconds_missing": rally_s - rally_in_cut,
        "kept_seconds": kept_s, "pause_seconds_kept": kept_s - rally_in_cut,
    }


def print_eval(video: Path, r: dict) -> None:
    print(f"{video.name}: {r['found']}/{r['rallies']} Ballwechsel gefunden")
    print(f"  Spielzeit fehlt im Schnitt: {r['rally_seconds_missing']:6.1f}s von {r['rally_seconds']:.1f}s")
    print(f"  Pause/Puffer im Schnitt:    {r['pause_seconds_kept']:6.1f}s von {r['kept_seconds']:.1f}s geschnittenem Material")
    for title, key in (("verpasst", "missed"), ("Anfang abgeschnitten", "start_cut_off"),
                       ("Ende abgeschnitten", "end_cut_off"), ("Fehlalarm (kein Ballwechsel)", "false_segments")):
        if r[key]:
            print(f"  {title}: " + ", ".join(f"{fmt_time(s)}-{fmt_time(e)}" for s, e in r[key]))


# --------------------------------------------------------------------------
# preview
# --------------------------------------------------------------------------

def preview(video: Path, zones: dict, at: float | None, out: Path, model_name: str | None) -> None:
    import cv2
    import numpy as np

    src_w, src_h, duration = probe_video(video)
    if at is None:
        at = duration / 2
    h = round(src_h * ANALYSIS_WIDTH / src_w / 2) * 2
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(at), "-i", str(video), "-frames:v", "1",
         "-vf", f"scale={ANALYSIS_WIDTH}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        check=True, capture_output=True).stdout
    img = np.frombuffer(raw, np.uint8).reshape(h, ANALYSIS_WIDTH, 3).copy()
    colors = [(0, 255, 255), (255, 0, 255), (0, 255, 0), (255, 128, 0)]
    for (name, poly), col in zip(zones["sides"].items(), colors):
        pts = np.array([[x * ANALYSIS_WIDTH, y * h] for x, y in poly], np.int32)
        cv2.polylines(img, [pts], True, col, 2)
        cv2.putText(img, name, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
    if model_name:
        from ultralytics import YOLO
        res = YOLO(model_name).predict(img, classes=[0], verbose=False)[0]
        img = res.plot(img=img)
        boxes = res.boxes.xyxy.cpu().numpy()
        kp = res.keypoints.xy.cpu().numpy()
        kc = res.keypoints.conf.cpu().numpy()
        persons = []
        for b, k, c in zip(boxes, kp, kc):
            p = person_from_pose(b, k, c, ANALYSIS_WIDTH, h, zones)
            persons.append(p)
            fx, fy = int(p.foot_x * ANALYSIS_WIDTH), int(p.foot_y * h)
            cv2.circle(img, (fx, fy), 6, (0, 0, 255) if p.crouch else (255, 255, 255), -1)
            cv2.putText(img, f"{p.knee_angle:.0f}", (fx + 8, fy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        active, detail = judge_frame(persons, zones)
        cv2.putText(img, f"{at:.1f}s rule: active={int(active)} {detail}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if active else (255, 255, 255), 2)
    cv2.imwrite(str(out), img)
    print(out)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def hex_color(s: str) -> str:
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", s):
        raise argparse.ArgumentTypeError("colour as #rrggbb")
    return s


def add_hw(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--device", default="auto",
                    help="pose model device: auto (CUDA if available), cpu, cuda:0, cuda:1, ...")
    ap.add_argument("--hwaccel", default="none",
                    help="ffmpeg hardware decoding: none, cuda (NVIDIA NVDEC), auto, vaapi, d3d11va, ...")


MAX_BOOST = 60                                   # percent


def boost(s: str) -> float:
    if not 0 <= (x := float(s)) <= MAX_BOOST:    # nan fails too
        raise argparse.ArgumentTypeError(f"0 to {MAX_BOOST}")
    return x


MAX_BALANCE = 30


def balance(s: str) -> float:
    if not -MAX_BALANCE <= (x := float(s)) <= MAX_BALANCE:
        raise argparse.ArgumentTypeError(f"-{MAX_BALANCE} to {MAX_BALANCE}")
    return x


def add_scoreboard(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--reviewed", action="store_true",
                    help="cut the rallies corrected with 'review' where a video has them")
    ap.add_argument("--trim-end", action="store_true",
                    help="cut after the last rally of the last video too (default: keep everything to the end "
                         "of that video, e.g. the handshake)")
    ap.add_argument("--title", help="event/match title, stored in the output and shown on the scoreboard")
    ap.add_argument("--expect", help="real set scores to check the detection against, e.g. '9:11,10:12,11:9'; "
                                     "default: set_scores from the match file")
    g = ap.add_argument_group("scoreboard and logo (burnt in, needs re-encoding)")
    g.add_argument("--scoreboard", type=Path, metavar="MATCH.json",
                   help="burn in a scoreboard; the file names the players and who won each rally")
    g.add_argument("--guess-points", action="store_true",
                   help="work out the score from serves, changes of ends and the ball where no scoreboard was read; "
                        "who won a rally is a guess")
    g.add_argument("--no-ball", action="store_true", help="with --guess-points: do not follow the ball, which takes a while but tells much better who won a rally")
    g.add_argument("--auto-colors", action="store_true",
                   help="take the jersey colours from the video (singles; needs first_server in the match file)")
    g.add_argument("--encoder", default="libx264",
                   help="video encoder for the burn-in: libx264 (CPU), h264_nvenc / hevc_nvenc (NVIDIA)")
    g.add_argument("--scoreboard-width", type=float, default=0.35, help="width as part of the video width")
    g.add_argument("--scoreboard-pos", choices=["tl", "tr", "bl", "br"], default="tl",
                   help="corner: top/bottom + left/right")
    g.add_argument("--logo", type=Path, metavar="PNG", help="burn in a logo, with or without a scoreboard")
    g.add_argument("--logo-height", type=float, default=0.15, help="height as part of the video height")
    g.add_argument("--logo-pos", choices=["tl", "tr", "bl", "br"], default="br", help="corner of the logo")
    for what, text in (("saturation", "stronger colours"), ("contrast", "more contrast, removes a grey veil")):
        g.add_argument(f"--{what}", type=boost, default=0, metavar="PERCENT",
                       help=f"{text}: 0 to {MAX_BOOST}, only with --scoreboard; scoreboard and logo stay as they are")
    for what, text in (("warmth", "white balance: warmer (more red, less blue), negative: cooler"),
                       ("tint", "white balance: against a green cast, negative: against a magenta cast")):
        g.add_argument(f"--{what}", type=balance, default=0, metavar="PERCENT",
                       help=f"{text}: -{MAX_BALANCE} to {MAX_BALANCE}, only with --scoreboard")
    g.add_argument("--font", help="regular font file (default: Helvetica-like system font)")
    g.add_argument("--font-bold", help="bold font file")
    if not any(a.dest == "hwaccel" for a in ap._actions):
        g.add_argument("--hwaccel", default="none", help="ffmpeg hardware decoding for the re-encode")
    lg = ap.add_argument_group("progress and debug logs")
    lg.add_argument("--events", action="store_true",
                    help=f"print machine-readable progress lines ('{EVENT_PREFIX.strip()} {{json}}') on stdout")
    lg.add_argument("--debug-log", type=Path, metavar="BASE",
                    help="write BASE.debug.log (human) and BASE.debug.jsonl (JSON lines); "
                         "default: next to the output file")
    lg.add_argument("--no-debug-log", action="store_true", help="do not write debug logs")


def add_params(ap: argparse.ArgumentParser) -> None:
    d = Params()
    ap.add_argument("--detector", type=Path, metavar="DETECTOR.json",
                    help="learned detector (see 'learn') instead of the rule; its smoothing settings are "
                         "the defaults then")
    ap.add_argument("--max-gap", type=float, help=f"merge phases closer than this (s, default {d.max_gap})")
    ap.add_argument("--min-len", type=float, help=f"drop phases shorter than this (s, default {d.min_len})")
    ap.add_argument("--pre", type=float, help=f"padding before a rally (s, default {d.pre})")
    ap.add_argument("--post", type=float, help=f"padding after a rally (s, default {d.post})")
    ap.add_argument("--set-gap", type=float, default=d.set_gap, help="pause that starts a new set (s)")
    ap.add_argument("--min-set-rallies", type=int, default=d.min_set_rallies,
                    help="warn when a set has fewer rallies")


def params_from(args) -> Params:
    """Smoothing from the command line, else from the detector, else the defaults."""
    d = Params()
    det = load_detector(args.detector) if getattr(args, "detector", None) else None
    base = det["params"] if det else {}
    pick = lambda name: getattr(args, name) if getattr(args, name) is not None else base.get(name, getattr(d, name))
    return Params(max_gap=pick("max_gap"), min_len=pick("min_len"), pre=pick("pre"), post=pick("post"),
                  set_gap=args.set_gap, min_set_rallies=args.min_set_rallies,
                  detector=str(args.detector) if det else None)


def segments_for(video: Path, csv_path: Path, p: Params) -> list[tuple[float, float]]:
    _, _, dur = probe_video(video)
    return build_segments(read_csv(csv_path, load_detector(p.detector)), keyframe_times(video), dur, p)


def need_csv(video: Path, csv_path: Path | None) -> Path:
    path = csv_path or video.with_suffix(".ttcut.csv")
    if not path.exists():
        sys.exit(f"{path} missing, run 'analyze' first")
    return path


def parse_set_scores(v: str | list) -> list[tuple[int, int]]:
    """'9:11, 10:12' or ['9:11', '10:12'] -> [(9, 11), (10, 12)]"""
    items = v if isinstance(v, list) else [x for x in v.replace(";", ",").split(",")]
    out = []
    for x in items:
        x = str(x).strip()
        if not x:
            continue
        a, _, b = x.partition(":")
        try:
            out.append((int(a), int(b)))
        except ValueError:
            sys.exit(f"invalid set score {x!r}, expected e.g. 11:9")
    return out


def check_expected(counts: list[int], expected: list[tuple[int, int]]) -> bool:
    """Compare detected rallies per set with the points of the real result."""
    ok = len(counts) == len(expected)
    rows = []
    print(f"check against result ({len(expected)} set(s) expected, {len(counts)} detected):")
    for i in range(max(len(counts), len(expected))):
        c = counts[i] if i < len(counts) else None
        e = expected[i] if i < len(expected) else None
        pts = sum(e) if e else None
        if c is None:
            note = "set not in the videos"
        elif e is None:
            note = "no result for this set"
        elif c == pts:
            note = "ok"
        else:
            note = f"{c - pts:+d} ({'rallies split or false alarms' if c > pts else 'rallies missed, or several in one block'})"
        ok &= note == "ok"
        rows.append({"set": i + 1, "expected": f"{e[0]}:{e[1]}" if e else None, "expected_points": pts,
                     "detected": c, "diff": (c - pts) if c is not None and pts is not None else None,
                     "note": note})
        es = f"{e[0]}:{e[1]} = {pts:2d} points" if e else "-"
        print(f"  Satz {i + 1}: {es:>18}   detected {c if c is not None else '-':>3}   {note}")
    REP.event("check", ok=ok, sets=rows)
    return ok


def print_segments(video: Path, sets, p: Params, total: float | None = None, first_set: int = 1) -> None:
    segs = [s for st in sets for s in st]
    kept = sum(e - s for s, e in segs)
    extra = f" of {total:.0f}s ({100 * kept / total:.0f}%)" if total else ""
    print(f"{video.name}: {len(segs)} rallies in {len(sets)} set(s), {kept:.0f}s kept{extra}")
    for n, st in enumerate(sets, first_set):
        warn = f"  WARNING: fewer than {p.min_set_rallies} rallies, rallies missed or set incomplete" \
            if len(st) < p.min_set_rallies else ""
        print(f" Satz {n}: {len(st)} rallies, {fmt_time(st[0][0])} - {fmt_time(st[-1][1])}{warn}")
        for s, e in st:
            print(f"  {fmt_time(s):>8} - {fmt_time(e):>8}  ({e - s:5.1f}s)")


def hide_console_windows() -> None:
    """Windows: started from the GUI (without a console), every ffmpeg/ffprobe
    child would open its own console window. Suppress that for all children."""
    if os.name != "nt":
        return
    no_window = 0x08000000      # CREATE_NO_WINDOW
    orig_popen_init = subprocess.Popen.__init__

    def popen_init(self, *a, **kw):
        if not kw.get("creationflags"):
            kw["creationflags"] = no_window
        orig_popen_init(self, *a, **kw)

    subprocess.Popen.__init__ = popen_init


def main() -> None:
    hide_console_windows()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="per-keyframe rally detection to CSV")
    a.add_argument("video", type=Path)
    a.add_argument("--zones", type=Path, default=Path("zones.json"))
    a.add_argument("--model", default="yolov8n-pose.pt")
    a.add_argument("--width", type=int, default=ANALYSIS_WIDTH)
    a.add_argument("-o", "--csv", type=Path)
    add_hw(a)

    s = sub.add_parser("segments", help="print smoothed rally segments from a CSV")
    s.add_argument("video", type=Path)
    s.add_argument("--csv", type=Path)
    s.add_argument("--json", action="store_true", help="print segments as JSON")
    s.add_argument("--expect", help="real set scores to check against, e.g. '9:11,10:12,11:9'")
    add_params(s)

    c = sub.add_parser("cut", help="cut and join rallies of one or more analysed videos")
    c.add_argument("videos", type=Path, nargs="+")
    c.add_argument("-o", "--output", type=Path, required=True)
    c.add_argument("--force", action="store_true", help="overwrite an existing output file without asking")
    c.add_argument("--zones", type=Path, default=Path("zones.json"), help="for --guess-points without --detector")
    c.add_argument("--keep-clips", action="store_true")
    c.add_argument("--audio", choices=["keep", "mono", "left", "right"], default="keep",
                   help="sound: unchanged, both channels mixed to mono, or only the left / right one on both sides")
    c.add_argument("--dehum", action="store_true", help="take away hum below 80 Hz (ventilation, motors)")
    c.add_argument("--denoise", nargs="?", choices=["keep", *DENOISE], default="keep", const="strong",
                   help="reduce noise; costs some of the high tones, strong (without a value) more than light")
    c.add_argument("--volume", choices=["keep", *VOLUME], default="keep",
                   help="loudness: unchanged, or " + ", ".join(f"{k} = {v} LUFS" for k, v in VOLUME.items()))
    add_scoreboard(c)
    add_params(c)

    p = sub.add_parser("preview", help="draw zones (and detections) on one frame")
    p.add_argument("video", type=Path)
    p.add_argument("--zones", type=Path, default=Path("zones.json"))
    p.add_argument("--detector", type=Path, help="show the zones stored in this detector instead")
    p.add_argument("--at", type=float, help="time in seconds (default: middle of the video)")
    p.add_argument("--model", help="also run the pose model, e.g. yolov8n-pose.pt")
    p.add_argument("-o", "--out", type=Path, default=Path("preview.jpg"))

    lb = sub.add_parser("label", help="write a label proposal (<video>.truth.csv) to correct by hand")
    lb.add_argument("video", type=Path)
    lb.add_argument("--csv", type=Path)
    lb.add_argument("-o", "--out", type=Path)
    lb.add_argument("--force", action="store_true", help="overwrite an existing label file")
    add_params(lb)

    ev = sub.add_parser("eval", help="compare detected rallies with hand-made labels")
    ev.add_argument("video", type=Path)
    ev.add_argument("--csv", type=Path)
    ev.add_argument("--truth", type=Path, help="default: <video>.truth.csv")
    ev.add_argument("--json", action="store_true")
    add_params(ev)

    fe = sub.add_parser("from-edit", help="write <source>.truth.csv labels from a hand-made edit of the sources")
    fe.add_argument("edited", type=Path, help="the hand-cut video")
    fe.add_argument("sources", type=Path, nargs="+", help="the raw videos it was cut from")
    fe.add_argument("--fps", type=float, default=10.0, help="sampling rate of the edit")
    fe.add_argument("--json", type=Path, help="also write the found pieces as JSON")
    fe.add_argument("--set-gap", type=float, default=Params().set_gap)
    fe.add_argument("--force", action="store_true", help="overwrite existing label files")
    fe.add_argument("--no-score", action="store_true", help="the edit has no scoreboard to read")
    fe.add_argument("--score-box", help="x,y,w,h of the scoreboard's number columns relative to the video, "
                                        f"default {','.join(map(str, SCORE_BOX))}")
    fe.add_argument("--match", type=Path, help="match file to write (default: <edit>.match.json)")
    fe.add_argument("--top", default="Oben")
    fe.add_argument("--bottom", default="Unten")

    ln = sub.add_parser("learn", help="train a detector for one camera position from labelled videos")
    ln.add_argument("videos", type=Path, nargs="+", help="analysed videos with <video>.truth.csv labels")
    ln.add_argument("--zones", type=Path, default=Path("zones.json"),
                    help="zones that tell the players of each side apart (stored in the detector)")
    ln.add_argument("-o", "--out", type=Path, required=True, help="detector file to write, e.g. detector.seitlich.json")
    ln.add_argument("--set-gap", type=float, default=Params().set_gap)
    ln.add_argument("--expect", help="set scores, one per video in the order given, e.g. '11:8,11:8,5:11': "
                                     "videos without labels count with their number of points")

    rv = sub.add_parser("review", help="correct the detected rallies in the browser")
    rv.add_argument("--find-board", action="store_true", help="look for a scoreboard standing in the picture and read it")
    rv.add_argument("--need-board", action="store_true", help="finish only when the scoreboards are read")
    rv.add_argument("--top", default="Spieler oben", help="name of the player on top of the scoreboard")
    rv.add_argument("--bottom", default="Spieler unten", help="name of the other player")
    for who, colour in (("top", "#41ee15"), ("bottom", "#2e22d3")):
        rv.add_argument(f"--{who}-color", default=colour, type=hex_color, help="jersey colour, marks the points of this player")
    rv.add_argument("--auto-colors", action="store_true", help="with --guess-points: take the jersey colours from the video")
    rv.add_argument("videos", type=Path, nargs="+", help="analysed videos")
    rv.add_argument("--zones", type=Path, default=Path("zones.json"))
    rv.add_argument("--training", type=Path, default=Path(__file__).resolve().parent / "training",
                    help="folder for the training samples of checked videos")
    rv.add_argument("--expect", help="set scores, one per video, to compare the number of rallies")
    rv.add_argument("--hwaccel", default="none", help="ffmpeg hardware decoding for the small copies")
    rv.add_argument("--encoder", default="libx264",
                    help="h264_nvenc or hevc_nvenc: make the small copies (always H.264) on the NVIDIA card")
    rv.add_argument("--no-browser", action="store_true", help="only print the address")
    rv.add_argument("--port", type=int, default=0)
    rv.add_argument("--events", action="store_true")
    add_params(rv)

    rv.add_argument("--guess-points", action="store_true", help="work out and show the score, winners can be corrected")
    rv.add_argument("--no-ball", action="store_true", help="with --guess-points: do not follow the ball, which takes a while but tells much better who won a rally")
    rv.add_argument("--first-server", choices=["top", "bottom"], help="who serves first in the first set")
    rv.add_argument("--best-of", type=int, choices=[3, 5, 7], default=5)

    pt = sub.add_parser("points", help="work out the score of an analysed match without a scoreboard in the picture")
    pt.add_argument("videos", type=Path, nargs="+", help="analysed videos of one match, in order")
    pt.add_argument("--zones", type=Path, default=Path("zones.json"))
    pt.add_argument("--reviewed", action="store_true", help="use the rallies corrected with 'review'")
    pt.add_argument("--expect", help="real set scores if known, e.g. '9:11,10:12,11:9' (top:bottom)")
    pt.add_argument("--first-server", choices=["top", "bottom"], help="who serves first in the first set")
    pt.add_argument("--best-of", type=int, choices=[3, 5, 7], default=5)
    pt.add_argument("--json", action="store_true", help="print everything as JSON")
    pt.add_argument("--no-ball", action="store_true", help="do not follow the ball, which takes a while but tells much better who won a rally")
    pt.add_argument("--hwaccel", default="none", help="ffmpeg hardware decoding to follow the ball")
    add_params(pt)

    im = sub.add_parser("improve", help="train a better detector from all checked videos")
    im.add_argument("--training", type=Path, default=Path(__file__).resolve().parent / "training")
    im.add_argument("--detector", type=Path, help="current detector: gives the zones and must be beaten")
    im.add_argument("--zones", type=Path, default=Path("zones.json"), help="without --detector; the rule must be beaten")
    im.add_argument("-o", "--out", type=Path, required=True)
    im.add_argument("--miss-weight", type=float, default=2.0, help="cost of missing play relative to pause kept")
    im.add_argument("--events", action="store_true")

    r = sub.add_parser("run", help="analyze + cut in one go")
    r.add_argument("videos", type=Path, nargs="+")
    r.add_argument("-o", "--output", type=Path, required=True)
    r.add_argument("--force", action="store_true", help="overwrite an existing output file without asking")
    r.add_argument("--zones", type=Path, default=Path("zones.json"))
    r.add_argument("--model", default="yolov8n-pose.pt")
    r.add_argument("--width", type=int, default=ANALYSIS_WIDTH)
    r.add_argument("--reanalyze", action="store_true", help="ignore existing CSVs")
    r.add_argument("--dry-run", action="store_true", help="analyze and check only, do not cut")
    r.add_argument("--keep-clips", action="store_true")
    r.add_argument("--audio", choices=["keep", "mono", "left", "right"], default="keep",
                   help="sound: unchanged, both channels mixed to mono, or only the left / right one on both sides")
    r.add_argument("--dehum", action="store_true", help="take away hum below 80 Hz (ventilation, motors)")
    r.add_argument("--denoise", nargs="?", choices=["keep", *DENOISE], default="keep", const="strong",
                   help="reduce noise; costs some of the high tones, strong (without a value) more than light")
    r.add_argument("--volume", choices=["keep", *VOLUME], default="keep",
                   help="loudness: unchanged, or " + ", ".join(f"{k} = {v} LUFS" for k, v in VOLUME.items()))
    add_hw(r)
    add_scoreboard(r)
    add_params(r)

    args = ap.parse_args()
    default_csv = lambda v: v.with_suffix(".ttcut.csv")

    if args.cmd == "analyze":
        analyze(args.video, load_zones(args.zones), args.model, args.csv or default_csv(args.video), args.width,
                args.device, args.hwaccel)
    elif args.cmd == "segments":
        p = params_from(args)
        segs = segments_for(args.video, need_csv(args.video, args.csv), p)
        if args.json:
            print(json.dumps(split_sets(segs, p.set_gap)))
        else:
            sets = split_sets(segs, p.set_gap)
            print_segments(args.video, sets, p, probe_video(args.video)[2])
            if args.expect:
                check_expected([len(sp.rallies) for sp in plan_video(args.video, need_csv(args.video, args.csv), p)],
                               parse_set_scores(args.expect))
    elif args.cmd == "label":
        p = params_from(args)
        out = args.out or args.video.with_suffix(".truth.csv")
        if out.exists() and not args.force:
            sys.exit(f"{out} exists, use --force to overwrite your corrections")
        write_labels(out, args.video, rally_phases(read_csv(need_csv(args.video, args.csv), load_detector(p.detector)),
                                                   p), p.set_gap)
        print(out)
    elif args.cmd == "eval":
        p = params_from(args)
        truth = read_labels(args.truth or args.video.with_suffix(".truth.csv"))
        res = evaluate(truth, segments_for(args.video, need_csv(args.video, args.csv), p))
        if args.json:
            print(json.dumps(res))
        else:
            print_eval(args.video, res)
    elif args.cmd == "from-edit":
        box = tuple(float(x) for x in args.score_box.split(",")) if args.score_box else SCORE_BOX
        mask = None if args.no_score else (box[0] - 0.2, box[1] - 0.03, box[2] + 0.23, box[3] + 0.06)
        pieces = edit_pieces(args.edited, args.sources, args.fps, mask=mask)
        if args.json:
            args.json.write_text(json.dumps([{**pc, "video": str(pc["video"])} for pc in pieces], indent=1))
        write_edit_labels(args.edited, args.sources, pieces, args.set_gap, args.force)
        if not args.no_score:
            sets = read_edit_score(args.edited, box, args.fps)
            seqs = ["".join(k for _, k in st) for st in sets]
            scores = [f"{q.count('T')}:{q.count('B')}" for q in seqs]
            for n, q in enumerate(seqs, 1):
                print(f"Satz {n}: {scores[n - 1]:>6}  {len(q):2d} Ballwechsel  {q}")
            out = args.match or args.edited.with_suffix(".match.json")
            out.write_text(json.dumps({"top": args.top, "bottom": args.bottom, "first_server": "top", "best_of": 5,
                                       "set_scores": scores, "sets": seqs,
                                       "points_at": [[t for t, _ in st] for st in sets]},
                                      indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"{out}: Punktfolge aus dem Scoreboard des Schnitts (first_server/Namen bitte pruefen)")
    elif args.cmd == "learn":
        learn(args.videos, load_zones(args.zones), args.out, args.set_gap,
              parse_set_scores(args.expect) if args.expect else None)
    elif args.cmd == "review":
        REP.open(None, args.events)
        det = load_detector(args.detector)
        action = review(args.videos, params_from(args), det["zones"] if det else load_zones(args.zones), args.training,
                        parse_set_scores(args.expect) if args.expect else [], args.hwaccel, not args.no_browser,
                        args.port, (args.top, args.bottom), args.find_board, args.need_board,
                        {"best_of": args.best_of, "first_server": args.first_server, "ball": not args.no_ball} if args.guess_points else None, args.encoder,
                        (args.top_color, args.bottom_color), args.auto_colors)
        REP.event("review", action=action)
        REP.close()
    elif args.cmd == "points":
        p, expected = params_from(args), parse_set_scores(args.expect) if args.expect else []
        single, reviewed, plans = len(expected) == len(args.videos), set(), []
        for v in args.videos:
            rev = read_review(v) if args.reviewed else None
            if rev:
                reviewed.add(v)
            plans += plan_video(v, need_csv(v, None), p, single, [(s, e) for s, e, let in rev["rallies"] if not let] if rev else None)
        g = guess_points(plans, p, {} if p.detector else load_zones(args.zones), reviewed, expected, args.best_of, args.first_server, single,
                         ball=None if args.no_ball else args.hwaccel)
        if args.json:
            print(json.dumps(g, ensure_ascii=False))
        elif g["sets"] and g["sets"][0]["seq"]:
            print("\n".join(q["seq"] for q in g["sets"]))
    elif args.cmd == "improve":
        REP.open(None, args.events)
        improve(args.training, args.detector, {} if args.detector else load_zones(args.zones), args.out,
                args.miss_weight)
        REP.close()
    elif args.cmd == "preview":
        zones = load_detector(args.detector)["zones"] if args.detector else load_zones(args.zones)
        preview(args.video, zones, args.at, args.out, args.model)
    elif args.cmd in ("cut", "run"):
        if not getattr(args, "dry_run", False):
            check_output(args.output, args.videos, args.force, sys.stdin.isatty() and sys.stderr.isatty() and not args.events)
        base = None if args.no_debug_log else (args.debug_log or args.output.with_suffix(""))
        REP.open(base, args.events)
        env = environment_info()
        REP.event("start", cmd=args.cmd, args={k: v for k, v in vars(args).items()}, env=env)
        print(f"ttcut {' '.join(sys.argv[1:])}", file=sys.stderr)
        print("environment: " + ", ".join(f"{k}={v}" for k, v in env.items() if k not in ("argv",)),
              file=sys.stderr)
        try:
            cut_or_run(args, default_csv)
        except SystemExit as e:
            if e.code not in (None, 0):
                REP.event("error", message=str(e.code))
            raise
        except BaseException as e:  # noqa: BLE001
            REP.event("error", message=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
            traceback.print_exc()
            sys.exit(1)
        finally:
            try:
                summary(args.videos, args.output, REP.t0)
            except Exception as e:  # noqa: BLE001 - the video is done, this is only for the log
                print(f"Zusammenfassung nicht möglich: {e}", file=sys.stderr)
            REP.event("end", log_human=f"{base}.debug.log" if base else None,
                      log_json=f"{base}.debug.jsonl" if base else None)
            REP.close()


def set_info(n: int, plan: SetPlan, expected: list, live: LiveScore | None) -> dict:
    d = {"set": n, "video": plan.video.name, "rallies": len(plan.rallies),
         "start": round(plan.segments[0][0], 2) if plan.segments else None,
         "end": round(plan.segments[-1][1], 2) if plan.segments else None,
         "kept_s": round(sum(e - s for s, e in plan.segments), 1),
         "rally_times": [[round(a, 2), round(b, 2)] for a, b in plan.rallies]}
    if n - 1 < len(expected):
        a, b = expected[n - 1]
        d.update(expected=f"{a}:{b}", expected_points=a + b, diff=len(plan.rallies) - a - b)
    if live and live.states and n - 1 < len(live.states):
        st = live.states[n - 1][min(len(plan.rallies), len(live.states[n - 1]) - 1)]
        d.update(score=f"{st.top_points}:{st.bottom_points}", games=f"{st.top_games}:{st.bottom_games}")
    return d


def check_output(output: Path, videos: list[Path], force: bool, ask: bool) -> None:
    """Before hours of work: never write over a recording, and over any other
    file only if the user wants it. ask: somebody sits in front of a terminal."""
    if not output.exists():
        return
    if any(v.exists() and output.samefile(v) for v in videos):
        sys.exit(f"{output} ist eines der Originalvideos und wird nicht überschrieben. Bitte eine andere Ausgabedatei angeben (-o)")
    if force:
        return
    st = output.stat()
    there = f"{output} gibt es schon ({st.st_size / 1e6:.0f} MB, vom {datetime.fromtimestamp(st.st_mtime):%d.%m.%Y %H:%M})"
    if not ask:
        sys.exit(f"{there}. Zum Überschreiben --force angeben, sonst eine andere Ausgabedatei (-o)")
    try:
        answer = input(f"{there}. Überschreiben? [j/N] ")
    except EOFError:
        answer = ""
    if answer.strip().lower() not in ("j", "ja", "y", "yes"):
        sys.exit("Nicht überschrieben, es wurde nichts geschnitten")


def cut_or_run(args, default_csv) -> None:
    plans: list[SetPlan] = []
    p = params_from(args)
    title = args.title
    expected = parse_set_scores(args.expect) if args.expect else []
    if args.logo and not args.logo.is_file():    # say so before hours of work
        sys.exit(f"Logo nicht gefunden: {args.logo}")
    graded = args.saturation or args.contrast or args.warmth or args.tint
    if graded and not args.scoreboard:
        sys.exit("--saturation, --contrast, --warmth und --tint gehen nur zusammen mit --scoreboard")
    if args.logo and args.scoreboard and args.logo_pos == args.scoreboard_pos:
        sys.exit("Logo und Scoreboard liegen in derselben Ecke (--logo-pos, --scoreboard-pos)")
    match = None
    if args.scoreboard:
        from scoreboard import load_match
        match = load_match(args.scoreboard)
        title = title or match.title
        expected = expected or match.set_scores
    live = LiveScore(p, match, expected)

    todo = {}
    if args.cmd == "run":
        for v in args.videos:
            if args.reanalyze or not default_csv(v).exists() or not poses_path(default_csv(v)).exists():
                todo[v] = keyframe_times(v)
    prog = Progress(sum(len(t) for t in todo.values()), len(args.videos))
    REP.event("plan", videos=[str(v) for v in args.videos], to_analyze=[str(v) for v in todo],
              keyframes_total=prog.total, params=asdict(p), expected=[f"{a}:{b}" for a, b in expected],
              title=title)

    one_set_per_video = bool(expected) and len(expected) == len(args.videos)
    if one_set_per_video:
        print(f"{len(expected)} set scores for {len(args.videos)} videos: every video is one set", file=sys.stderr)
    set_no, reviewed = 1, set()
    for k, v in enumerate(args.videos, 1):
        csv_path = default_csv(v)
        if v in todo:
            # with a learned detector the live count would come from the rule: leave it out
            with Step("Analyse", file=v.name, media_s=round(probe_video(v)[2], 1), note=f"{len(todo[v])} Keyframes"):
                analyze(v, load_zones(args.zones), args.model, csv_path, args.width, args.device, args.hwaccel,
                        prog, None if p.detector else live, set_no - 1, k, todo[v])
        if not csv_path.exists():
            sys.exit(f"{csv_path} missing, run 'analyze' first")
        rev = read_review(v) if args.reviewed else None
        kept = [(s, e) for s, e, let in rev["rallies"] if not let] if rev else None
        if rev:
            reviewed.add(v)
            lets = len(rev["rallies"]) - len(kept)
            print(f"{v.name}: {len(kept)} rallies from the review" + (f", {lets} let(s) left out" if lets else ""),
                  file=sys.stderr)
        vplans = plan_video(v, csv_path, p, one_set_per_video, kept)
        if k == len(args.videos) and vplans and not args.trim_end:
            # after the last rally everything stays in, e.g. the handshake
            segs = vplans[-1].segments
            segs[-1] = (segs[-1][0], probe_video(v)[2])
        print_segments(v, [sp.segments for sp in vplans], p, probe_video(v)[2], set_no)
        for sp in vplans:
            REP.event("set", **set_info(set_no, sp, expected, live))
            set_no += 1
        plans += vplans
    if expected:
        check_expected([len(sp.rallies) for sp in plans], expected)
    sets = g = None
    if match and not match.sets:                 # no points given: from the scoreboard in the hall
        sets, problems, paired = points_from_boards(plans, expected)

        def from_board(n: int, seq: str, count: int) -> None:
            t, b = seq.count("T"), seq.count("B")
            off = len(expected) == count and (t, b) != tuple(expected[n - 1])
            print(f"Satz {n}: Spielstand von der Anzeigetafel, {t}:{b}"
                  + (f" (im Spielbericht {expected[n - 1][0]}:{expected[n - 1][1]}, es gilt die Tafel)" if off else ""),
                  file=sys.stderr)
        for n, seq in enumerate(sets, 1):
            if seq:
                from_board(n, seq, len(plans))
        from points import read_boards
        several = read_boards({pl.video for pl in plans})    # several sets in one video: the rallies tell which point is which
        if problems and (args.guess_points or all(pl.video in several for pl, q in zip(plans, sets) if not q)):
            with Step("Punkte schätzen", note="ohne Ball" if args.no_ball else "mit Ball"):
                g = guess_points(plans, p, {} if p.detector else load_zones(args.zones), reviewed, expected,
                                 match.best_of, match.first_server, one_set_per_video, (match.top, match.bottom),
                                 ball=None if args.no_ball else args.hwaccel)
            told = g.get("boards", {})
            for v in several:
                if not told.get(str(v), {}).get("used"):
                    print(f"{v.name}: Die Anzeigetafel wurde gelesen, passt aber nicht zu den Ballwechseln ({told.get(str(v), {}).get('off', '?')} "
                          "Abweichungen) und zählt nicht. Bitte in „Schnitt prüfen…“ nachsehen und neu markieren", file=sys.stderr)
            for text in problems:
                if OLD_BOARD in text:
                    print(text, file=sys.stderr)
            several = {v for v in several if told.get(str(v), {}).get("used")}
            if g["sets"] and (args.guess_points or all(pl.video in several for pl, q in zip(plans, sets) if not q)):
                read = {pl.video: (pl, q) for pl, q in zip(plans, sets) if q}    # a scoreboard that was read counts
                for n, (pl, q, off) in paired.items():
                    read[pl.video] = pl, q
                    from_board(n, q, len(sets))
                    print(f"Satz {n}: {off} Abweichung(en) zwischen Tafel und Ballwechseln, sie stehen in „Schnitt prüfen…“ "
                          "unter „Stellen zum Anschauen“", file=sys.stderr)
                guessed = plans_from_guess(plans, g, p, reviewed)
                sets = [read[pl.video][1] if pl.video in read else q["seq"] for pl, q in zip(guessed, g["sets"])]
                plans = [read[pl.video][0] if pl.video in read else pl for pl in guessed]
                problems = []
                for n, (pl, q) in enumerate(zip(plans, sets), 1):
                    if pl.video in several:
                        from_board(n, q, len(sets))
                if guessed := [str(n) for n, pl in enumerate(plans, 1) if pl.video not in read and pl.video not in several]:
                    print("Scoreboard: Spielstand geschätzt für Satz " + ", ".join(guessed)
                          + ". Wer einen Ballwechsel gewonnen hat, ist nicht sicher; korrigieren in „Schnitt prüfen…“ mit G", file=sys.stderr)
        if problems and not getattr(args, "dry_run", False):
            sys.exit("Scoreboard nicht möglich:\n  " + "\n  ".join(problems))
        for pr in problems:
            print(f"Scoreboard: {pr}", file=sys.stderr)
    if getattr(args, "dry_run", False):
        return
    overlay, colors = None, None
    if match and args.auto_colors:
        zones = {} if p.detector else load_zones(args.zones)
        try:
            with Step("Trikotfarben"):
                g = g or guess_points(plans, p, zones, reviewed, expected, match.best_of, match.first_server,
                                      one_set_per_video, (match.top, match.bottom), quiet=True)     # another score counts
                colors = jerseys(g, p, zones)
        except (Exception, SystemExit) as e:  # noqa: BLE001 - the colours from the match file do as well
            print(f"Trikotfarben nicht erkannt: {e}", file=sys.stderr)
    if args.scoreboard or args.logo:
        overlay = burn_in(plans, args.output, args.encoder, args.hwaccel, args.scoreboard, args.scoreboard_width,
                          args.scoreboard_pos, args.font, args.font_bold, title, sets,
                          (args.logo, args.logo_height, args.logo_pos) if args.logo else None,
                          grade_filter(args.saturation, args.contrast, args.warmth, args.tint) if graded else "", colors)
    cut(plans, args.output, args.keep_clips, overlay, title,
        Sound(args.audio, args.denoise, args.volume, args.dehum))
    size = args.output.stat().st_size if args.output.exists() else None
    REP.event("written", output=str(args.output), bytes=size)
    print(f"written {args.output}")


if __name__ == "__main__":
    main()
