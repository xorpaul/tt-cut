#!/usr/bin/env python3
"""How fast can this computer burn in the scoreboard, and what slows it down?

Decodes and encodes the same few seconds of a video in different ways and
looks at the load of the graphics card (nvidia-smi) meanwhile. Used by the
debug menu of gui.py; on the command line:

    python speedtest.py VIDEO [--seconds 15]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from ttcut import BOARD_INPUT, burn_args, encoder_args

QUIET = {"creationflags": 0x08000000} if os.name == "nt" else {}    # CREATE_NO_WINDOW
MAX_WALL = 25.0             # seconds per test; a slow one is stopped, its speed is known by then
CUDA_IN = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]


def video_info(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,codec_name,avg_frame_rate:format=duration", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True, timeout=30, **QUIET).stdout
    info = json.loads(out)
    st = info["streams"][0]
    num, _, den = st["avg_frame_rate"].partition("/")
    return {"width": st["width"], "height": st["height"], "codec": st["codec_name"],
            "fps": float(num) / float(den or 1), "duration": float(info["format"]["duration"])}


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


def cases(video: Path, start: float, seconds: float, board: tuple[int, int], encoder: str) -> list[dict]:
    """What is tested: key, label for the table and ffmpeg arguments."""
    cut = ["-ss", f"{start:.2f}", "-t", f"{seconds:.2f}"]
    src = [*CUDA_IN, *cut, "-i", str(video)]

    def plain(enc: str, preset: str | None = None) -> list[str]:
        args = encoder_args(enc, on_gpu=True)
        if preset:
            args[args.index("-preset") + 1] = preset
        return [*src, "-an", "-vf", "scale_cuda=format=yuv420p", *args, "-f", "null", "-"]

    def burn(enc: str) -> list[str]:
        gpu = enc.endswith("_nvenc")
        args = burn_args(str(video), [(BOARD_INPUT, *board)], enc, "none", gpu)
        i = args.index("-i")
        return [*args[:i], *cut, *args[i:], f"test_{enc}.mp4"]
    out = [{"key": "decode", "label": "Nur Video lesen (Dekodierung)", "args": [*src, "-an", "-f", "null", "-"]},
           {"key": "h264", "label": "h264_nvenc", "args": plain("h264_nvenc")},
           {"key": "hevc", "label": "hevc_nvenc", "args": plain("hevc_nvenc")},
           {"key": "hevc_p1", "label": "hevc_nvenc, schnellste Stufe (p1)", "args": plain("hevc_nvenc", "p1")}]
    for enc in dict.fromkeys(["h264_nvenc", "hevc_nvenc", encoder]):
        out.append({"key": "burn_" + enc, "label": f"{enc} mit Scoreboard, auf Platte", "args": burn(enc)})
    return out


def measure(args: list[str], cwd: Path, procs: list, max_wall: float = MAX_WALL) -> dict:
    """Run ffmpeg; the start (opening the card and the file) does not count."""
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-nostats", "-stats_period", "0.2", "-progress",
                             "pipe:1", "-y", *args], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, errors="replace", **QUIET)
    procs[:] = [proc]
    err: list[str] = []
    reader = threading.Thread(target=lambda: err.extend(proc.stderr), daemon=True)
    reader.start()
    loads: list[dict] = []
    done = threading.Event()

    def watch():
        while not done.wait(0.7):
            g = gpu_load()
            if g and not done.is_set():
                loads.append(g)
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    killer = threading.Timer(max_wall, proc.kill)
    killer.start()
    t0, seen = time.monotonic(), []
    for line in proc.stdout:
        k, _, val = line.strip().partition("=")
        if k == "out_time_us" and val.lstrip("-").isdigit() and int(val) > 0:
            if not seen or int(val) / 1e6 > seen[-1][1]:
                seen.append((time.monotonic(), int(val) / 1e6))
    rc = proc.wait()
    stopped = time.monotonic() - t0 >= max_wall
    killer.cancel()
    done.set()
    reader.join(2)
    watcher.join(12)
    if rc and not stopped:
        return {"error": "".join(err).strip()[-500:] or f"ffmpeg code {rc}"}
    if not seen:
        return {"error": "keine Bilder verarbeitet"}
    (ta, a), (tb, b) = seen[0], seen[-1]
    speed = (b - a) / (tb - ta) if tb - ta >= 0.5 else b / max(0.01, tb - t0)
    return {"speed": speed, **{k: max(g[k] for g in loads if k in g)
                               for k in ("encoder", "decoder", "gpu", "clock") if any(k in g for g in loads)}}


def verdict(rows: dict[str, dict], idle: dict | None) -> list[str]:
    """The results in plain words, the most important first."""
    sp = {k: r["speed"] for k, r in rows.items() if "speed" in r}
    if not sp:
        return ["Kein Test lief durch. Der Grund steht unten bei den Fehlern."]
    out = []
    busy = [f"{name} {idle[k]} %" for k, name in (("encoder", "Encoder"), ("decoder", "Decoder"), ("gpu", "Grafik"))
            if idle and idle.get(k, 0) >= 15]
    if busy:
        out.append("Die Grafikkarte war schon vor dem Test beschäftigt (" + ", ".join(busy) + "). Andere Programme "
                   "schließen (Video, Spiel, OBS, zweiter Schnitt) und den Test wiederholen.")
    burns = {k[5:]: s for k, s in sp.items() if k.startswith("burn_")}
    if burns:
        best = max(burns, key=burns.get)
        out.append(f"Am schnellsten mit Scoreboard: {best} mit {burns[best]:.2f}-facher Echtzeit.")
    if {"h264", "hevc"} <= sp.keys():
        if sp["hevc"] < 0.75 * sp["h264"]:
            text = f"HEVC ist auf dieser Karte deutlich langsamer als H.264 ({sp['hevc']:.2f}× statt {sp['h264']:.2f}×)."
            if sp.get("hevc_p1", 0) > 1.3 * sp["hevc"]:
                text += f" Mit der schnellsten Stufe p1 wären es {sp['hevc_p1']:.2f}×."
            out.append(text)
        else:
            out.append(f"HEVC und H.264 sind ähnlich schnell ({sp['hevc']:.2f}× und {sp['h264']:.2f}×).")
    if "decode" in sp:
        fastest = max([sp[k] for k in ("h264", "hevc", "hevc_p1") if k in sp], default=0)
        if fastest and sp["decode"] < 1.2 * fastest:
            out.append(f"Schon das Lesen des Videos schafft nur {sp['decode']:.2f}×: schneller geht es mit keinem Encoder.")
    for enc, key in (("h264_nvenc", "h264"), ("hevc_nvenc", "hevc")):
        if enc in burns and key in sp and burns[enc] < 0.7 * sp[key]:
            out.append(f"Scoreboard und Schreiben auf die Platte bremsen {enc} von {sp[key]:.2f}× auf {burns[enc]:.2f}×.")
    return out


def run(video: Path, encoder: str = "h264_nvenc", width_ratio: float = 0.35, position: str = "tl",
        folder: Path | None = None, seconds: float = 15.0, on_case=None, on_row=None, procs: list | None = None,
        cancelled=lambda: False) -> dict:
    """All tests. on_case(case) before and on_row(case, result) after each."""
    from scoreboard import Match, Renderer, State, board_place
    procs = [] if procs is None else procs
    video = video.resolve()
    info = video_info(video)
    seconds = min(seconds, info["duration"])
    start = max(0.0, info["duration"] / 2 - seconds / 2)
    idle = gpu_load()
    rows: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="ttcut-test-", dir=folder or video.parent,
                                     ignore_cleanup_errors=True) as t:
        tmp = Path(t)
        r = Renderer(Match("Spieler oben", "Spieler unten", "#c02020", "#2040c0", "top", 5, []),
                     round(info["width"] * width_ratio))
        r.render(State(10, 8, 1, 0, "top", "GAME POINT"), tmp / "sb.png")
        (tmp / "scoreboard.txt").write_text("file 'sb.png'\nduration 5\nfile 'sb.png'\n")
        board = board_place(info["width"], info["height"], *r.size(), position)
        for c in cases(video, start, seconds, board, encoder):
            if cancelled():
                break
            if on_case:
                on_case(c)
            rows[c["key"]] = res = {"label": c["label"], **measure(c["args"], tmp, procs)}
            if cancelled():
                break
            if on_row:
                on_row(c, res)
            for f in tmp.glob("test_*.mp4"):
                f.unlink(missing_ok=True)
    return {"video": video.name, "info": info, "idle": idle, "rows": rows, "verdict": verdict(rows, idle)}


def report(res: dict) -> str:
    """Text to read or to paste into a chat."""
    i, idle = res["info"], res["idle"]
    lines = [f"ttcut Geschwindigkeitstest: {res['video']}, {i['width']}x{i['height']}, {i['fps']:.2f} Bilder/s, {i['codec']}",
             "Grafikkarte: " + (idle["name"] + ", vorher: " + ", ".join(f"{k} {v}" for k, v in idle.items() if k != "name")
                                if idle else "nvidia-smi nicht gefunden"), ""]
    for r in res["rows"].values():
        if "error" in r:
            lines.append(f"{r['label']:<45} FEHLER: {r['error']}")
        else:
            lines.append(f"{r['label']:<45} {r['speed']:5.2f}x  {r['speed'] * i['fps']:4.0f} Bilder/s  "
                         + "  ".join(f"{k} {r[k]}" for k in ("encoder", "decoder", "gpu", "clock") if k in r))
    return "\n".join([*lines, "", *res["verdict"]]) + "\n"


def last_burn(jsonl: Path) -> str:
    """How the scoreboard was burnt in in the last run, from its debug log."""
    encoder = gpu = speed = None
    try:
        with jsonl.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                if '"start"' not in line and '"burn_gpu"' not in line and '"encode"' not in line:
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("event") == "start":
                    encoder, gpu, speed = (ev.get("args") or {}).get("encoder"), None, None
                elif ev.get("event") == "burn_gpu":
                    gpu = ev
                elif ev.get("event") == "progress" and ev.get("phase") == "encode":
                    speed = ev.get("realtime") or speed
    except OSError:
        return "noch kein Lauf mit dieser Ausgabedatei"
    if gpu is None and speed is None:
        return "ohne Scoreboard, nichts eingebrannt"
    way = ("ganz auf der Grafikkarte" if gpu["ok"] else f"über den Prozessor, weil: {gpu['error']}") if gpu \
        else "über den Prozessor"
    return f"{encoder or '?'}, {way}" + (f", {speed:.2f}-fache Echtzeit" if speed else "")


def main() -> None:
    ap = argparse.ArgumentParser(description="Speed of decoding, encoding and the scoreboard on this computer")
    ap.add_argument("video", type=Path)
    ap.add_argument("--encoder", default="h264_nvenc")
    ap.add_argument("--scoreboard-width", type=float, default=0.35)
    ap.add_argument("--seconds", type=float, default=15.0)
    a = ap.parse_args()
    print(report(run(a.video, a.encoder, a.scoreboard_width, seconds=a.seconds,
                     on_case=lambda c: print(f"… {c['label']}", flush=True))))


if __name__ == "__main__":
    main()
