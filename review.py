#!/usr/bin/env python3
"""Local web page to correct the detected rallies ("Schnitt pruefen").

Used by `ttcut.py review`. Serves one page on 127.0.0.1 with a small copy of
each video (browsers cannot play or seek 4K camera files smoothly), a timeline
with the detected rallies and keys to correct them. Only the standard library
and ffmpeg are needed; nothing leaves the computer. Every request needs the
random token from the start address.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import typing  # noqa: F401 - before the threads start: dataclasses in one of them trips over it while another one is loading it
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

NO_WINDOW = {"creationflags": 0x08000000} if os.name == "nt" else {}   # CREATE_NO_WINDOW


def proxy_path(video: Path) -> Path:
    return video.with_suffix(".ttcut.proxy1080.mp4")


def copy_ways(hwaccel: list[str], encoder: str) -> list[tuple[str, list[str], list[str]]]:
    """How to make the small copy, the fastest first: (name, input options,
    filter and encoder). With an NVIDIA card chosen for decoding or encoding
    the frames stay on it like in the burn-in; always H.264, which every
    browser plays."""
    nvenc = ["-c:v", "h264_nvenc", "-preset", "p1", "-rc", "vbr", "-cq", "28", "-b:v", "0", "-g", "30"]
    ways = []
    if encoder.endswith("_nvenc") or "cuda" in hwaccel:
        ways += [("ganz auf der Grafikkarte",
                  ["-init_hw_device", "cuda=gpu", "-filter_hw_device", "gpu", "-hwaccel", "cuda", "-hwaccel_device", "gpu",
                   "-hwaccel_output_format", "cuda", "-extra_hw_frames", "8"],
                  ["-vf", "scale_cuda=w='min(1920,iw)':h=-2:format=yuv420p", "-fpsmax", "60", *nvenc]),
                 ("auf der Grafikkarte, verkleinert vom Prozessor", hwaccel,
                  ["-vf", "scale='min(1920,iw)':-2:flags=fast_bilinear,format=yuv420p", "-fpsmax", "60", *nvenc])]
    # the CPU gets half the pictures of a 50 or 60 fps video
    cpu = ["-vf", "fps='source_fps/if(gt(source_fps,40),2,1)',scale='min(1920,iw)':-2:flags=fast_bilinear,format=yuv420p",
           "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26", "-g", "15"]
    if hwaccel:
        ways.append(("vom Prozessor, dekodiert auf der Grafikkarte", hwaccel, cpu))
    return [*ways, ("vom Prozessor", [], cpu)]


class Proxies:
    """Makes small copies in the background, one after the other, the video
    being looked at first. The browser plays the original; a copy is made only
    when asked for (button, or the browser cannot play the video) or to read
    the scoreboard, and is stopped when nobody needs it any more."""

    def __init__(self, items: list[dict], hwaccel: list[str], encoder: str = "libx264"):
        self.items, self.ways = items, copy_ways(hwaccel, encoder)
        self.progress = [1.0 if proxy_path(it["path"]).exists() else 0.0 for it in items]
        self.errors = [""] * len(items)
        self.speed: dict = {}                        # of the copy being made: video, fps, x (times realtime), left, all (seconds)
        self.wanted = 0
        self.asked: set[int] = set()
        self.board_needs = lambda i: False           # set by Boards
        self.proc: subprocess.Popen | None = None
        self.stopped = False
        threading.Thread(target=self.work, daemon=True).start()

    def ask(self, i: int, on: bool = True) -> None:
        if on:
            self.errors[i] = ""
            self.asked.add(i)
        else:
            self.asked.discard(i)

    def needed(self, i: int) -> bool:
        return self.progress[i] < 1 and not self.errors[i] and (i in self.asked or self.board_needs(i))

    def work(self) -> None:
        while not self.stopped:
            todo = [i for i in range(len(self.items)) if self.needed(i)]
            if not todo:
                time.sleep(0.3)
                continue
            i = self.wanted if self.wanted in todo else todo[0]
            for way in self.ways:                    # depends on the card, the driver, ffmpeg and the video
                err = self.encode(i, *way)
                if not err or self.stopped or not self.needed(i):
                    err = ""
                    break
                print(f"{self.items[i]['name']}: kleine Kopie {way[0]} geht nicht: {err}", file=sys.stderr)
            if err and not self.stopped:
                self.errors[i] = err
                print(f"{self.items[i]['name']}: small copy failed: {err}", file=sys.stderr)

    def encode(self, i: int, name: str, source: list[str], target: list[str]) -> str:
        video, dur = self.items[i]["path"], self.items[i]["duration"]
        out = proxy_path(video)
        part = out.with_name(out.name + ".part")
        print(f"kleine Kopie von {video.name} {name} …", file=sys.stderr)
        t0 = time.monotonic()
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-progress", "pipe:1", *source, "-i", str(video),
               "-map", "0:v:0", "-map", "0:a:0?", *target, "-c:a", "aac", "-b:a", "96k",
               "-ac", "2", "-movflags", "+faststart", "-f", "mp4", str(part)]
        tail: list[str] = []
        fps, first = 0.0, None
        try:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                         errors="replace", **NO_WINDOW)
            for line in self.proc.stdout:
                if not self.needed(i):
                    self.proc.terminate()
                    print(f"kleine Kopie von {video.name} abgebrochen", file=sys.stderr)
                    break
                m = re.match(r"out_time_us=(\d+)", line)
                if m:
                    now, at = time.monotonic(), int(m.group(1)) / 1e6
                    self.progress[i] = min(0.99, at / max(dur, 0.1))
                    if first is None and at > 0:
                        first = now, at              # opening the card and the file does not count
                    elif first and now - first[0] >= 1 and at > first[1]:
                        x = (at - first[1]) / (now - first[0])
                        rest = sum(it["duration"] for k, it in enumerate(self.items)
                                   if k != i and self.needed(k))
                        left = max(0.0, dur - at) / x
                        self.speed = {"video": i, "fps": round(fps), "x": round(x, 1), "left": round(left), "all": round(left + rest / x)}
                elif m := re.match(r"fps=\s*([\d.]+)", line):
                    fps = float(m.group(1))
                elif not re.match(r"\w+=", line):
                    tail = [*tail[-3:], line.strip()]
            self.proc.stdout.close()
            rc = self.proc.wait()
        except OSError as e:
            rc, tail = 1, [str(e)]
        self.speed = {}
        if rc == 0:
            os.replace(part, out)
            video.with_suffix(".ttcut.proxy.mp4").unlink(missing_ok=True)   # 540p copy of older versions
            self.progress[i] = 1.0
            sec = max(0.1, time.monotonic() - t0)
            print(f"kleine Kopie von {video.name} fertig nach {sec:.0f} s ({dur / sec:.1f}× Echtzeit)", file=sys.stderr)
            return ""
        part.unlink(missing_ok=True)
        self.progress[i] = 0.0
        return " ".join(tail) or f"ffmpeg code {rc}"

    def stop(self) -> None:
        self.stopped = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait()


BOARD_VERSION = 7              # 6: a board seen from the side was read from the upper half of its digits


def board_path(video: Path) -> Path:
    return video.with_suffix(".ttcut.board.json")


class Boards:
    """Reads the scoreboard standing in the hall (board.py) in the background.
    The corners marked in one video are used for the others too, until they
    are marked there as well. search: look for the board where nothing is
    marked yet; a removed or not found board is remembered as {"none": true}.
    ready: called when a board was read or taken away."""

    def __init__(self, items: list[dict], proxies: Proxies, search: bool = False):
        self.items, self.proxies, self.ready = items, proxies, lambda: None
        self.queue: list[int] = []
        self.wake = threading.Condition()
        self.running: int | None = None          # video whose board is being searched or read
        for k, it in enumerate(items):
            it["board"] = None
            try:
                b = json.loads(board_path(it["path"]).read_text(encoding="utf-8"))
                if "points" in b and b.get("version") == BOARD_VERSION:
                    it["board"] = b
                elif "points" in b:
                    own = bool(b.get("own"))
                    it["board"] = {"quad": b["quad"] if own or not search else None, "own": own, "status": "wartet",
                                   **{k: b[k] for k in ("left",) if k in b}}
                    self.queue.append(k)
                elif search and b.get("none") and b.get("version") != BOARD_VERSION:
                    raise ValueError("not found by an older version: search again")
            except (OSError, ValueError, KeyError):
                if search:
                    it["board"] = {"quad": None, "own": False, "status": "wird gesucht"}
                    self.queue.append(k)
        proxies.board_needs = self.waiting
        threading.Thread(target=self.work, daemon=True).start()

    def waiting(self, i: int) -> bool:
        with self.wake:
            return i in self.queue

    def mark(self, i: int, quad: list[list[float]]) -> None:
        with self.wake:
            self.drop([k for k, it in enumerate(self.items) if k == i or not (it["board"] or {}).get("own")])
            for k, it in enumerate(self.items):
                if k == i or not (it["board"] or {}).get("own"):
                    it["board"] = {"quad": quad, "own": k == i, "status": "wartet"}
                    if k in self.queue:
                        self.queue.remove(k)
                    self.queue.append(k)
            self.queue.sort(key=lambda k: k != i)
            self.wake.notify()

    def drop(self, videos) -> None:
        """What is still being worked out for one of these videos is not wanted any more."""
        if self.running in videos:
            import board
            board.halt.set()

    def stop_search(self) -> None:
        """There is no scoreboard: stop looking for one, in all videos."""
        with self.wake:
            ks = [k for k, it in enumerate(self.items) if it["board"] and not it["board"]["quad"]
                  and it["board"].get("status") in ("wartet", "wird gesucht")]
            for k in ks:
                self.forget(k)
                self.items[k]["board"] = {"none": True, "quad": None, "own": False, "status": "nicht gesucht"}

    def set_left(self, i: int, left: str) -> None:
        """Who has the left number, needed when the set result is not known."""
        if left not in ("top", "bottom"):
            raise ValueError("left")
        with self.wake:
            b = self.items[i]["board"]
            if not b or b.get("status") or "points" not in b:
                raise ValueError("Tafel ist noch nicht gelesen")
            b["left"] = left
            board_path(self.items[i]["path"]).write_text(json.dumps(b), encoding="utf-8")

    def forget(self, i: int) -> None:
        with self.wake:
            self.drop([i])
            self.items[i]["board"] = None
            if i in self.queue:
                self.queue.remove(i)
            board_path(self.items[i]["path"]).write_text(
                json.dumps({"none": True, "version": BOARD_VERSION}), encoding="utf-8")
        self.ready()

    def work(self) -> None:
        from board import Kind, Stopped, find_board, halt, misfit, read_marked, try_board
        while True:
            with self.wake:
                self.running = None
                for k in [k for k in self.queue if self.proxies.errors[k]]:
                    self.queue.remove(k)
                    self.items[k]["board"]["status"] = "nicht gelesen: die kleine Kopie fehlt"
                ready = [k for k in self.queue if self.proxies.progress[k] >= 1]
                if not ready:
                    self.wake.wait(1 if self.queue else None)
                    continue
                i = ready[0]
                self.queue.remove(i)
                self.running = i
                halt.clear()
                it = self.items[i]
                job = it["board"]
                job["status"] = "wird gelesen" if job["quad"] else "wird gesucht"
                known = [(o["board"]["quad"], Kind(*o["board"]["kind"])) for o in self.items if o["board"] and "points" in o["board"]]
            try:
                small, quad, several = proxy_path(it["path"]), job["quad"], not it.get("one_set")
                if not quad:                             # first where it stands in another video
                    res = next((r for q, k in known[-1:] if (r := try_board(small, q, it["size"], it["results"], several=several,
                                                                            kinds=[k, k._replace(white=not k.white)]))
                                and misfit(r, it["results"]) <= 3), None)
                    res = res or find_board(small, it["size"], it["duration"], it["results"], several)
                else:
                    res = read_marked(small, quad, it["size"], it["duration"], it["results"], several)
                if res:
                    new = {"version": BOARD_VERSION, "own": job["own"], "status": "", **res,
                           **{k: job[k] for k in ("left",) if k in job and res["sets"] == 1}}
                elif quad and job["own"]:
                    new = {"quad": quad, "own": True, "status": "nicht lesbar. Bitte nur die beiden großen Zahlen "
                                                                "eng umranden, nicht die ganze Tafel"}
                else:
                    new = {"none": True, "quad": None, "own": False, "status": "nicht gefunden"}
            except Stopped:
                continue
            except Exception as e:  # noqa: BLE001 - the review works without the board
                print(f"{it['name']}: scoreboard not read: {e}", file=sys.stderr)
                new = {"quad": job["quad"], "own": job["own"], "status": f"nicht gelesen: {e}"}
            with self.wake:
                if it["board"] is job:                   # not marked again in the meantime
                    it["board"] = new
                    if not new["status"] or new.get("none"):
                        try:
                            keep = {"none": True, "version": BOARD_VERSION} if new.get("none") else new
                            board_path(it["path"]).write_text(json.dumps(keep), encoding="utf-8")
                        except OSError as e:
                            print(f"{it['name']}: scoreboard not saved: {e}", file=sys.stderr)
            self.ready()


class Guesser:
    """Works out the score (points.py) in the background, again after every
    correction. `solve` gets the rallies of all videos."""

    def __init__(self, items: list[dict], solve):
        self.items, self.solve = items, solve
        self.state: dict = {"status": "wird berechnet"} if solve else {}
        self.lock = threading.Lock()
        self.wake = threading.Event()
        if solve:
            self.wake.set()
            threading.Thread(target=self.work, daemon=True).start()

    def again(self) -> None:
        if self.solve:
            with self.lock:
                self.state = {**self.state, "status": "wird berechnet"}
                self.wake.set()

    def fix(self, i: int, t: float, side: str | None = None, score: tuple[int, int] | None = None,
            stood: tuple[int, int] | None = None, moved: tuple[int, int] = (0, 0),
            begin: bool = False) -> None:
        """The winner of the rally at t or the score after it (first who starts
        the set near), neither: guess both again. stood: the score before this
        rally, which was watched and seen to be right, so that nothing before it
        changes any more. moved: how the score after this rally changes; what
        was only seen later in the set moves along, what was typed in stays.
        What is typed last counts: older scores that contradict it are dropped.
        begin: the score is the one before this rally, the first of its set in the video."""
        from points import over, possible, read_begins, read_scores, read_winners, write_by_hand
        if side not in ("near", "far", None):
            raise ValueError("side")
        for s in (score, stood):
            if s and not possible(*s):
                raise ValueError(f"{max(s)}:{min(s)} gibt es in einem Satz nicht")
        v, played = self.items[i]["path"], [r for r in self.items[i]["rallies"] if not (len(r) > 2 and r[2])]
        n = next((n for n, r in enumerate(played) if r[0] <= t <= r[1]), None)
        if n is None:
            raise ValueError("hier ist kein Ballwechsel")
        if begin and (not score or over(*score)):
            raise ValueError("so kann ein Satz nicht beginnen")
        if begin:                                # the first rally of the set, also if it is not counted as a point
            first = self.around(i, t)[0]
            n = next((k for k, r in enumerate(played) if r[0] >= first - 0.1), n)
        r, before = played[n], played[n - 1] if n else None
        late = 0.05                              # like stands() in points.py: a score belongs to the last rally that began before it
        after = played[n + 1][0] + late if n + 1 < len(played) else float("inf")
        fits = lambda k, s, at, x, y: s[0] <= x and s[1] <= y if k < at else s[0] >= x and s[1] >= y
        with self.lock:
            a, b = self.around(i, t)
            wins = {k: s for k, s in read_winners(v).items() if not r[0] <= k <= r[1] or score}
            begins = read_begins(v)
            typed, seen = ({k: s for k, s in read_scores(v, kind).items() if begin or not r[0] + late < k <= after} for kind in (True, False))
            since = r[0] if begin else after
            fixed = min((k for k in typed if since < k <= b), default=b)
            for k in [k for k in seen if since < k <= b and k < fixed]:      # up to the next score typed in
                x, y = seen.pop(k)
                if (side or score) and possible(x + moved[0], y + moved[1]):
                    seen[k] = (x + moved[0], y + moved[1])
            if begin:
                begins = {k: s for k, s in begins.items() if not a <= k <= b}
                begins[round(r[0], 2)] = score
                typed = {k: s for k, s in typed.items() if not a <= k <= b or fits(k, s, r[0], *score)}
            elif score:
                typed = {k: s for k, s in typed.items() if not a <= k <= b or fits(k, s, r[1], *score)}
                typed[round(r[1], 2)] = score
            elif side:
                wins[round((r[0] + r[1]) / 2, 2)] = side
            if stood and before and before[1] > a and not any(before[0] + late < k <= r[0] + late for k in typed):
                seen = {k: s for k, s in seen.items() if not before[0] + late < k <= r[0] + late}
                seen[round(before[1], 2)] = stood
            seen = {k: s for k, s in seen.items() if not a <= k <= b or all(fits(q, o, k, *s) for q, o in typed.items() if a <= q <= b)}
            write_by_hand(v, wins, typed, seen, begins)
        self.again()

    def divide(self, i: int, t: float, on: bool) -> None:
        """A new set begins with the rally at t, or certainly not. Scores
        entered from there to the end of the set belonged to another set."""
        from points import read_begins, read_breaks, read_scores, read_winners, write_by_hand
        v, played = self.items[i]["path"], [r for r in self.items[i]["rallies"] if not (len(r) > 2 and r[2])]
        r = next((r for r in played if r[0] <= t <= r[1]), None)
        if r is None:
            raise ValueError("hier ist kein Ballwechsel")
        if r is played[0]:
            raise ValueError("mit dem ersten Ballwechsel beginnt immer ein Satz")
        before = played[played.index(r) - 1]
        with self.lock:
            breaks = {k: x for k, x in read_breaks(v).items() if not before[1] < k <= r[1]}
            end = min([self.around(i, t)[1], *(k for k, x in breaks.items() if x and k > r[1])])
            old = lambda k: r[0] + 0.05 < k <= end
            typed, seen = ({k: s for k, s in read_scores(v, kind).items() if not old(k)} for kind in (True, False))
            begins = {k: s for k, s in read_begins(v).items() if not r[0] - 0.1 <= k < end - 0.1}
            breaks[round((r[0] + r[1]) / 2, 2)] = on
            write_by_hand(v, read_winners(v), typed, seen, begins, breaks)
        self.again()

    def around(self, i: int, t: float) -> tuple[float, float]:
        """From where to where the set at t goes."""
        starts = [s["begins_at"] for s in self.state.get("sets", []) if s["video"] == i]
        return max([a for a in starts if a <= t], default=0.0), min([a for a in starts if a > t], default=float("inf"))

    def work(self) -> None:
        while True:
            self.wake.wait()
            self.wake.clear()
            try:
                g = self.solve([list(it["rallies"]) for it in self.items])
                new = {"status": "", "colors": g.get("colors"), "named": bool(g["sets"] and g["sets"][0]["seq"]), "notes": g["notes"],
                       "boards": [(g.get("boards") or {}).get(str(it["path"])) for it in self.items], "sets": [
                    {"video": next(k for k, it in enumerate(self.items) if str(it["path"]) == q["video"]),
                     "score": q["score"], "set_no": q["set_no"], "points": q["points"], "x_top": q["x_top"], "start": q["start"], "begins_at": q["begins_at"]} for q in g["sets"]]}
            except (Exception, SystemExit) as e:  # noqa: BLE001 - the review works without it
                print(f"score not worked out: {e}", file=sys.stderr)
                new = {"status": f"nicht berechnet: {e}"}
            with self.lock:
                if not self.wake.is_set():
                    self.state = new


class Follower:
    """Follows the ball (ball.py) in the background when the score is guessed,
    at the start and in rallies that were added or moved. `follow` gets the
    rallies of the videos and returns how many videos it did something for."""

    def __init__(self, items: list[dict], follow, again):
        self.items, self.follow, self.again = items, follow, again
        self.state: dict = {}                    # while it runs: share done, seconds left
        self.halt, self.wake = threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self.work, daemon=True)
        if follow:
            self.wake.set()
            self.thread.start()

    def look(self) -> None:
        self.wake.set()

    def videos(self) -> dict:
        """Their rallies. Not where a scoreboard was read for the only set and
        fits: it tells the winners. With several sets the ball has to tell
        whose number is the left one."""
        from points import board_fits
        told = lambda b, rs: b and "points" in b and b.get("sets", 1) == 1 and board_fits(b, [r[:2] for r in rs if not (len(r) > 2 and r[2])])[0]
        return {it["path"]: list(it["rallies"]) for it in self.items if not told(it["board"], it["rallies"])}

    def stop(self, leave: bool) -> None:
        """leave: what is done counts, and cutting does not go on with the rest"""
        self.halt.set()
        self.wake.set()
        if self.follow and self.thread.is_alive():
            self.thread.join(10)
        if self.follow and leave:
            self.follow(self.videos(), leave=True)
            self.again()

    def report(self, share: float, left: float | None) -> None:
        self.state = {"share": round(share, 3), "left": None if left is None else round(left)}

    def work(self) -> None:
        while not self.halt.is_set():
            self.wake.wait()
            self.wake.clear()
            if self.halt.is_set():
                break
            try:
                if self.follow(self.videos(), report=self.report, stop=self.halt, ready=lambda v: self.again()):
                    self.wake.set()              # corrected in the meantime?
            except Exception as e:  # noqa: BLE001 - the winners are guessed from the poses then
                print(f"Ball nicht verfolgt: {e}", file=sys.stderr)
            self.state = {}


def clean_quad(raw) -> list[list[float]]:
    q = [[float(x), float(y)] for x, y in raw]
    if len(q) != 4 or not all(0 <= c <= 1 for p in q for c in p):
        raise ValueError("vier Ecken im Bild erwartet")
    (ax, ay), (bx, by), (cx, cy), (dx, dy) = q
    turns = [(bx - ax) * (cy - by) - (by - ay) * (cx - bx), (cx - bx) * (dy - cy) - (cy - by) * (dx - cx),
             (dx - cx) * (ay - dy) - (dy - cy) * (ax - dx), (ax - dx) * (by - ay) - (ay - dy) * (bx - ax)]
    if min(turns) <= 1e-6:
        raise ValueError("Ecken bitte der Reihe nach: links oben, rechts oben, rechts unten, links unten")
    return q


def clean_rallies(raw, duration: float) -> list[tuple[float, float, bool]]:
    """Sorted, inside the video, not overlapping; raises ValueError on nonsense."""
    out: list[tuple[float, float, bool]] = []
    for a, b, let in sorted((float(r[0]), float(r[1]), len(r) > 2 and bool(r[2])) for r in raw):
        if not (a == a and b == b):
            raise ValueError("not a number")
        a, b = max(0.0, a, out[-1][1] if out else 0.0), min(duration, b)
        if b - a >= 0.1:
            out.append((round(a, 2), round(b, 2), let))
    return out


def serve(items: list[dict], save, hwaccel: list[str], open_browser: bool = True, port: int = 0,
          find_board: bool = False, solve=None, encoder: str = "libx264", follow=None) -> str:
    """Run the page until the user is finished; returns 'cut' or 'close'.
    save(index, rallies, done) stores the corrections of one video."""
    token = secrets.token_urlsafe(16)
    proxies = Proxies(items, hwaccel, encoder)
    boards = Boards(items, proxies, find_board)
    guesser = Guesser(items, solve)
    follower = Follower(items, follow, guesser.again)
    boards.ready = lambda: (guesser.again(), follower.look())
    result = {"action": "close"}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def allowed(self, url) -> bool:
            ok = secrets.compare_digest(parse_qs(url.query).get("k", [""])[0].encode(), token.encode())
            if not ok:
                self.reply(403, b"forbidden", "text/plain")
            return ok

        def reply(self, code: int, body: bytes, ctype: str = "application/json", headers=()) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            for k, v in headers:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def json(self, data, code: int = 200) -> None:
            self.reply(code, json.dumps(data, ensure_ascii=False).encode())

        def do_GET(self):
            url = urlparse(self.path)
            if not self.allowed(url):
                return
            if url.path == "/":
                self.reply(200, PAGE.encode(), "text/html; charset=utf-8")
            elif url.path == "/state":
                self.json([{k: v for k, v in it.items() if k != "path"} for it in items])
            elif url.path == "/progress":
                want = parse_qs(url.query).get("want", ["0"])[0]
                if want.isdigit() and int(want) < len(items):
                    proxies.wanted = int(want)
                self.json({"progress": proxies.progress, "speed": proxies.speed, "copy": [proxies.needed(k) for k in range(len(items))], "errors": proxies.errors,
                           "boards": [it["board"] for it in items], "guess": guesser.state, "ball": follower.state})
            elif m := re.fullmatch(r"/video/(\d+)", url.path):
                i = int(m.group(1))
                path = items[i]["path"] if i < len(items) else None
                if path and "copy" in parse_qs(url.query):
                    path = proxy_path(path)
                if path and path.exists():
                    self.video(path)
                else:
                    self.reply(404, b"", "text/plain")
            else:
                self.reply(404, b"", "text/plain")

        def video(self, path: Path) -> None:
            size = path.stat().st_size
            start, end, code = 0, size - 1, 200
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if m and (m.group(1) or m.group(2)):
                code = 206
                if m.group(1):
                    start = int(m.group(1))
                    end = min(size - 1, int(m.group(2))) if m.group(2) else size - 1
                else:
                    start = max(0, size - int(m.group(2)))
                if start > end:
                    self.reply(416, b"", "text/plain", [("Content-Range", f"bytes */{size}")])
                    return
            self.send_response(code)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            try:
                with path.open("rb") as f:
                    f.seek(start)
                    left = end - start + 1
                    while left > 0 and (buf := f.read(min(1 << 18, left))):
                        self.wfile.write(buf)
                        left -= len(buf)
            except (ConnectionError, TimeoutError):
                self.close_connection = True          # the player jumped somewhere else

        def do_POST(self):
            url = urlparse(self.path)
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if not self.allowed(url):
                return
            try:
                data = json.loads(body)
                if url.path == "/save":
                    i = int(data["video"])
                    if not 0 <= i < len(items):
                        raise ValueError("no such video")
                    rallies = clean_rallies(data["rallies"], items[i]["duration"])
                    with lock:
                        save(i, rallies, bool(data["done"]))
                        moved = rallies != items[i]["rallies"]
                        items[i].update(rallies=rallies, done=bool(data["done"]))
                    if moved:
                        guesser.again()
                        follower.look()
                    self.json({"ok": True})
                elif url.path == "/copy":
                    i = int(data["video"])
                    if not 0 <= i < len(items):
                        raise ValueError("no such video")
                    proxies.ask(i, not data.get("stop"))
                    self.json({"ok": True})
                elif url.path == "/board":
                    i = int(data["video"])
                    if not 0 <= i < len(items):
                        raise ValueError("no such video")
                    if data.get("stop"):
                        boards.stop_search()
                    elif "left" in data:
                        boards.set_left(i, data["left"])
                    elif data["quad"] is None:
                        boards.forget(i)
                    else:
                        boards.mark(i, clean_quad(data["quad"]))
                    self.json({"ok": True})
                elif url.path == "/winner" and solve:
                    i = int(data["video"])
                    if not 0 <= i < len(items):
                        raise ValueError("no such video")
                    x = data.get("score")
                    y, d = data.get("stood"), data.get("moved") or (0, 0)
                    guesser.fix(i, float(data["t"]), data.get("side"), (int(x[0]), int(x[1])) if x else None,
                                (int(y[0]), int(y[1])) if y else None, (int(d[0]), int(d[1])), bool(data.get("begin")))
                    self.json({"ok": True})
                elif url.path == "/break" and solve:
                    i = int(data["video"])
                    if not 0 <= i < len(items):
                        raise ValueError("no such video")
                    guesser.divide(i, float(data["t"]), bool(data["on"]))
                    self.json({"ok": True})
                elif url.path == "/ball":
                    follower.stop(True)
                    self.json({"ok": True})
                elif url.path == "/finish":
                    result["action"] = "cut" if data.get("cut") else "close"
                    self.json({"ok": True})
                    threading.Thread(target=server.shutdown, daemon=True).start()
                else:
                    self.reply(404, b"", "text/plain")
            except (ValueError, KeyError, TypeError, IndexError) as e:
                self.json({"error": f"ungültige Daten: {e}"}, 400)
            except OSError as e:
                self.json({"error": str(e)}, 500)

    class Server(ThreadingHTTPServer):
        def handle_error(self, request, client_address):
            if not isinstance(sys.exc_info()[1], ConnectionError):   # the browser hanging up is normal
                super().handle_error(request, client_address)

    server = Server(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    address = f"http://127.0.0.1:{server.server_port}/?k={token}"
    print(f"Schnitt prüfen: {address}", flush=True)
    if open_browser:
        webbrowser.open(address)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        follower.stop(result["action"] == "cut")
        proxies.stop()
        server.server_close()
    return result["action"]


PAGE = r"""<!DOCTYPE html>
<html lang="de"><head><meta charset="utf-8"><title>Schnitt prüfen</title>
<style>
:root{--bg:#17191c;--panel:#22252a;--line:#3a3f47;--fg:#e8e8e6;--mut:#a2a8b0;--ral:#3f9b6c;--sel:#e0a93b;--head:#f2f2f2;--warn:#e07a5f;--let:#7d8fb3}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 "Segoe UI",system-ui,sans-serif;height:100vh;display:flex;flex-direction:column}
button{background:var(--panel);color:var(--fg);border:1px solid var(--line);border-radius:5px;padding:5px 10px;font:inherit;cursor:pointer}
button:hover{border-color:var(--mut)} button:focus-visible{outline:2px solid var(--sel)}
button.main{background:#2c6b4a;border-color:var(--ral)}
kbd{background:#0e0f11;border:1px solid var(--line);border-radius:3px;padding:0 5px;font:12px Consolas,monospace;margin-right:3px}
header,.bar{display:flex;gap:8px;align-items:center;padding:8px 12px;flex-wrap:wrap}
#tabs{display:flex;gap:6px;flex:1;flex-wrap:wrap} #tabs button.on{border-color:var(--sel)}
main{flex:1;min-height:0;display:flex;gap:12px;padding:0 12px}
#stage{flex:1;min-width:0;position:relative;background:#000;display:flex;align-items:center;justify-content:center}
video{width:100%;height:100%;object-fit:contain}
#mark{position:absolute;inset:0;width:100%;height:100%;display:none;background:none;cursor:crosshair;border-radius:0}
#wait{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;background:#000c;text-align:center;padding:20px}
aside{width:270px;overflow:auto;background:var(--panel);padding:10px 12px;border-radius:5px}
aside h2{font-size:13px;margin:10px 0 4px;color:var(--mut);font-weight:600} aside h2:first-child{margin-top:0}
.keys div{display:flex;justify-content:space-between;gap:8px;margin:3px 0}
#spots button{display:block;width:100%;text-align:left;margin:3px 0;padding:3px 8px;font-size:13px}
canvas{display:block;width:100%;background:var(--panel);border-radius:4px;touch-action:none}
#score{display:none;align-items:center;justify-content:center;gap:14px;padding:8px 12px 0;flex-wrap:wrap}
#score .who{display:flex;align-items:center;gap:8px} #score .name{font-size:17px;font-weight:600;padding:4px 12px;border-radius:5px;border:1px solid #fff5;max-width:300px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#score .num{font:700 52px/1 "Segoe UI",system-ui,sans-serif;min-width:66px;text-align:center;font-variant-numeric:tabular-nums} #score.edit .num{color:var(--sel)}
#score .pm{font-size:20px;line-height:1;padding:7px 12px} #scinfo{color:var(--mut);min-width:190px} #scinfo b{color:var(--fg)}
#point{display:flex;align-items:center;gap:6px;min-width:300px} #point button{border:2px solid transparent;opacity:.4} #point button.on{opacity:1;border-color:#fff;font-weight:600} #point button:hover{opacity:1}
#lines{padding:8px 12px 0} #zoom{height:96px;margin-top:6px} #all{height:34px;cursor:pointer}
#speed{position:relative} #rates{display:none;position:absolute;left:0;bottom:100%;flex-direction:column;background:var(--panel);border:1px solid var(--line);border-radius:5px;z-index:5;min-width:100%}
#speed:hover #rates,#speed:focus-within #rates{display:flex} #speed.shut #rates{display:none} #rates button{border:0;border-radius:0;text-align:left} #rates button:hover{background:var(--line)} #rates button.on{color:var(--sel)}
#count.off{color:var(--warn)} #msg{color:var(--mut)} #msg.err{color:var(--warn);font-weight:600}
#time{font:15px Consolas,monospace;min-width:110px} .grow{flex:1}
</style></head><body>
<header><div id="tabs"></div>
<button id="close">Schließen ohne Schneiden</button><button id="cut" class="main">Fertig, Video schneiden</button></header>
<main><div id="stage"><video id="v" preload="auto"></video><canvas id="mark"></canvas><div id="wait"></div></div>
<aside><div id="ball" style="display:none"><h2>Ball</h2><span></span> <button title="Was schon verfolgt ist, zählt. Der Rest bleibt aus der Haltung der Spieler geschätzt, auch beim Schneiden">Abbrechen</button></div><h2>Tasten</h2><div class="keys">
<div><span>Abspielen / Pause</span><span><kbd>Leer</kbd></span></div>
<div><span>1 s zurück / vor</span><span><kbd>←</kbd><kbd>→</kbd></span></div>
<div><span>Fein (0,1 s)</span><span><kbd>Umschalt</kbd>+<kbd>←</kbd><kbd>→</kbd></span></div>
<div><span>Voriger / nächster Schnitt</span><span><kbd>P</kbd><kbd>N</kbd></span></div>
<div><span>Ballwechsel beginnt hier</span><span><kbd>A</kbd></span></div>
<div><span>Ballwechsel geht bis hier</span><span><kbd>E</kbd></span></div>
<div><span>Neuer Ballwechsel ab hier</span><span><kbd>I</kbd></span></div>
<div><span>Hier teilen</span><span><kbd>T</kbd></span></div>
<div><span>Netzangabe (nicht schneiden)</span><span><kbd>L</kbd></span></div>
<div class="gkey" style="display:none"><span>Punkt für links / rechts</span><span><kbd>1</kbd><kbd>2</kbd></span></div>
<div class="gkey" style="display:none"><span>Punkt für den anderen</span><span><kbd>G</kbd></span></div>
<div class="gkey" style="display:none"><span>Neuer Satz ab hier / doch nicht</span><span><kbd>W</kbd></span></div>
<div><span>Markierten löschen</span><span><kbd>Entf</kbd></span></div>
<div><span>Rückgängig</span><span><kbd>Strg</kbd>+<kbd>Z</kbd></span></div>
<div><span>Pausen überspringen</span><span><kbd>V</kbd></span></div>
<div><span>Tempo weiterschalten (1× bis 3×)</span><span><kbd>S</kbd></span></div></div>
<h2>Video</h2><div id="src"></div><button id="bplay"></button> <button id="bcopy" title="1080p, spart Rechenleistung beim Abspielen und ist klein genug zum Verschicken. Liegt neben dem Video als .ttcut.proxy1080.mp4"></button>
<h2>Anzeigetafel</h2><div id="board"></div><div id="who"></div><button id="bmark">Tafel markieren…</button> <button id="bdel">Entfernen</button> <button id="bstop" title="Gilt für alle Videos des Spiels">Keine Tafel im Bild: Suche abbrechen</button>
<div id="gbox" style="display:none"><h2>Geschätzter Spielstand</h2><div id="guess"></div></div>
<h2>Stellen zum Anschauen</h2><div id="spots"></div></aside></main>
<div id="score"><div id="scinfo"></div>
<div class="who"><span class="name"></span><button class="pm" title="1 Punkt weniger">−</button><span class="num"></span><button class="pm" title="1 Punkt mehr">+</button></div>
<span class="num" style="min-width:0">:</span>
<div class="who"><button class="pm" title="1 Punkt weniger">−</button><span class="num"></span><button class="pm" title="1 Punkt mehr">+</button><span class="name"></span></div>
<div id="point"><span id="ptext"></span><button></button><button></button><button id="pdel" title="Von Hand Eingetragenes für diesen Ballwechsel entfernen">zurück</button></div>
<button id="newset" title="Taste W. Stände, die ab hier schon eingetragen waren, werden verworfen; wer die Ballwechsel gewonnen hat, bleibt."></button></div>
<div id="lines"><canvas id="all"></canvas><canvas id="zoom"></canvas></div>
<div class="bar"><span id="time"></span><button id="play">Abspielen</button><button id="skip">Pausen überspringen: aus</button>
<span id="speed"><button id="rate" aria-haspopup="true">Tempo: 1×</button><span id="rates"></span></span><span id="count"></span><span class="grow"></span><span id="msg"></span>
<button id="reset">Auf Erkennung zurücksetzen</button>
<label><input type="checkbox" id="done"> Video ist geprüft (zum Lernen verwenden)</label></div>
<script>
"use strict";
const $=id=>document.getElementById(id), K=new URLSearchParams(location.search).get("k"), v=$("v");
const api=(p,q="")=>p+"?k="+encodeURIComponent(K)+q;
let vids=[],n=-1,sel=-1,ready=[],skip=false,drag=null,timer=null,pending=new Map(),closed=false;
const W=()=>vids[n], R=()=>W().rallies, SPAN=30;
const fmt=t=>Math.floor(t/60)+":"+(t%60).toFixed(1).padStart(4,"0");
function say(t,err){$("msg").textContent=t;$("msg").className=err?"err":""}
function clamp(x,a,b){return Math.max(a,Math.min(b,x))}
function at(t){return R().findIndex(r=>r[0]<=t&&t<=r[1])}
function remember(){W().undo.push(JSON.stringify(R()));if(W().undo.length>200)W().undo.shift()}
function changed(){const r=R()[sel];R().sort((a,b)=>a[0]-b[0]);sel=R().indexOf(r);queueSave();info()}
function queueSave(){pending.set(n,true);clearTimeout(timer);timer=setTimeout(()=>flush(),400);say("speichert …")}
let chain=Promise.resolve();
function flush(){clearTimeout(timer);const todo=[...pending.keys()];pending.clear();
  chain=chain.then(async()=>{let ok=true;for(const i of todo){try{
    const a=await fetch(api("/save"),{method:"POST",body:JSON.stringify({video:i,rallies:vids[i].rallies,done:vids[i].done})});
    if(!a.ok)throw new Error((await a.json()).error||a.status)}
    catch(e){ok=false;pending.set(i,true);say("Nicht gespeichert: "+e.message,true)}}
    if(ok&&todo.length&&!pending.size){say("gespeichert");if(G.status!==undefined)progress()}return ok&&!pending.size});return chain}
const num=w=>w.rallies.filter(r=>!r[2]).length;
function info(){const c=num(W()),p=W().points,l=R().length-c;$("count").textContent=c+" Ballwechsel"+(p==null?"":" / "+p+" Punkte")+(l?" + "+l+(l>1?" Netzangaben":" Netzangabe"):"");
  $("count").className=p!=null&&c!==p?"off":"";$("done").checked=W().done;tabs();spots()}
function tabs(){$("tabs").replaceChildren(...vids.map((w,i)=>{const b=document.createElement("button");
  b.textContent=(w.done?"✓ ":"")+w.name+(w.points!=null&&w.points!==num(w)?"  ("+num(w)+"/"+w.points+")":"");
  b.className=i===n?"on":"";b.onclick=()=>open_(i);return b}))}
// Points on the board; with several sets like split() in board.py: the last one of a set is often never turned
function played(b){if(!(b.sets>1))return b.points;const L=[];let q=null;
  const end=t=>{if(q){const x=Math.max(q[2],q[3]),y=Math.min(q[2],q[3]);if(x>=10&&x>y&&(x<11||x-y<2))L.push([q[1],t,q[2]+(q[2]>q[3]),q[3]+(q[3]>q[2])])}q=null};
  for(const p of b.points){if(!p[2]&&!p[3]){end(p[0]);continue}if(!q||q[2]+q[3]!==p[2]+p[3])L.push(p);q=p}end(1e9);return L}
// Scoreboard in the hall: match its points with the rallies, one by one in order. The umpire may turn
// the number long after the rally, even during the next one: the usual delay of this video costs nothing.
function align(){const b=W().board,P=b&&b.points&&played(b);if(!P)return null;const r=R().filter(x=>!x[2]);
  const lag=(x,p)=>p[0]>x[1]?p[0]-x[1]:p[1]<x[1]?p[1]-x[1]:0;let al=match(r,P,0,lag);
  for(let k=0;k<2;k++){const d=al.pairs.map(q=>lag(...q)).sort((x,y)=>x-y);if(d.length<4)break;al=match(r,P,Math.max(0,d[d.length>>1]),lag)}return al}
function match(r,P,usual,lag){const a=r.length,m=P.length;
  const c=Array.from({length:a+1},(_,i)=>Array.from({length:m+1},(_,j)=>i+j)),w=c.map(x=>x.map(()=>0));
  for(let i=0;i<=a;i++)for(let j=0;j<=m;j++){if(!i&&!j)continue;let best=1e9,how=0;
    if(i&&c[i-1][j]+10<best){best=c[i-1][j]+10;how=1} if(j&&c[i][j-1]+10<best){best=c[i][j-1]+10;how=2}
    if(i&&j){const x=r[i-1],p=P[j-1],l=lag(x,p);
      if(p[1]>=x[0]+1&&l<=30){const k=c[i-1][j-1]+Math.min(9,Math.abs(l-usual)*.5);if(k<=best){best=k;how=3}}}
    c[i][j]=best;w[i][j]=how}
  const extra=[],missing=[],pairs=[];for(let i=a,j=m;i||j;){const k=w[i][j];if(k===1)extra.push(r[--i]);else if(k===2)missing.push(P[--j]);else pairs.push([r[--i],P[--j]])}
  return{extra,missing,pairs}}
function spots(){const al=align(),b=W().board,off=al?al.extra.length+al.missing.length:0;
  const many=!!al&&b.sets>1,used=many&&G.boards&&G.boards[n],trust=used?used.used:al&&b.visible>=.25&&off<=Math.max(3,.3*al.pairs.length);W().trust=trust;
  // the board settles what the detector was unsure about: rallies with a point, and gaps without one
  const L=W().doubtful.filter(d=>!trust||(d.why.startsWith("vielleicht fehlt")?al.missing.some(p=>d.t>p[0]-20&&d.t<p[1]+5):
    !al.pairs.some(q=>q[0][0]-1<=d.t&&d.t<=q[0][1])));
  if(trust&&!guessing()){al.extra.forEach(r=>L.push({t:r[0],why:"Tafel: kein Punkt (Netzangabe?)",board:1}));
    al.missing.forEach(p=>L.push({t:p[0],why:"Tafel: "+p[2]+":"+p[3]+" ohne Ballwechsel",board:1}))}
  if(guessing())(G.notes||[]).forEach(q=>{const st=G.sets.find(s=>s.set_no===q.set);if(q.bad&&q.t!=null&&st&&st.video===n)L.push({t:q.t,why:"Punkte: "+q.text})});
  L.sort((x,y)=>x.t-y.t);W().spots=L;
  $("spots").replaceChildren(...L.map(d=>{const e=document.createElement("button");
    e.textContent=fmt(d.t)+"  "+d.why;e.onclick=()=>{seek(d.t-1.5);v.play().catch(()=>{})};return e}));
  if(!L.length)$("spots").textContent="keine";
  const S=searching(W());$("bstop").style.display=S?"":"none";$("bdel").style.display=b&&!b.none&&!S?"":"none";$("bmark").textContent=b&&b.points?"Neu markieren…":"Tafel markieren…";
  $("board").textContent=!b?"Steht im Bild eine Tafel, kann ttcut den Spielstand mitlesen.":b.status?"Tafel: "+b.status+(b.none?". Steht eine im Bild, bitte markieren.":b.status.startsWith("nicht")?".":" "):
    (many?b.sets+" Sätze mit "+played(b).length+" Punkten":b.points.length+" Punkte bis "+b.final[0]+":"+b.final[1])+" gelesen. "+
    (!trust?"Passt schlecht zu den Ballwechseln ("+off+" Abweichungen), deshalb zählt die Tafel nicht. Ist die falsche Stelle markiert, bitte neu markieren.":
      (many&&guessing()?"Der Spielstand kommt von der Tafel. ":"")+(off?"Abweichungen stehen unten.":"Passt zu allen Ballwechseln."));
  if(busy(W())){const e=document.createElement("span");e.id="dots";$("board").append(e);dots()}whoLeft()}
// . .. ... while the board is searched or read; by the clock, so that redrawing does not restart it
function dots(){const e=$("dots");if(e)e.textContent=".".repeat(1+Math.floor(Date.now()/500)%3)}
setInterval(dots,100);
// Score worked out from serves and changes of ends. A scoreboard that was read for the only set of a video counts
// more, unless it does not fit; with several sets it is part of the calculation
let following=false;
function showBall(b){following=b.share!==undefined;$("ball").style.display=following?"":"none";if(!following)return;
  $("ball").querySelector("span").textContent="Wird verfolgt, danach stimmen die Gewinner der Ballwechsel öfter: "+Math.floor(b.share*100)+" %"+(b.left==null?"":" · noch etwa "+about(b.left))}
async function stopBall(){try{await fetch(api("/ball"),{method:"POST",body:"{}"})}catch(x){}await progress()}
$("ball").lastChild.onclick=e=>{e.currentTarget.blur();stopBall()};
const about=q=>q<60?Math.max(1,q)+" s":Math.floor(q/60)+":"+String(q%60).padStart(2,"0")+" min";
let G={};const guessing=()=>G.sets&&!(W().board&&W().board.points&&!(W().board.sets>1)&&W().trust!==false);
const pointAt=r=>guessing()?G.sets.filter(s=>s.video===n).flatMap(s=>s.points).find(p=>p.start!=null&&p.start<(r[0]+r[1])/2&&(r[0]+r[1])/2<p.end):null;
const winner=p=>p.won?W().names[p.won==="T"?0:1]:p.side==="near"?"vorne":"hinten";
function showGuess(){[$("gbox"),...document.querySelectorAll(".gkey")].forEach(e=>e.style.display=G.status!==undefined?"":"none");const box=$("guess");
  if(G.status){box.textContent="Spielstand "+G.status+(G.status.startsWith("nicht")?"":" …");return}if(!G.sets)return;
  box.replaceChildren(...G.sets.map(s=>{const e=document.createElement("div");e.textContent="Satz "+s.set_no+": "+s.score[0]+":"+s.score[1];if(s.video===n)e.style.fontWeight=600;return e}),
    ...(G.notes||[]).filter(q=>q.t==null||!q.bad).map(q=>{const e=document.createElement("div");e.textContent=(q.set?"Satz "+q.set+": ":"")+q.text;e.style.cssText="margin-top:4px;color:var("+(q.bad?"--warn":"--mut")+")";return e}));
  const h=document.createElement("div");h.style.cssText="margin-top:4px;color:var(--mut)";h.textContent="Über jedem Ballwechsel steht, wer ihn gewonnen hat. „?“ ist unsicher. Stimmt etwas nicht: unter dem Video den Stand mit + und − richtigstellen oder den Punkt dem anderen geben."+(G.named?"":" Namen und Trikotfarben erscheinen, wenn im ttcut-Fenster die Satzergebnisse oder der erste Aufschläger eingetragen sind.");box.append(h)}
async function other(){const t=v.currentTime,i=sel>=0&&R()[sel][0]<=t&&t<=R()[sel][1]?sel:at(t)>=0?at(t):sel;if(i<0||G.status===undefined)return;
  const r=R()[i],p=pointAt(r);if(!p)return say(G.status?"Der Spielstand wird noch berechnet.":"Dieser Ballwechsel zählt nicht als Punkt.");
  await give(1-p.k,r)}
// The big score. It changes when a rally is over, 1.5 s before its block ends (there the detector leaves some time).
const isOver=r=>r[1]-Math.min(1.5,(r[1]-r[0])/3), begins=s=>s.begins_at;
const setsHere=()=>G.sets.filter(s=>s.video===n&&s.points.some(p=>p.start!=null));
function mark(g){(g.sets||[]).forEach(s=>s.points.forEach((p,i)=>{const b=i?s.points[i-1].score:[0,0];if(p.score[0]!==b[0]||p.score[1]!==b[1]||p.k==null)p.k=p.score[0]>b[0]?0:1}));return g}   // k: the point is for the left (0) or the right (1)
function stand(s,r){let x=s.start||[0,0];if(r)for(const p of s.points)if(p.start!=null&&p.start<r[1]-.05)x=p.score;return x}
function moment(t){if(!guessing())return null;const S=setsHere();if(!S.length)return null;let i=S.findIndex(s=>begins(s)>t+.01);i=i<0?S.length-1:Math.max(0,i-1);
  const s=S[i],to=S[i+1]?begins(S[i+1]):1e9,L=R().filter(r=>!r[2]&&r[1]>begins(s)&&r[0]<to-.01);
  const done=L.filter(r=>isOver(r)<=t).pop()||null,live=L.find(r=>r[0]<=t&&t<isOver(r))||null;return{s,L,done,live,ask:live||done}}
function leftNear(s,r){const p=pointAt(r)||s.points.find(p=>p.start!=null&&p.start>=r[0])||s.points[s.points.length-1];return(p.k===0)===(p.side==="near")}
const asXY=(s,x)=>s.x_top===false?[x[1],x[0]]:[...x];
const people=(s,r)=>G.named?W().names:r&&!leftNear(s,r)?["hinten","vorne"]:["vorne","hinten"];
// Rallies played to their end: when the next one is corrected, the score before it was seen and is right
const seen=new Set();let was=0;
function watch(t){if(!v.paused&&!v.seeking&&t>was&&t-was<2)R().forEach(r=>{if(was<isOver(r)&&isOver(r)<=t)seen.add(n+"/"+r[1].toFixed(2))});was=t}
function stood(m,r){const b=m.L[m.L.indexOf(r)-1];return b&&seen.has(n+"/"+b[1].toFixed(2))?asXY(m.s,stand(m.s,b)):undefined}
function shift(s,r,d){for(const p of s.points)if(p.start!=null&&p.start>=r[0]-.05)p.score=[p.score[0]+d[0],p.score[1]+d[1]];mark(G)}   // shown until it is worked out again
async function tell(i,r,what,text){if(!await flush())return;try{const a=await fetch(api("/winner"),{method:"POST",body:JSON.stringify({video:i,t:(r[0]+r[1])/2,...what})});
  if(!a.ok)throw new Error((await a.json()).error);say(text)}catch(e){G={};say("Punkt: "+e.message,true)}await progress()}
async function give(k,r){await commit();const m=moment((r[0]+r[1])/2);if(!m)return say("Der Spielstand wird noch berechnet.");
  const p=pointAt(r);if(p&&p.board&&p.k!==k)return say("Die Anzeigetafel zeigt nach diesem Ballwechsel "+p.score.join(":")+", der Punkt bleibt. Stimmt die Tafel nicht: den Stand mit + und − richtigstellen.",true);
  const side=leftNear(m.s,r)===(k===0)?"near":"far",was_=stood(m,r),d=!p?(k?[0,1]:[1,0]):p.k===k?[0,0]:k?[-1,1]:[1,-1];
  if(p){if(p.k!==k){shift(m.s,r,d);p.k=k;p.side=side;if(p.won)p.won=k?"B":"T"}p.fixed=true}
  await tell(n,r,{side,stood:was_,moved:asXY(m.s,d)},"Punkt für "+people(m.s,r)[k]+" gespeichert.")}
let edit=null;
function bump(k,d){const m=moment(v.currentTime);if(!m)return;if(!m.L.length)return;
  if(edit&&(edit.r!==m.done||edit.m.s.set_no!==m.s.set_no))commit();if(!edit)edit={i:n,m,r:m.done,from:stand(m.s,m.done),x:[...stand(m.s,m.done)],stood:m.done?stood(m,m.done):undefined};
  edit.x[k]=clamp(edit.x[k]+d,0,40);clearTimeout(edit.timer);edit.timer=setTimeout(commit,1200)}
async function commit(){const e=edit;if(!e)return;edit=null;clearTimeout(e.timer);const d=[e.x[0]-e.from[0],e.x[1]-e.from[1]];if(!d[0]&&!d[1])return;
  if(!e.r){const r=e.m.L[0];if(e.i===n){shift(e.m.s,r,d);e.m.s.start=[...e.x]}   // the recording begins in the middle of the set
    return tell(e.i,r,{score:asXY(e.m.s,e.x),moved:asXY(e.m.s,d),begin:true},"Der Satz beginnt im Video bei "+e.x.join(":")+".")}
  const b=e.stood,x=asXY(e.m.s,e.x),late=b&&(x[0]<b[0]||x[1]<b[1]||x[0]+x[1]>b[0]+b[1]+1);   // more than this rally: noticed late, then the score before it was wrong too
  if(e.i===n){shift(e.m.s,e.r,d);const p=pointAt(e.r);if(p)p.given=true}
  await tell(e.i,e.r,{score:asXY(e.m.s,e.x),stood:late?undefined:e.stood,moved:asXY(e.m.s,d)},"Stand "+e.x.join(":")+" gespeichert, der Rest wird angepasst.")}
// Start of a set by hand: with the rally under the playhead, in a pause with the next one, or the last one if it does not count
function setAt(t){const m=moment(t);if(!m)return null;const L=R().filter(r=>!r[2]),first=r=>setsHere().some(s=>Math.abs(begins(s)-r[0])<.3);
  const last=L.filter(r=>r[1]<t).pop(),r=L.find(r=>r[0]<=t&&t<=r[1])||(last&&!pointAt(last)&&!first(last)?last:L.find(r=>r[0]>t));return r&&r!==L[0]?{r,on:!first(r)}:null}
async function newSet(){await commit();const x=setAt(v.currentTime);if(!x)return;const i=n,no=R().indexOf(x.r)+1;if(!await flush())return;
  R().forEach(r=>{if(r[1]>x.r[0])seen.delete(i+"/"+r[1].toFixed(2))});
  try{const a=await fetch(api("/break"),{method:"POST",body:JSON.stringify({video:i,t:(x.r[0]+x.r[1])/2,on:x.on})});if(!a.ok)throw new Error((await a.json()).error);
    say(x.on?"Neuer Satz ab Ballwechsel "+no+".":"Kein neuer Satz mehr ab Ballwechsel "+no+".")}catch(e){say("Satz: "+e.message,true)}await progress()}
$("newset").onclick=()=>{$("newset").blur();newSet()};
const ended=(s,r)=>!pointAt(r)&&r[0]>Math.max(...s.points.map(p=>p.start||0));   // after the last point of the set
let shown="";
function showScore(t){const box=$("score"),b=W().board,B=!guessing()&&b&&b.points,m=B?null:moment(t);if(edit&&(!m||m.done!==edit.r||m.s.set_no!==edit.m.s.set_no))commit();
  let o={on:0};if(B){const p=B.filter(p=>(p[0]+p[1])/2<=t).pop();o={on:1,x:p?[p[2],p[3]]:[0,0],names:["Tafel links","Tafel rechts"],info:["Stand der Anzeigetafel",""]}}
  else if(m){const S=G.sets,at=S.indexOf(m.s),won=[0,0];S.slice(0,at).forEach(s=>won[s.score[0]>s.score[1]?0:1]++);const no=r=>R().indexOf(r)+1,p=m.ask&&pointAt(m.ask);
    o={on:1,x:edit?edit.x:stand(m.s,m.done),edit:!!edit,names:people(m.s,m.ask),info:["Satz "+m.s.set_no+(G.named?"  ·  Sätze "+won.join(":"):""),(m.live?"Ballwechsel "+no(m.live)+" läuft":m.done?"nach Ballwechsel "+no(m.done):"vor dem ersten Ballwechsel")+(G.status?"  ·  rechnet …":"")],
      ask:m.ask?no(m.ask):0,k:p?p.k:-1,sure:!p||p.fixed||p.given||p.sure>=.8,hand:!!p&&(p.fixed||p.given),end:m.ask&&ended(m.s,m.ask)?m.s.score.join(":"):""};const q=setAt(t);if(q)o.set=[no(q.r),q.on]}
  const key=JSON.stringify([o,n]);if(key===shown)return;shown=key;box.style.display=o.on?"flex":"none";if(!o.on)return;box.className=o.edit?"edit":"";
  const c=paint();const i=$("scinfo"),h=document.createElement("b");h.textContent=o.info[0];i.replaceChildren(h,document.createElement("br"),o.info[1]);
  const N=box.querySelectorAll(".name"),M=box.querySelectorAll(".who .num"),Q=$("point").querySelectorAll("button");
  [0,1].forEach(k=>{N[k].textContent=o.names[k];N[k].style.background=B?"none":c[k];N[k].style.color=B?col.head:ink(c[k]);M[k].textContent=o.x[k];
    Q[k].textContent=o.names[k];Q[k].style.background=c[k];Q[k].style.color=ink(c[k]);Q[k].className=o.k===k?"on":""});
  box.querySelectorAll(".pm").forEach(e=>e.style.display=B?"none":"");$("point").style.visibility=B||!o.ask?"hidden":"";$("pdel").style.display=o.hand?"":"none";$("pdel").className=o.hand?"on":"";
  $("newset").style.display=o.set?"":"none";if(o.set){$("newset").textContent=(o.set[1]?"Neuer Satz ab Ballwechsel ":"Kein neuer Satz ab Ballwechsel ")+o.set[0];$("newset").className=o.end&&o.set[1]?"main":""}
  $("ptext").textContent="Ballwechsel "+o.ask+(o.k<0?(o.end?" zählt nicht, der Satz endet "+o.end+". Punkt für":" zählt nicht. Punkt für"):o.sure?": Punkt für":": Punkt für (unsicher)")}
document.querySelectorAll("#score .pm").forEach((e,i)=>e.onclick=()=>{bump(i>>1,i&1?1:-1);e.blur()});
const askGive=k=>{const m=moment(v.currentTime);if(m&&m.ask)give(k,m.ask)};
$("point").querySelectorAll("button").forEach((e,i)=>e.onclick=()=>{e.blur();if(i<2)return askGive(i);const m=moment(v.currentTime);if(m&&m.ask)tell(n,m.ask,{},"Eintrag entfernt, der Stand wird neu geschätzt.")});
// Jersey colours; if both are nearly the same, one is made lighter or darker
const rgb=c=>[1,3,5].map(i=>parseInt(c.substr(i,2),16)),ink=c=>{const[r,g,b]=rgb(c);return r*.3+g*.59+b*.11>140?"#111111":"#ffffff"};
const dim=c=>{const[r,g,b]=rgb(c);return r*.3+g*.59+b*.11<70};   // hardly to be seen on the dark page
function paint(){if(!G.named)return["#4fb3a5","#a58be0"];   // who is who is not known: no jersey colours
  const[a,b]=G.colors||W().colors,x=rgb(a),y=rgb(b);if(Math.hypot(...x.map((q,i)=>q-y[i]))>=90)return[a,b];
  const to=(x[0]+x[1]+x[2])/3>140?0:255;return[a,"#"+y.map(q=>Math.round(q+(to-q)*.6).toString(16).padStart(2,"0")).join("")]}
const searching=w=>busy(w)&&!w.board.quad;
const busy=w=>w.board&&w.board.status&&!w.board.status.startsWith("nicht");
function whoLeft(){const b=W().board,box=$("who");box.replaceChildren();if(!b||!b.points||b.sets>1)return;const[x,y]=b.final,s=new Set(),Q=W().results;
  // like side_of() in board.py: the reported result may be wrong, the nearest one counts
  const dist=(p,q)=>Math.min(99,...Q.map(r=>Math.abs(r[0]-p)+Math.abs(r[1]-q))),dt=dist(x,y),db=dist(y,x),near=Math.min(dt,db);
  const clear=Math.abs(dt-db);
  if(clear&&near<=5&&!(near>3&&clear<5)&&!(near&&Q.length>1&&(near>3||clear<4)))s.add(dt<db?"top":"bottom");
  if(Q.length===1&&near){const e=document.createElement("div");e.textContent="Achtung: Im Spielbericht steht "+Q[0][0]+":"+Q[0][1]+", ins Video kommt der Stand der Tafel.";box.append(e)}
  if(Q.length>1&&near&&s.size){const e=document.createElement("div");e.textContent="Achtung: Laut Spielbericht endet kein Satz "+x+":"+y+", ins Video kommt der Stand der Tafel.";box.append(e)}
  const auto=!b.left&&s.size===1?[...s][0]:null,now=b.left||auto;
  if(auto){box.append("Links steht: "+W().names[auto==="top"?0:1]);return}
  box.append("Wer steht links auf der Tafel?");["top","bottom"].forEach((k,i)=>{const e=document.createElement("button");e.textContent=(now===k?"✓ ":"")+W().names[i];
    e.style.cssText="display:block;width:100%;text-align:left;margin:3px 0";e.onclick=()=>send(n,{left:k});box.append(e)})}
// Marking: click the board, then its four corners in the enlarged picture
let mk=null;const MZ=.11;
function markStart(){if(!v.videoWidth)return say("Das Video ist noch nicht geladen.");v.pause();mk={c:null,p:[]};$("mark").style.display="block";
  say("Auf die Tafel klicken (Esc bricht ab). Verdeckt? Erst zu einer Stelle springen, an der sie frei ist.")}
function markStop(t){mk=null;$("mark").style.display="none";say(t||"")}
function markView(){const c=$("mark"),w=c.clientWidth,h=c.clientHeight,vw=v.videoWidth,vh=v.videoHeight;
  if(!mk.c){const f=Math.min(w/vw,h/vh);return{f,x:(w-vw*f)/2,y:(h-vh*f)/2,sx:0,sy:0}}
  const f=Math.min(w/(vw*MZ),h/(vh*MZ));return{f,x:0,y:0,sx:mk.c[0]*vw-w/f/2,sy:mk.c[1]*vh-h/f/2}}
function markDraw(){const[g,w,h]=fit($("mark"));if(!mk.c)return;const o=markView();g.fillStyle="#000";g.fillRect(0,0,w,h);
  g.drawImage(v,-o.sx*o.f,-o.sy*o.f,v.videoWidth*o.f,v.videoHeight*o.f);
  g.strokeStyle=g.fillStyle=col.sel;g.lineWidth=2;g.beginPath();mk.p.forEach((p,i)=>{const x=(p[0]*v.videoWidth-o.sx)*o.f,y=(p[1]*v.videoHeight-o.sy)*o.f;i?g.lineTo(x,y):g.moveTo(x,y);g.fillRect(x-3,y-3,6,6)});g.stroke();
  g.fillStyle="#000b";g.fillRect(0,0,w,34);g.fillStyle=col.head;g.font='15px "Segoe UI",sans-serif';
  g.fillText("Ecke "+(mk.p.length+1)+" von 4: "+["linke Zahl, oben links","rechte Zahl, oben rechts","rechte Zahl, unten rechts","linke Zahl, unten links"][mk.p.length]+"   (Esc bricht ab)",12,23)}
$("mark").onclick=async e=>{if(!mk)return;const o=markView(),p=[((e.offsetX-o.x)/o.f+o.sx)/v.videoWidth,((e.offsetY-o.y)/o.f+o.sy)/v.videoHeight];
  if(p.some(x=>x<0||x>1))return;if(!mk.c){mk.c=p;return say("Jetzt die vier Ecken der Zahlenreihe anklicken.")}
  mk.p.push(p);if(mk.p.length<4)return;const q=mk.p,i=n;markStop();await setBoard(i,q)};
const setBoard=(i,quad)=>send(i,{quad});
async function send(i,what){try{const a=await fetch(api("/board"),{method:"POST",body:JSON.stringify({video:i,...what})});
  if(!a.ok)throw new Error((await a.json()).error);await progress()}catch(e){say("Tafel: "+e.message,true)}}
$("bmark").onclick=markStart;$("bdel").onclick=()=>setBoard(n,null);$("bstop").onclick=()=>send(n,{stop:true});
function open_(i){if(mk)markStop();commit();n=i;sel=-1;v.pause();v.removeAttribute("src");v.load();v.dataset.i=v.dataset.s="";
  info();showGuess();progress()}
let asked=0;
function copying(s){   // the small copy: how far, how fast, how long it still takes
  const pct=i=>Math.floor(ready[i]*100)+" %";
  const known=s&&s.video!==undefined&&making[s.video],rate=known?" · "+s.fps+" Bilder/s ("+String(s.x).replace(".",",")+"× Echtzeit)":"";
  const all=known&&s.all>s.left?" · alle Videos noch etwa "+about(s.all):"";
  if(!known&&!making[n])return"";
  if(known&&s.video!==n&&!making[n])return"Kleine Kopie von "+vids[s.video].name+": "+pct(s.video)+rate+" · noch etwa "+about(s.left)+all;
  if(known&&s.video!==n)return"Kleine Kopie wartet, zuerst "+vids[s.video].name+": "+pct(s.video)+rate+" · noch etwa "+about(s.left)+all;
  return"Kleine Kopie wird erstellt: "+pct(n)+rate+(known?" · noch etwa "+about(s.left)+all:"")}
// The original is played, a small copy if there is one or the browser cannot play the original
let making=[],unplayable={};
function source(kind){const same=v.dataset.i===String(n),t=same?v.currentTime:0,run=same&&!v.paused,rate=v.playbackRate;v.dataset.i=n;v.dataset.s=kind;
  v.src=api("/video/"+n,kind==="copy"?"&copy=1":"");if(same)v.addEventListener("loadedmetadata",()=>{v.currentTime=t;v.playbackRate=rate;if(run)v.play().catch(()=>{})},{once:true})}
function failed(){if(!v.dataset.i||v.dataset.i!==String(n)||!v.getAttribute("src"))return;
  if(v.dataset.s==="copy")return say("Die kleine Kopie lässt sich nicht abspielen.",true);
  unplayable[n]=true;v.removeAttribute("src");v.load();v.dataset.i=v.dataset.s="";askCopy()}
v.onerror=failed;v.onloadeddata=()=>{if(!v.videoWidth)failed()};
async function askCopy(stop){try{const a=await fetch(api("/copy"),{method:"POST",body:JSON.stringify({video:n,stop:!!stop})});
  if(!a.ok)throw new Error((await a.json()).error)}catch(e){say("Kopie: "+e.message,true)}await progress()}
$("bcopy").onclick=e=>{e.currentTarget.blur();askCopy(making[n])};
$("bplay").onclick=e=>{e.currentTarget.blur();source(v.dataset.s==="copy"?"original":"copy");showSource({})};
function showSource(a){const have=ready[n]>=1,c=v.dataset.s==="copy",err=a.errors&&a.errors[n],wait=making[n]&&W().board&&busy(W())&&!unplayable[n];
  $("src").textContent=(c?"Zu sehen: kleine Kopie. ":v.dataset.s?"Zu sehen: Original. ":"")+(err?"Kleine Kopie fehlgeschlagen: "+err:have?"":copying(a.speed)+(wait?". Die Tafel wird darin gelesen.":""));
  $("bplay").style.display=have&&v.dataset.s&&!unplayable[n]?"":"none";$("bplay").textContent=c?"Original ansehen":"Kleine Kopie ansehen";
  $("bcopy").style.display=have||wait||unplayable[n]&&!err?"none":"";$("bcopy").textContent=making[n]?"Kopie abbrechen":err?"Kopie noch einmal versuchen":"Kleine Kopie erstellen"}
async function progress(){if(closed)return;const mine=++asked;try{const a=await(await fetch(api("/progress","&want="+n))).json();if(mine!==asked)return;ready=a.progress;making=a.copy;   // only the latest answer counts
  let news=false;a.boards.forEach((b,i)=>{if(JSON.stringify(b)!==JSON.stringify(vids[i].board)){vids[i].board=b;news=news||i===n}});
  const g=a.guess.status&&!a.guess.status.startsWith("nicht")&&G.sets?{...G,status:a.guess.status}:mark(a.guess);   // keeps what was just entered until it is worked out
  if(JSON.stringify(g)!==JSON.stringify(G)){G=g;news=true;showGuess()}if(news)spots();
  const w=$("wait");
  if(v.dataset.i!==String(n)&&(ready[n]>=1||!unplayable[n]))source(ready[n]>=1?"copy":"original");
  w.style.display=v.dataset.i===String(n)?"none":"flex";
  w.textContent="Der Browser kann dieses Video nicht direkt abspielen. "+(a.errors[n]?"Kleine Kopie fehlgeschlagen: "+a.errors[n]:copying(a.speed));
  showSource(a);showBall(a.ball||{});
  }catch(e){say("Keine Verbindung zu ttcut. Läuft das Programm noch?",true)}}
setInterval(()=>{if(n>=0&&(v.dataset.i!==String(n)||making.some(x=>x)||following||vids.some(busy)||(G.status&&!G.status.startsWith("nicht"))))progress()},1000);
function seek(t){v.currentTime=clamp(t,0,W().duration-0.05)}
function toggle(){v.paused?v.play().catch(()=>{}):v.pause()}
function jump(dir){const e=R().flatMap(r=>[r[0],r[1]]),t=v.currentTime+1.5;
  const x=dir>0?e.find(b=>b>t+0.3):e.filter(b=>b<t-0.8).pop();if(x!=null){seek(x-1.5);v.play().catch(()=>{})}}
function setStart(){const t=v.currentTime;let i=at(t);if(i<0)i=R().findIndex(r=>r[0]>t);if(i<0)return say("Hier folgt kein Ballwechsel. Mit I einfügen.");
  if(R()[i][1]-t<0.3)return say("Zu nah am Ende dieses Ballwechsels.");remember();sel=i;R()[i][0]=t;changed()}
function setEnd(){const t=v.currentTime;let i=-1;R().forEach((r,k)=>{if(r[0]<t)i=k});if(i<0)return say("Davor ist kein Ballwechsel. Mit I einfügen.");
  if(t-R()[i][0]<0.3)return;remember();sel=i;R()[i][1]=t;changed()}
function insert(){const t=v.currentTime;if(at(t)>=0)return say("Hier ist schon ein Ballwechsel. Mit T teilen.");
  const nx=R().find(r=>r[0]>t),e=Math.min(t+5,nx?nx[0]:W().duration);if(e-t<0.3)return;
  remember();const r=[t,e];R().push(r);sel=R().length-1;changed();say("Eingefügt. Weiterspielen und am Ende E drücken.")}
function split(){const t=v.currentTime,i=at(t);if(i<0||t-R()[i][0]<0.3||R()[i][1]-t<0.3)return;
  remember();const e=R()[i][1];R()[i][1]=t;R().splice(i+1,0,[t,e,R()[i][2]]);sel=i+1;changed();
  say("Geteilt. Zum Anfang des zweiten Ballwechsels gehen und A drücken.")}
function letServe(){const t=v.currentTime,i=sel>=0&&R()[sel][0]<=t&&t<=R()[sel][1]?sel:at(t)>=0?at(t):sel;
  if(i<0)return say("Hier ist kein Ballwechsel.");remember();sel=i;R()[i][2]=!R()[i][2];changed()}
function del(){const i=sel>=0?sel:at(v.currentTime);if(i<0)return;remember();R().splice(i,1);sel=-1;changed()}
function undo(){const u=W().undo.pop();if(u){W().rallies=JSON.parse(u);sel=-1;changed()}}
function setSkip(){skip=!skip;$("skip").textContent="Pausen überspringen: "+(skip?"an":"aus")}
const SPEEDS=[1,1.5,2,2.5,3],times=x=>String(x).replace(".",",")+"×";
function setRate(x){v.defaultPlaybackRate=v.playbackRate=x;$("rate").textContent="Tempo: "+times(x);[...$("rates").children].forEach((b,i)=>b.className=SPEEDS[i]===x?"on":"")}
function rate(){setRate(SPEEDS[(SPEEDS.indexOf(v.playbackRate)+1)%SPEEDS.length])}
$("rates").append(...SPEEDS.map(x=>{const b=document.createElement("button");b.textContent=times(x);
  b.onclick=()=>{setRate(x);b.blur();$("speed").className="shut"};return b}));   // closes until the mouse comes back
$("speed").onmouseleave=()=>$("speed").className="";setRate(1);
document.addEventListener("keydown",e=>{if(n<0||closed)return;const k=e.key.toLowerCase();if(mk){if(k==="escape")markStop();return}
  if((e.ctrlKey||e.metaKey)&&k==="z"){e.preventDefault();return undo()} if(e.ctrlKey||e.metaKey||e.altKey)return;
  const f={" ":toggle,arrowleft:()=>seek(v.currentTime-(e.shiftKey?.1:1)),arrowright:()=>seek(v.currentTime+(e.shiftKey?.1:1)),
    n:()=>jump(1),p:()=>jump(-1),a:setStart,e:setEnd,i:insert,t:split,l:letServe,g:other,w:newSet,1:()=>askGive(0),2:()=>askGive(1),delete:del,backspace:del,v:setSkip,s:rate}[k];
  if(f){e.preventDefault();if(document.activeElement)document.activeElement.blur();f()}});
$("play").onclick=toggle;$("skip").onclick=setSkip;v.onclick=toggle;
v.onplay=()=>$("play").textContent="Pause";v.onpause=()=>$("play").textContent="Abspielen";
$("done").onchange=()=>{W().done=$("done").checked;queueSave();tabs()};
$("reset").onclick=()=>{if(confirm("Alle Korrekturen in diesem Video verwerfen? (Mit Strg+Z rückgängig)")){remember();W().rallies=W().detected.map(r=>[...r]);sel=-1;changed()}};
async function finish(cut){if(cut){const open=vids.filter(w=>!w.done).length;
    if(open&&!confirm(open+" Video(s) sind nicht als geprüft markiert. Trotzdem schneiden?"))return
    const need=w=>w.need_board&&busy(w);
    if(vids.some(need)){$("cut").disabled=true;while(vids.some(need)){say("Die Tafel wird noch gelesen ("+vids.filter(need).length+" Video(s)), danach geht es weiter …");await new Promise(r=>setTimeout(r,500))}$("cut").disabled=false}}
  await commit();if(!await flush())return;
  if(cut){await new Promise(r=>setTimeout(r,300));await progress();             // a rally just moved is looked at, too
    if(following){if(!confirm("Der Ball wird noch verfolgt. Jetzt abbrechen? Was schon verfolgt ist, zählt, der Stand kann sich dadurch noch ändern. Danach noch einmal auf „Fertig“ klicken."))return;
      $("cut").disabled=true;await stopBall();for(let i=0;i<100&&(following||G.status&&!G.status.startsWith("nicht"));i++){await new Promise(r=>setTimeout(r,200));await progress()}
      $("cut").disabled=false;say("Der Stand ist jetzt endgültig. Bitte kurz ansehen und noch einmal auf „Fertig, Video schneiden“ klicken.");return}}
  try{await fetch(api("/finish"),{method:"POST",body:JSON.stringify({cut})})}catch(e){}
  closed=true;v.pause();const p=document.createElement("p");p.style.margin="40px";
  p.textContent=cut?"Gespeichert. ttcut schneidet jetzt das Video, dieses Fenster kann zu.":"Gespeichert. Dieses Fenster kann zu.";
  document.body.replaceChildren(p)}
$("cut").onclick=()=>finish(true);$("close").onclick=()=>finish(false);
addEventListener("beforeunload",e=>{if((pending.size||edit)&&!closed)e.preventDefault()});

const css=getComputedStyle(document.documentElement),C=x=>css.getPropertyValue(x).trim();
const col={ral:C("--ral"),sel:C("--sel"),head:C("--head"),mut:C("--mut"),line:C("--line"),warn:C("--warn"),let:C("--let")};
function fit(c){const r=devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;if(c.width!==Math.round(w*r)||c.height!==Math.round(h*r)){c.width=Math.round(w*r);c.height=Math.round(h*r)}
  const g=c.getContext("2d");g.setTransform(r,0,0,r,0,0);g.clearRect(0,0,w,h);return[g,w,h]}
let left=0;
function draw(){requestAnimationFrame(draw);if(n<0||closed)return;if(mk)markDraw();const t=v.currentTime,d=W().duration;
  if(skip&&!v.paused&&!v.seeking&&!R().some(r=>!r[2]&&r[0]<=t&&t<=r[1])){const nx=R().find(r=>!r[2]&&r[0]>t);if(nx)v.currentTime=nx[0]+.01;else v.pause()}
  $("time").textContent=fmt(t)+" / "+fmt(d);watch(t);showScore(t);const jersey=paint(),forWhom=r=>r[2]?null:pointAt(r);
  let[g,w,h]=fit($("all"));
  R().forEach((r,i)=>{const p=forWhom(r),x=r[0]/d*w,b=Math.max(2,(r[1]-r[0])/d*w);g.fillStyle=p?jersey[p.k]:r[2]?col.let:col.ral;g.fillRect(x,6,b,h-12);if(p&&dim(jersey[p.k])){g.strokeStyle=col.mut;g.strokeRect(x+.5,6.5,Math.max(1,b-1),h-13)}if(i===sel){g.fillStyle=col.sel;g.fillRect(x,3,b,3);g.fillRect(x,h-6,b,3)}});
  if(guessing()){g.fillStyle=col.head;setsHere().forEach(s=>g.fillRect(begins(s)/d*w-2,0,2,h))}
  g.fillStyle=col.warn;(W().spots||[]).forEach(q=>g.fillRect(q.t/d*w-1,0,3,5));
  if(!drag)left=clamp(t-SPAN/2,0,Math.max(0,d-SPAN));
  g.strokeStyle=col.mut;g.strokeRect(left/d*w,1,SPAN/d*w,h-2);g.fillStyle=col.head;g.fillRect(t/d*w-1,0,2,h);
  [g,w,h]=fit($("zoom"));const X=s=>(s-left)/SPAN*w;
  g.font="11px Consolas,monospace";g.fillStyle=col.mut;
  for(let s=Math.ceil(left/5)*5;s<=left+SPAN;s+=5){g.fillStyle=col.line;g.fillRect(X(s),0,1,h);g.fillStyle=col.mut;g.fillText(fmt(s).split(".")[0],X(s)+4,h-5)}
  R().forEach((r,i)=>{if(r[1]<left||r[0]>left+SPAN)return;const x=X(r[0]),b=X(r[1]);
    const p=forWhom(r);g.fillStyle=i===sel?col.sel:r[2]?col.let:col.ral;g.globalAlpha=p?.3:.55;g.fillRect(x,14,b-x,h-34);g.globalAlpha=1;
    if(p){const e=g.fillStyle;g.fillStyle=jersey[p.k];g.fillRect(x,32,b-x,h-52);if(dim(jersey[p.k])){g.strokeStyle=col.mut;g.strokeRect(x+.5,32.5,b-x-1,h-53)}g.fillStyle=e}   // who got the point
    g.fillRect(x,14,4,h-34);g.fillRect(b-4,14,4,h-34);g.fillStyle=col.head;g.fillText(i+1+"  "+(r[1]-r[0]).toFixed(1)+" s"+(r[2]?"  Netzangabe":""),x+9,28);
    if(p){const s=p.score[0]+":"+p.score[1]+"  "+winner(p)+(p.fixed||p.given?" ✓":p.sure>=.8?"":" ?");
      g.save();g.beginPath();g.rect(x,0,Math.max(0,b-x),h);g.clip();g.fillStyle=ink(jersey[p.k]);g.font='600 14px "Segoe UI",sans-serif';g.fillText(s,x+9,50);g.restore()}});
  if(guessing())for(const s of setsHere()){const x=X(begins(s));if(x>-60&&x<w){g.fillStyle=col.head;g.fillRect(x-3,0,2,h-18);g.fillText("Satz "+s.set_no,x+3,10)}}
  if(W().board&&W().board.points){g.fillStyle=col.sel;for(const p of W().board.points){const x=X((p[0]+p[1])/2);if(x>-40&&x<w)g.fillText("▾"+p[2]+":"+p[3],x-3,10)}}
  g.strokeStyle=col.mut;g.beginPath();let on=false;
  for(const[s,p]of W().scores)if(s>=left-1&&s<=left+SPAN+1){const y=h-22-p*(h-40);on?g.lineTo(X(s),y):g.moveTo(X(s),y);on=true}g.stroke();
  g.fillStyle=col.head;g.fillRect(X(t)-1,0,2,h)}
const zt=e=>left+(e.offsetX/$("zoom").clientWidth)*SPAN;
function edge(e){const px=$("zoom").clientWidth/SPAN,t=zt(e);let best=null;
  R().forEach((r,i)=>[0,1].forEach(k=>{const dist=Math.abs(r[k]-t)*px;if(dist<9&&(!best||dist<best.dist))best={i,k,dist}}));
  if(best){const o=R()[best.i+1];if(best.k===1&&o&&o[0]===R()[best.i][1]&&t>o[0])best={i:best.i+1,k:0}}return best}
$("zoom").onpointerdown=e=>{if(n<0)return;const b=edge(e),t=zt(e);$("zoom").setPointerCapture(e.pointerId);
  if(b){v.pause();remember();sel=b.i;drag={...b,moved:false}}else{sel=at(t);seek(t)}};
$("zoom").onpointermove=e=>{if(n<0)return;if(!drag){$("zoom").style.cursor=edge(e)?"ew-resize":"pointer";return}
  const r=R(),i=drag.i,t=zt(e);drag.moved=true;
  r[i][drag.k]=drag.k===0?clamp(t,i?r[i-1][1]:0,r[i][1]-.3):clamp(t,r[i][0]+.3,i+1<r.length?r[i+1][0]:W().duration);seek(r[i][drag.k])};
$("zoom").onpointerup=$("zoom").onpointercancel=()=>{if(!drag)return;const m=drag.moved;drag=null;m?changed():W().undo.pop()};
$("all").onpointerdown=e=>{if(n>=0)seek(e.offsetX/$("all").clientWidth*W().duration)};
fetch(api("/state")).then(a=>a.json()).then(d=>{vids=d;vids.forEach(w=>w.undo=[]);open_(0);draw()}).catch(e=>say("Laden fehlgeschlagen: "+e.message,true));
</script></body></html>
"""
