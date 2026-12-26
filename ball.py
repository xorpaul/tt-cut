"""Follow the ball to see who won a rally.

The player on whose half of the table the ball bounced last loses the rally:
either they did not reach it, or their shot went into the net or past the
table. So it is enough to know the last bounce on the table.

  table    the camera stands still. The white lines of the table and the net
           in a picture without players give the place of the camera, and with
           it the place on the table for every point of the picture.
  spots    small bright things that were not there a moment before and are
           gone a moment later
  flights  spots that move evenly, falling like a ball. A learned model tells
           the ball from arms, bats and shoes.
  bounces  where one flight ends on the table and the next one rises. Often
           only the fall is seen (the net or a player hides the rest): then
           spots after it have to rise.

The bounces are stored with their times in <video>.ttcut.ball.json and not per
rally, so that rallies can be corrected without following the ball again.
Needs about 60 pictures per second. Everything is measured in 1920 x 1080.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait
from pathlib import Path

VERSION = 1
MODEL = Path(__file__).resolve().with_name("ball.model.json")
W, H = 1920, 1080
FPS = 60000 / 1001               # all limits on movement are per picture
FPS_OK = (55, 65)
BEFORE, AFTER = 0.3, 0.6         # s around a rally that are looked at
LAST = 7.5                       # s before the end of a rally that tell who won it
PAUSE = 1.7                      # s without a bounce: what comes later is no longer the rally
NO_WINDOW = {"creationflags": 0x08000000} if os.name == "nt" else {}   # CREATE_NO_WINDOW


def ball_path(video: Path) -> Path:
    return video.with_suffix(".ttcut.ball.json")


# --------------------------------------------------------------------------
# pictures
# --------------------------------------------------------------------------

def ways(hwaccel: str) -> list[tuple[list[str], str]]:
    """How to read the video in 1920 x 1080, the fastest first: (input options, filter)."""
    cpu = f"scale={W}:{H},format=yuv420p"
    out = [([], cpu)]
    if hwaccel not in ("", "none"):
        out.insert(0, (["-hwaccel", hwaccel], cpu))
    if hwaccel == "cuda":
        out.insert(0, (["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"], f"scale_cuda={W}:{H}:format=yuv420p,hwdownload,format=yuv420p"))
    return out


def readable(video: Path, at: float, hwaccel: str):
    """The first of the ways that gives pictures of this video here, or None"""
    return next((w for w in ways(hwaccel) if sum(1 for _ in pictures(video, at, at + 0.1, w))), None)


def pictures(video: Path, a: float, b: float, way):
    """The pictures from a to b as (Y, U, V)."""
    import numpy as np
    n = W * H * 3 // 2
    p = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", *way[0], "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", str(video),
                          "-map", "0:v:0", "-vf", way[1], "-f", "rawvideo", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=n, **NO_WINDOW)
    try:
        while len(raw := p.stdout.read(n)) == n:
            q = np.frombuffer(raw, np.uint8)
            yield q[:W * H].reshape(H, W), q[W * H:W * H * 5 // 4].reshape(H // 2, W // 2), q[W * H * 5 // 4:].reshape(H // 2, W // 2)
    finally:
        p.stdout.close()
        p.terminate()
        p.wait()


def probe(video: Path) -> tuple[float, float]:
    """(pictures per second, seconds)"""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate:format=duration", "-of", "json", str(video)],
                         check=True, capture_output=True, text=True, **NO_WINDOW).stdout
    d = json.loads(out)
    a, b = d["streams"][0]["avg_frame_rate"].split("/")
    return float(a) / max(1.0, float(b)), float(d["format"]["duration"])


def empty_hall(video: Path, duration: float, way, n: int = 25):
    """A picture without players and ball: the median of n pictures, or None."""
    import cv2
    import numpy as np

    def one(t):                                   # the keyframe next to t: quick to read
        raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", *way[0], "-noaccurate_seek", "-skip_frame", "nokey", "-ss", f"{t:.3f}", "-i", str(video),
                              "-map", "0:v:0", "-frames:v", "1", "-vf", way[1], "-f", "rawvideo", "-"], capture_output=True, **NO_WINDOW).stdout
        return cv2.cvtColor(np.frombuffer(raw, np.uint8).reshape(H * 3 // 2, W), cv2.COLOR_YUV2BGR_I420) if len(raw) == W * H * 3 // 2 else None

    with ThreadPoolExecutor(4) as pool:
        seen = [p for p in pool.map(one, np.linspace(0.04 * duration, 0.96 * duration, n)) if p is not None]
    return np.median(np.stack(seen), 0).astype(np.uint8) if len(seen) > n // 2 else None


# --------------------------------------------------------------------------
# table: where the camera stands
# --------------------------------------------------------------------------

WIDE, LONG, NET = 1.525, 2.74, 0.1525   # m: the table; the net is as high as it stands out at the sides
# camera: x, y, z in m (x across the table, y from the near end to the far one, z above the table), pan, tilt, roll, log of the focal length in pixels
CAMERA_LOW = (1.6, -8.0, 0.12, -1.6, -0.8, -0.035, math.log(900))
CAMERA_HIGH = (7.0, -0.6, 2.2, 0.3, 0.2, 0.035, math.log(3500))
CAMERA_SOFT = (0.3, 0.3, 0.08, 0.1, 0.1, 0.01, 0.08)


def project(q, points):
    """Points on the table (m, 3) in the pictures of cameras (n, 7) -> (n, m, 2)"""
    import numpy as np
    pan, tilt, roll, f = q[:, 3], q[:, 4], q[:, 5], np.exp(q[:, 6])
    ahead = np.stack([np.sin(pan) * np.cos(tilt), np.cos(pan) * np.cos(tilt), np.sin(tilt)], 1)
    right = np.stack([np.cos(pan), -np.sin(pan), 0 * pan], 1)
    up = np.cross(right, ahead)
    c, s = np.cos(roll)[:, None], np.sin(roll)[:, None]
    right, up = right * c + up * s, up * c - right * s
    d = np.asarray(points, float)[None] - q[:, None, :3]
    z = np.maximum((d * ahead[:, None]).sum(2), 0.05)
    return np.stack([W / 2 + f[:, None] * (d * right[:, None]).sum(2) / z, H / 2 - f[:, None] * (d * up[:, None]).sum(2) / z], 2)


def table_lines():
    """What can be seen of the table: (points, weight) per line. The first two have the dark rim below them."""
    import numpy as np
    line = lambda a, b, n: np.array(a, float) + (np.array(b, float) - np.array(a, float)) * np.linspace(0, 1, n)[:, None]
    o, top = 0.01, NET - 0.007                    # the middle of the white lines, 2 cm wide
    return [(line((0, o, 0), (WIDE, o, 0), 60), 1.0), (line((WIDE - o, 0, 0), (WIDE - o, LONG, 0), 90), 1.0),
            (line((o, 0, 0), (o, LONG, 0), 70), 0.6), (line((0, LONG - o, 0), (WIDE, LONG - o, 0), 50), 0.5),
            (line((WIDE / 2, 0.05, 0), (WIDE / 2, LONG - 0.05, 0), 50), 0.25), (line((-NET, LONG / 2, top), (WIDE + NET, LONG / 2, top), 70), 0.9)]


def rims(img):
    """Long white lines with something dark right below them, as at the edge of a table: (n, 4), left to right"""
    import cv2
    import numpy as np
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    thin = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    below = np.minimum.reduce([np.roll(g, -s, 0) for s in (4, 6, 8, 10)])
    above = np.median(np.stack([np.roll(g, s, 0) for s in (6, 8, 10)]), 0)
    m = ((thin > 14) & (g - below > 45) & (above - below > 12)).astype(np.uint8) * 255
    m[-14:] = m[:14] = 0
    found = cv2.HoughLinesP(m, 1, np.pi / 720, 45, minLineLength=70, maxLineGap=14)
    found = np.zeros((0, 4)) if found is None else found.reshape(-1, 4).astype(float)
    found = np.array([o if o[0] < o[2] else o[[2, 3, 0, 1]] for o in found]).reshape(-1, 4)
    out: list = []                                # pieces of the same line put together
    for o in found[np.argsort(-np.hypot(found[:, 2] - found[:, 0], found[:, 3] - found[:, 1]))]:
        for k in out:
            d = np.array([k[2] - k[0], k[3] - k[1]])
            n = np.array([-d[1], d[0]]) / np.hypot(*d)
            if max(abs((o[:2] - k[:2]) @ n), abs((o[2:] - k[:2]) @ n)) < 5 and o[0] < k[2] + 130 and o[2] > k[0] - 130:
                p = np.vstack([k[:2], k[2:], o[:2], o[2:]])
                k[:] = np.r_[p[p[:, 0].argmin()], p[p[:, 0].argmax()]]
                break
        else:
            out.append(o.copy())
    return np.array(out).reshape(-1, 4)


def corners(lines, most: int = 14) -> list:
    """Pairs of lines that can be the near end and the right side of a table: [near left, near right, far right corner]"""
    import numpy as np
    out = []
    size = lambda o: np.hypot(o[2] - o[0], o[3] - o[1])
    for e in lines:
        if e[3] - e[1] < 0.02 * (e[2] - e[0]) or size(e) < 100:      # the end goes down to the right
            continue
        for s in lines:
            if s[1] - s[3] < 0.04 * (s[2] - s[0]) or size(s) < 170:    # the side goes up to the right
                continue
            x = np.cross(np.cross([*e[:2], 1.0], [*e[2:], 1.0]), np.cross([*s[:2], 1.0], [*s[2:], 1.0]))
            if abs(x[2]) < 1e-9:
                continue
            x = x[:2] / x[2]
            gaps = np.hypot(*(x - e[2:])), np.hypot(*(x - s[:2]))
            if max(gaps) < 45:
                out.append((size(e) + size(s) - 2 * sum(gaps), np.array([e[:2], x, s[2:]])))
    out.sort(key=lambda o: -o[0])
    return [c for _, c in out[:most]]


def fit_cameras(img) -> list[tuple[float, list[float]]]:
    """(how well it fits, camera) of all tables that can be seen with the near right corner towards the camera, the best first"""
    import cv2
    import numpy as np
    rng = np.random.default_rng(0)
    low, high, soft = np.array(CAMERA_LOW), np.array(CAMERA_HIGH), np.array(CAMERA_SOFT)
    outside = lambda q: (np.maximum(0, np.maximum(low - q, q - high)) / soft).sum(1)
    lines = table_lines()
    points, dark = np.vstack([s for s, _ in lines]), len(lines[0][0]) + len(lines[1][0])
    weight = np.concatenate([np.full(len(s), w / len(s)) for s, w in lines])
    weight /= weight.sum()
    inside = np.array([(x, y, 0.0) for x in (0.12, 0.3, 0.5, 0.64, 0.88, 1.02, 1.22, 1.4) for y in (*np.linspace(0.12, 1.2, 9), *np.linspace(2.0, 2.6, 3))])
    three = np.array([(0, 0, 0), (WIDE, 0, 0), (WIDE, LONG, 0)], float)

    # what is seen: thin white lines, those with a dark rim, and how smooth the picture is (a table is)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thin = np.minimum(cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))), 50).astype(np.float32) / 50
    f = g.astype(np.float32)
    rim = np.clip((f - np.minimum.reduce([np.roll(f, -s, 0) for s in (5, 8, 11)])) / 60, 0, 1) * np.minimum(1, thin * 1.6)
    rim[-12:] = 0
    rough = np.minimum(1, cv2.morphologyEx(g, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)).astype(np.float32) / 50)
    busy = cv2.blur(thin, (61, 61))
    thin, rim = np.clip(thin - 1.6 * busy, 0, 1), np.clip(rim - 1.2 * busy, 0, 1)
    maps = [[np.minimum(1, cv2.GaussianBlur(m, (0, 0), s) * k) for m in (rim, thin)] for s, k in ((5, 4.0), (2.2, 2.2), (1, 1.3))]
    at = lambda x: (np.rint(x[..., 1]).astype(int).clip(0, H - 1), np.rint(x[..., 0]).astype(int).clip(0, W - 1))

    def fits(q, level):
        x = project(q, points)
        v, u = at(x)
        ok = (x[..., 0] >= 0) & (x[..., 0] < W) & (x[..., 1] >= 0) & (x[..., 1] < H)
        seen = np.concatenate([maps[level][0][v[:, :dark], u[:, :dark]], maps[level][1][v[:, dark:], u[:, dark:]]], 1)
        return (np.where(ok, seen, 0) * weight).sum(1) - 0.6 * rough[at(project(q, inside))].mean(1) - outside(q)

    out: list = []
    ends = [(0, 0, 0), (WIDE, 0, 0), (WIDE, LONG, 0), (0, LONG, 0)]
    for c in corners(rims(img)):
        start = (math.inf, None)                  # a camera that sees the three corners there, held level
        for _ in range(3):
            m = np.array([rng.uniform(2.6, 4.6), rng.uniform(-5, -2), rng.uniform(0.4, 1.2), -0.5, -0.12, 0, math.log(rng.uniform(1300, 2000))])
            sd = np.array([1.2, 1.4, 0.4, 0.3, 0.12, 0.01, 0.3])
            for _ in range(70):
                q = m + rng.normal(size=(400, 7)) * sd
                off = ((project(q, three) - c[None]) ** 2).sum((1, 2)) + (q[:, 5] / 0.004) ** 2 + 400 * outside(q)
                i = np.argsort(off)[:40]
                m, sd = 0.15 * m + 0.85 * q[i].mean(0), 0.25 * sd + 0.75 * q[i].std(0) * 1.12 + 1e-6
                if off[i[0]] < start[0]:
                    start = float(off[i[0]]), q[i[0]]
        if start[0] > 1500:
            continue
        # then all lines and the net. The unknowns depend on each other (further away = more zoom): whole covariance
        m, cov = start[1], np.diag(np.array([0.12, 0.14, 0.04, 0.012, 0.008, 0.004, 0.04]) ** 2)
        for level, rounds in enumerate((16, 16, 14)):
            cov = cov * (2.5 if level else 1)
            for _ in range(rounds):
                q = rng.multivariate_normal(m, cov, 300, check_valid="ignore", method="eigh")
                i = np.argsort(-fits(q, level))[:45]
                m = q[i].mean(0)
                cov = 0.25 * cov + 0.75 * (np.cov(q[i].T) * 1.35 + np.diag([1e-5, 1e-5, 1e-6, 1e-7, 1e-7, 1e-8, 1e-6]))
        out.append((float(fits(m[None], 2)[0]), m.tolist()))
    out.sort(reverse=True)
    once: list = []
    for fit, q in out:
        if all(np.abs(project(np.array([q]), ends) - project(np.array([o]), ends)).max() > 25 for _, o in once):
            once.append((fit, q))
    return once


def find_tables(img, most: int = 4) -> list[dict]:
    """What may be the table in a picture of 1920 x 1080 without players, for
    a camera behind one of the corners: {"camera", "mirrored": it stands on
    the left, "fit"}, the best first. The ball tells which one it is."""
    found = sorted(((fit, q, bool(k)) for k in (0, 1) for fit, q in fit_cameras(img[:, ::-1].copy() if k else img)), reverse=True)
    return [{"camera": [round(c, 5) for c in q], "mirrored": k, "fit": round(fit, 3)} for fit, q, k in found[:most]]


def on_table(table: dict):
    """Matrix from the picture (mirrored if the table is) to the table: u 0 near end, 1 net, 2 far end; v 0 to 1 across"""
    import cv2
    import numpy as np
    seen = project(np.array([table["camera"]]), [(0, 0, 0), (WIDE, 0, 0), (WIDE, LONG, 0), (0, LONG, 0)])[0]
    return cv2.getPerspectiveTransform(seen.astype(np.float32), np.array([(0, 0), (0, 1), (2, 1), (2, 0)], np.float32))


def place(m, x: float, y: float) -> tuple[float, float]:
    a, b, c = (m[k][0] * x + m[k][1] * y + m[k][2] for k in range(3))
    return a / c, b / c


# --------------------------------------------------------------------------
# spots: small, bright, gone after a moment
# --------------------------------------------------------------------------

AREA = (100, 100, 1820, 960)     # x0, y0, x1, y1 looked at
STEP = 3                         # pictures before and after to compare with
FRAME, X, Y, SIZE, WX, WY, LIGHT, COLOUR, PEAK = range(9)      # columns of the spots


def spots(video: Path, a: float, b: float, way):
    """(number of pictures, spots (n, 9)); picture 0 is STEP pictures after a"""
    import cv2
    import numpy as np
    x0, y0, x1, y1 = AREA
    last, out, n = [], [], 0
    for y, u, v in pictures(video, a, b, way):
        half = np.s_[y0 // 2:y1 // 2, x0 // 2:x1 // 2]
        last.append((cv2.GaussianBlur(y[y0:y1, x0:x1], (3, 3), 0), u[half], v[half]))
        if len(last) <= 2 * STEP:
            continue
        c, p, q = last[STEP], last[0][0], last[-1][0]
        last.pop(0)
        new = cv2.blur(cv2.min(cv2.subtract(c[0], p), cv2.subtract(c[0], q)), (3, 3))
        _, m = cv2.threshold(new, 8, 1, cv2.THRESH_BINARY)
        _, _, st, mid = cv2.connectedComponentsWithStats(m, connectivity=8, ltype=cv2.CV_16U)
        st, mid = st[1:], mid[1:]
        lo, hi = np.minimum(st[:, 2], st[:, 3]), np.maximum(st[:, 2], st[:, 3])
        ok = (st[:, 4] >= 9) & (st[:, 4] <= 1400) & (hi <= 115) & (lo >= 3) & (lo <= 60)
        st, mid = st[ok], mid[ok]
        cx, cy = mid[:, 0].astype(int), mid[:, 1].astype(int)
        colour = np.abs(c[1][cy // 2, cx // 2].astype(int) - 128) + np.abs(c[2][cy // 2, cx // 2].astype(int) - 128)
        light = c[0][cy, cx].astype(int)
        ok = (colour <= 44) & (light >= 95)       # white
        st, mid, colour, light = st[ok], mid[ok], colour[ok], light[ok]
        peak = np.array([new[s[1]:s[1] + s[3], s[0]:s[0] + s[2]].max() for s in st]) if len(st) else np.zeros(0)
        out.append(np.column_stack([np.full(len(st), n), mid[:, 0] + x0, mid[:, 1] + y0, st[:, 4], st[:, 2], st[:, 3], light, colour, peak]).astype(np.float32))
        n += 1
    return n, np.vstack(out) if out else np.zeros((0, 9), np.float32)


# --------------------------------------------------------------------------
# flights: spots that move evenly
# --------------------------------------------------------------------------

FALL = (0.05, 3.9)               # pixels per picture²: a ball falls, near the camera faster
SEEN = 6                         # last spots of a flight that tell where the next one is


def off(d, vx, vy, speed, k):
    """How far spots are from where they are expected. Along the way more is
    allowed: a ball flying away from the camera gets slower in the picture."""
    import numpy as np
    s = np.maximum(speed, 1e-6)
    along, aside = (d[:, 0] * vx + d[:, 1] * vy) / s, (d[:, 0] * vy - d[:, 1] * vx) / s
    return np.hypot(np.maximum(0, np.abs(along) - 0.07 * k * speed), aside)


def tracks(n: int, spot, longest: int = 70, gap: int = 4, fastest: float = 115.0, least: int = 5) -> list:
    """Chains of spots that move evenly, as row numbers. All open chains are
    continued at once from picture to picture."""
    import numpy as np
    first = np.searchsorted(spot[:, FRAME], np.arange(n + 1))
    at = [spot[first[i]:first[i + 1], X:Y + 1].astype(float) for i in range(n)]
    crowd = [(np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1]) < 60).sum(1) > 14 for p in at]
    frame, pos = np.zeros((0, SEEN)), np.zeros((0, SEEN, 2))        # last spots of every chain, the newest at the end
    count, tip, done = np.zeros(0, int), np.zeros(0, int), []        # tip: its last link
    rows, back, links = np.zeros(4096, int), np.zeros(4096, int), 0  # links: row of the spot, link before

    def link(row, before):
        nonlocal rows, back, links
        while links + len(row) > len(rows):
            rows, back = np.r_[rows, np.zeros(len(rows), int)], np.r_[back, np.zeros(len(back), int)]
        new = np.arange(links, links + len(row))
        rows[new], back[new] = row, before
        links += len(row)
        return new

    def chain(k, m):
        out = []
        for _ in range(m):
            out.append(rows[k])
            k = back[k]
        return np.array(out[::-1])

    def nearest(q, p, vx, vy, speed, k, limit):
        """(which of the expected places q have a spot of p within the limit, and which spot)"""
        order = np.argsort(p[:, 0], kind="stable")
        x, around = p[order, 0], limit + 0.07 * k * speed
        lo, hi = np.searchsorted(x, q[:, 0] - around), np.searchsorted(x, q[:, 0] + around, "right")
        many = hi - lo
        i = np.repeat(np.arange(len(q)), many)    # every place with the spots in the strip around it
        j = order[np.arange(len(i)) - np.repeat(np.cumsum(many) - many, many) + lo[i]]
        m = np.abs(q[i, 1] - p[j, 1]) <= around[i]
        i, j = i[m], j[m]
        d = off(q[i] - p[j], vx[i], vy[i], speed[i], k)
        m = d < limit[i]
        i, j, d = i[m], j[m], d[m]
        o = np.lexsort((j, d, i))
        i, j = i[o], j[o]
        m = np.r_[True, i[1:] != i[:-1]] if len(i) else np.zeros(0, bool)
        return i[m], j[m]

    for f in range(n):
        p, known = at[f], np.zeros(0, int)
        if len(count):
            used = np.clip(count, 3, SEEN)[:, None] > np.arange(SEEN)[::-1][None]
            t, w = np.where(used, frame - frame[:, -1:], 0.0), used.astype(float)
            h, m = 0.5 * t * t, np.zeros((len(count), 3, 3))          # least squares: place, speed, acceleration
            m[:, 0, 0], m[:, 1, 1], m[:, 2, 2] = w.sum(1), (t * t).sum(1), (h * h).sum(1) + 4.0
            m[:, 0, 1] = m[:, 1, 0] = t.sum(1)
            m[:, 0, 2] = m[:, 2, 0] = h.sum(1)
            m[:, 1, 2] = m[:, 2, 1] = (t * h).sum(1)
            solve = lambda z, g: np.linalg.solve(m, np.stack([z.sum(1), (t * z).sum(1), (h * z).sum(1) + g], 1)[..., None])[..., 0]
            y = solve(pos[:, :, 1] * w, 4.0 * 0.7)                    # falls with about 0.7 unless the spots say otherwise
            m[:, 2, 2] += 0.6 - 4.0
            x = solve(pos[:, :, 0] * w, 0.0)
            vx, vy = x[:, 1], y[:, 1]
            speed, s = np.hypot(vx, vy), f - frame[:, -1]
            hit = np.zeros(len(count), bool)
            if len(p):
                q = np.stack([x[:, 0] + vx * s + 0.5 * np.clip(x[:, 2], -0.12 * abs(vx), 0.12 * abs(vx)) * s * s,
                              y[:, 0] + vy * s + 0.5 * np.clip(y[:, 2], *FALL) * s * s], 1)
                a, j = nearest(q, p, vx, vy, speed, 1.0, 2.2 + 0.06 * speed + 0.5 * s)
                a, j = a[count[a] < longest], j[count[a] < longest]
                hit[a] = True
                frame[a, :-1], pos[a, :-1] = frame[a, 1:], pos[a, 1:]
                frame[a, -1], pos[a, -1], tip[a] = f, p[j], link(first[f] + j, tip[a])
                count[a] += 1
            keep = hit | (s < gap)
            done += [(tip[a], count[a]) for a in np.where(~keep & (count >= least))[0]]
            if len(count) > 1:                    # the same last two spots: the same from now on, the longest stays
                pair = rows[tip] * len(spot) + rows[back[tip]]
                order = np.lexsort((-count, pair, ~keep))
                keep[order[1:]] &= pair[order[1:]] != pair[order[:-1]]
            frame, pos, count, tip = frame[keep], pos[keep], count[keep], tip[keep]
            known = rows[back[tip]] * len(spot) + rows[tip]
        for s in (1, 2):                          # new chains of three spots, also every second picture
            if f < 2 * s or not len(p) or not len(at[f - s]) or not len(at[f - 2 * s]):
                continue
            a, b = at[f - 2 * s], at[f - s]
            d = (b[None] - a[:, None]) / s
            v = np.hypot(d[..., 0], d[..., 1])
            i, j = np.where((v > 2.2) & (v < fastest) & ~(crowd[f - 2 * s][:, None] & crowd[f - s][None]))
            if not len(i):
                continue
            d, v = d[i, j], v[i, j]
            q = b[j] + d * s
            q[:, 1] += 0.7 * s * s
            k, c = nearest(q, p, d[:, 0], d[:, 1], v, float(s * s), 2.3 * s + 0.05 * v * s)
            i, j = i[k], j[k]
            r0, r1, r2 = first[f - 2 * s] + i, first[f - s] + j, first[f] + c
            new = ~np.isin(r1 * len(spot) + r2, known)
            if not new.any():
                continue
            i, j, c, r0, r1, r2 = (o[new] for o in (i, j, c, r0, r1, r2))
            fr, ps = np.zeros((len(i), SEEN)), np.zeros((len(i), SEEN, 2))
            fr[:, -3:], ps[:, -3], ps[:, -2], ps[:, -1] = (f - 2 * s, f - s, f), a[i], b[j], p[c]
            frame, pos, count = np.vstack([frame, fr]), np.concatenate([pos, ps]), np.r_[count, np.full(len(i), 3)]
            tip = np.r_[tip, link(r2, link(r1, link(r0, np.full(len(i), -1))))]
            known = np.r_[known, r1 * len(spot) + r2]
    return [chain(k, m) for k, m in done + [(tip[a], count[a]) for a in np.where(count >= least)[0]]]


def flights(n: int, spot, least: int = 5) -> list[dict]:
    """The chains that can be a flying ball, each spot in one of them"""
    import numpy as np
    spot = spot[spot[:, PEAK] >= 10]
    first = np.searchsorted(spot[:, FRAME], np.arange(n + 1))

    def trim(tr):
        """without the ends that do not belong to the flight: bat, hand, after a bounce"""
        for _ in range(8):
            if len(tr) < least:
                break
            r = spot[tr].astype(float)
            t, p, k = r[:, FRAME] - r[:, FRAME].mean(), r[:, X:Y + 1], len(tr)
            rest = lambda z, m: (((v := np.vander(t[z], (3 if m >= 8 else 2) + 1)) @ np.linalg.lstsq(v, p[z], rcond=None)[0] - p[z]) ** 2).sum(1)
            speed = np.hypot(*np.diff(p, axis=0).T).sum() / (r[-1, FRAME] - r[0, FRAME])
            if np.sqrt(rest(slice(None), k).mean()) <= 1.0 + 0.025 * speed:
                break
            tr = tr[1:] if rest(slice(1, None), k - 1).sum() < rest(slice(None, -1), k - 1).sum() else tr[:-1]
        return tr

    out = []
    for tr in tracks(n, spot, least=least):
        tr = trim(tr)
        if len(tr) < least:
            continue
        r = spot[tr].astype(float)
        f, p = r[:, FRAME], r[:, X:Y + 1]
        path = float(np.hypot(*np.diff(p, axis=0).T).sum())
        speed, seen = path / (f[-1] - f[0]), len(tr) / (f[-1] - f[0] + 1)
        if len(tr) < (least if speed > 16 else 7) or path < 35 or seen < 0.55 or r[:, SIZE].std() / r[:, SIZE].mean() > 0.9:
            continue
        t, deg = f - f.mean(), 3 if len(tr) >= 8 else 2
        v = np.vander(t, deg + 1)
        way = np.linalg.lstsq(v, p, rcond=None)[0]
        rough = float(np.sqrt(((v @ way - p) ** 2).sum(1).mean()))
        curve = 2 * np.linalg.lstsq(np.vander(t, 3), p, rcond=None)[0][0]
        if not FALL[0] <= curve[1] <= FALL[1] or rough > 1.3 + 0.04 * speed or abs(curve[0]) > 0.6 + 0.12 * speed:
            continue

        def end(z, zero):                         # the way at one end: parabolas for x and y, from its last picture
            g = f[z] - zero
            c = np.linalg.lstsq(np.vstack([np.vander(g, 3), [[3.0, 0, 0]]]), np.vstack([p[z], [[0.0, 3 * 0.35]]]), rcond=None)[0]
            return c[:, 0].tolist(), c[:, 1].tolist()

        m = min(7, len(tr))
        pace = np.abs(v[:, 1:] * np.arange(deg, 0, -1) @ way[:-1])
        size = np.log(r[:, SIZE])
        near = sum(int((np.hypot(o[:, 0] - p[z, 0], o[:, 1] - p[z, 1]) < 60).sum()) - 1 for z in range(0, len(tr), 2)
                   for o in [spot[first[int(f[z])]:first[int(f[z]) + 1], X:Y + 1]])
        out.append({"f0": int(f[0]), "f1": int(f[-1]), "n": len(tr), "r": rough, "sp": speed, "path": path, "ay": float(curve[1]),
                    "size": float(np.median(r[:, SIZE])), "pk": float(np.median(r[:, PEAK])), "lum": float(np.median(r[:, LIGHT])),
                    "col": float(np.median(r[:, COLOUR])), "sa": float((size - np.polyval(np.polyfit(t, size, 1), t)).std()),
                    "iso": near / ((len(tr) + 1) // 2), "spk": float(r[:, PEAK].std() / r[:, PEAK].mean()), "cov": seen,
                    "x": p[:, 0], "y": p[:, 1], "w": r[:, WX], "h": r[:, WY], "vx": pace[:, 0], "vy": pace[:, 1],
                    "S": end(slice(None, m), f[0]), "E": end(slice(len(tr) - m, None), f[-1]), "ids": set(tr.tolist())})
    out.sort(key=lambda o: -(o["n"] * min(1.5, o["sp"] / 6) - 2 * o["r"]))
    keep, used = [], set()
    for o in out:
        if len(o["ids"] & used) <= 0.4 * len(o["ids"]):
            used |= o["ids"]
            keep.append(o)
    return sorted(keep, key=lambda o: o["f0"])


BLUR = 0.5                       # share of a picture's time the shutter is open


def looks(flight: list[dict]):
    """What tells the ball from other flights: (n, 16). The ball is round once its movement is taken off."""
    import numpy as np
    one = lambda k: np.array([f[k] for f in flight], float)
    size, dw, dh, box = [], [], [], []
    for f in flight:
        a, b = f["w"] - BLUR * f["vx"], f["h"] - BLUR * f["vy"]
        z = max(4.0, np.median((a + b) / 2))
        size.append(z)
        dw.append(np.median(a - b) / z)
        dh.append(np.median(np.abs(a - b)) / z)
        box.append(np.median(f["w"] * f["h"]))
    log = np.log
    return np.stack([log(one("n")), log(one("r") + 0.2), log(one("sp")), log(one("path")), one("ay"), log(size), np.clip(dw, -3, 3), log(np.array(dh) + 0.1),
                     one("size") / np.maximum(20, box), log(one("pk")), one("lum") / 100, one("col") / 20, log(one("sa") + 0.03),
                     log(one("iso") + 0.3), log(one("spk") + 0.03), one("cov")], 1)


def squares(z):
    """with all products, for a curved border"""
    import numpy as np
    k = z.shape[1]
    return np.concatenate([z, z * z, np.stack([z[:, i] * z[:, j] for i in range(k) for j in range(i)], 1), np.ones((len(z), 1))], 1)


def likeness(flight: list[dict], model: dict):
    """log odds of every flight to be the ball"""
    import numpy as np
    z = ((looks(flight) - np.array(model["mean"])) / np.array(model["std"])).clip(-4, 4)
    return squares(z) @ np.array(model["ball"])


# --------------------------------------------------------------------------
# bounces
# --------------------------------------------------------------------------

def low(f: dict) -> float:
    """From the middle of the ball to its lower edge, which touches the table"""
    import numpy as np
    return float(np.median(np.minimum(f["w"] - 0.5 * f["vx"], f["h"] - 0.5 * f["vy"])).clip(6, 24)) / 2


def kinks(flight: list[dict], table, gap: int = 9) -> list[dict]:
    """Where a falling flight ends and another one goes on upwards, on the table"""
    import numpy as np
    if len(flight) < 2:
        return []
    f0, f1 = (np.array([f[k] for f in flight], float) for k in ("f0", "f1"))
    ends, begins, r = np.array([f["E"] for f in flight]), np.array([f["S"] for f in flight]), np.array([low(f) for f in flight])
    a, b = np.where((f0[None] - f1[:, None] >= -3) & (f0[None] - f1[:, None] <= gap) & (f1[None] > f1[:, None] + 3) & (f0[None] > f0[:, None] + 3))
    if not len(a):
        return []
    at = lambda c, t: (c[:, 0, None] * t + c[:, 1, None]) * t + c[:, 2, None]
    lo, hi = np.minimum(f1[a], f0[b]) - 2, np.maximum(f1[a], f0[b]) + 2
    g = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, 33)[None]        # when are the two ways closest
    ga, gb = g - f1[a][:, None], g - f0[b][:, None]
    xa, ya, xb, yb = at(ends[a, 0], ga), at(ends[a, 1], ga), at(begins[b, 0], gb), at(begins[b, 1], gb)
    d = np.hypot(xa - xb, ya - yb)
    m, k = d.argmin(1), np.arange(len(a))
    t, d = g[k, m], d[k, m]
    speed = lambda c, h: 2 * c[:, 0] * h + c[:, 1]
    vx, vy, wx, wy = speed(ends[a, 0], t - f1[a]), speed(ends[a, 1], t - f1[a]), speed(begins[b, 0], t - f0[b]), speed(begins[b, 1], t - f0[b])
    ok = ((d <= 9 + 0.25 * np.hypot(vx, vy)) & (vy > 0.6) & (wy < vy - 1.5) & (wy < 0.6 * abs(wx) + 1.5)
          & ((vx * wx > 0) | (np.minimum(abs(vx), abs(wx)) < 1.5)) & (abs(wx) > 0.3 * abs(vx) - 1) & (abs(wx) < 1.9 * abs(vx) + 2))
    out = []
    for i in np.where(ok)[0]:
        u, v = place(table, (xa[i, m[i]] + xb[i, m[i]]) / 2, (ya[i, m[i]] + yb[i, m[i]]) / 2 + min(r[a[i]], r[b[i]]))
        if -0.12 <= u <= 2.15 and -0.12 <= v <= 1.12:
            out.append({"f": float(t[i]), "u": float(u), "v": float(v), "a": int(a[i]), "b": int(b[i]), "d": float(d[i])})
    return out


def best_way(flight: list[dict], ball, bounce: list[dict], lost: float = 5.0) -> list[int]:
    """The flights of the ball one after the other: each counts with its likeness, jumps cost, bounces on the table help"""
    import numpy as np
    order = sorted((i for i in range(len(flight)) if ball[i] > -1.5), key=lambda i: flight[i]["f0"])
    joined, total, back = {(b["a"], b["b"]) for b in bounce}, [], []
    for k, i in enumerate(order):
        f, best = flight[i], (0.0, -1)
        for c in range(k - 1, max(-1, k - 80), -1):
            h = flight[order[c]]
            gap = f["f0"] - h["f1"]
            if gap < -3 or h["f0"] >= f["f0"]:
                continue
            if (order[c], i) in joined:
                cost = -1.5
            else:
                far = np.hypot(f["x"][0] - h["x"][-1], f["y"][0] - h["y"][-1])
                cost = 0.0 if far <= 25 + 22 * max(1, gap) and gap <= 45 else lost
            cost += 0.02 * max(0, min(gap, 60))
            if total[c] - cost > best[0]:
                best = total[c] - cost, c
        total.append(float(np.clip(ball[i], -2, 5) * min(2.5, f["n"] / 8)) + best[0])
        back.append(best[1])
    out, k = [], int(np.argmax(total)) if total else -1
    while k >= 0:
        out.append(order[k])
        k = back[k]
    return out[::-1]


FULL, FELL, ROSE = 0, 1, 2       # how a bounce was seen: before and after it, only the fall, only the rise
SURE = {FULL: 1.0, FELL: 0.7, ROSE: 0.5}


def bounces(flight: list[dict], way: list[int], bounce: list[dict], table, spot, n: int) -> list[dict]:
    """All bounces on the table along the way of the ball, also those seen only in part"""
    import numpy as np
    pos = {c: k for k, c in enumerate(way)}
    out = [{**b, "kind": FULL} for b in bounce if b["a"] in pos and pos.get(b["b"]) == pos[b["a"]] + 1]
    fell, rose = {b["a"] for b in out}, {b["b"] for b in out}

    def reaches(c, steps, falls: bool):
        """The first moment the ball touches the half it flies to (falls) or could have come from (rises)"""
        f = flight[c]
        (ax, bx, cx), (ay, by, cy) = f["E" if falls else "S"]
        away = f["x"][-1] > f["x"][0]
        for h in steps:
            vy = by + 2 * ay * h
            u, v = place(table, cx + bx * h + ax * h * h, cy + by * h + ay * h * h + low(f))
            if (vy > 1.2 if falls else vy < -1.5) and -0.05 <= v <= 1.05 and (1.12 <= u <= 2.12 if away else -0.05 <= u <= (0.95 if falls else 0.9)):
                return h, u, v
        return None

    for k, c in enumerate(way):
        f, after = flight[c], flight[way[k + 1]] if k + 1 < len(way) else None
        if abs(f["x"][-1] - f["x"][0]) <= 60:
            continue
        if c not in fell and (hit := reaches(c, (0, 1, 2, 3), True)):
            straight_on = (after and after["f0"] - f["f1"] <= 6 and np.sign(after["x"][-1] - after["x"][0]) == np.sign(f["x"][-1] - f["x"][0])
                           and after["y"][min(3, len(after["y"]) - 1)] > after["y"][0])
            if not straight_on:
                out.append({"f": f["f1"] + hit[0], "u": hit[1], "v": hit[2], "a": c, "kind": FELL})
        if c not in rose and (hit := reaches(c, (0, -1, -2), False)):
            out.append({"f": f["f0"] + hit[0], "u": hit[1], "v": hit[2], "a": -1, "kind": ROSE})
    out.sort(key=lambda e: e["f"])
    once: list[dict] = []
    for e in out:                                 # the same bounce seen as fall and as rise
        if once and e["f"] - once[-1]["f"] <= 10 and (e["u"] > 1) == (once[-1]["u"] > 1):
            if SURE[e["kind"]] > SURE[once[-1]["kind"]]:
                once[-1] = e
        else:
            once.append(e)
    first = np.searchsorted(spot[:, FRAME], np.arange(n + 1))
    for e in once:
        e["up"] = rises(flight[e["a"]], table, spot, first) if e["a"] >= 0 else 0.0
    return once


def rises(f: dict, table, spot, first, steps: int = 7) -> float:
    """Does something like the ball go up again after a fall onto the table? 0 to 7: in how many of the next pictures"""
    import numpy as np
    (ax, bx, cx), (ay, by, cy) = f["E"]
    size, light, r, last = f["size"], f["lum"], low(f), len(first) - 2
    near: dict = {}

    def spots_at(k):
        """spots like the ball in picture k, close enough to matter"""
        if k not in near:
            s = spot[first[k]:first[k + 1]] if 0 <= k <= last else spot[:0]
            s = s[(s[:, SIZE] > 0.25 * size) & (s[:, SIZE] < 4 * size) & (s[:, LIGHT] > light - 45)]
            near[k] = s[:, X].astype(float), s[:, Y].astype(float)
        return near[k]

    q, w = (z.ravel() for z in np.meshgrid((0.45, 0.6, 0.75, 0.9, 1.05), (-1.3, -1.05, -0.8, -0.55, -0.3, -0.05, 0.2)))   # speed kept: across, up
    best = 0.0
    for h in (-1, 0, 1, 2, 3, 4):                 # the moment of the bounce
        x, y, vx, vy = cx + bx * h + ax * h * h, cy + by * h + ay * h * h, bx + 2 * ax * h, by + 2 * ay * h
        u, v = place(table, x, y + r)
        if not (0.98 <= u <= 2.12 if bx > 0 else -0.1 <= u <= 1.0) or not -0.08 <= v <= 1.08:
            continue
        score = np.zeros(len(q))
        for s in range(1, steps + 1):
            sx, sy = spots_at(f["f1"] + h + s)
            if len(sx):
                tol = 5.0 + 0.35 * s
                d = np.hypot(sx[None] - (x + vx * q * s)[:, None], sy[None] - (y + vy * w * s + 0.3 * s * s)[:, None]).min(1)
                score += np.where(d < tol, 1 - d / tol / 2, 0.0)
        best = max(best, float(score.max()))
    return best


def in_spots(n: int, spot, t0: float, table: dict, model: dict) -> list[list[float]]:
    """The bounces: [time, u, v, kind, rise], see on_table() and rises(). t0: time of picture 0"""
    if table["mirrored"]:
        spot = spot.copy()
        spot[:, X] = W - 1 - spot[:, X]
    flight, m = flights(n, spot), on_table(table)
    if not flight:
        return []
    bounce = kinks(flight, m)
    way = best_way(flight, likeness(flight, model), bounce)
    return [[round(t0 + e["f"] / FPS, 3), round(e["u"], 3), round(e["v"], 3), e["kind"], round(e["up"], 2)] for e in bounces(flight, way, bounce, m, spot, n)]


# --------------------------------------------------------------------------
# who won
# --------------------------------------------------------------------------

RISE_FAR, RISE_NEAR = 1.5, 0.6   # rises() from which a fall was a bounce; the net hides much of the far half
T, U, V, KIND, UP = range(5)     # columns of the bounces
TELLS = ["const", "side", "far_up", "far_full", "near_up", "near_full", "fell_far", "fell_near", "late", "rolls"]


def rally(seen: list) -> list:
    """The bounces of the rally: the biggest group without a long pause, not the ball tapped before the serve or picked up"""
    groups: list = []
    for e in seen:
        if groups and e[T] - groups[-1][-1][T] <= PAUSE:
            groups[-1].append(e)
        else:
            groups.append([e])
    return max(groups, key=lambda g: (sum(SURE[e[KIND]] for e in g), -g[0][T])) if groups else []


def tells(seen: list, start: float, end: float) -> list[float] | None:
    """What the bounces say about the winner of a rally, see TELLS; None: nothing. Positive: the near side won."""
    seen = [e for e in seen if max(start - BEFORE, end - LAST) <= e[T] <= end + AFTER]
    counts = rally([e for e in seen if e[KIND] == FULL or (e[KIND] == FELL and e[UP] >= (RISE_FAR if e[U] > 1 else RISE_NEAR))])
    if not counts:
        return None
    last, v = counts[-1], dict.fromkeys(TELLS, 0.0)
    far = last[U] > 1
    s, up, full = 1.0 if far else -1.0, min(last[UP], 5.0) / 5, float(last[KIND] == FULL)
    v["const"], v["side"] = 1.0, s
    v["far_up" if far else "near_up"], v["far_full" if far else "near_full"] = s * up, s * full
    if len(counts) > 1 and (counts[-2][U] > 1) == far and last[T] - counts[-2][T] < 0.75:
        v["rolls"] = s                            # twice on the same half
    v["late"] = s * min(2.0, max(0.0, end - last[T] - 3) / 2)
    fell = {e[U] > 1 for e in rally(seen) if e[T] > last[T] + 0.1 and e not in counts}
    if not far in fell:                           # fell onto the other half later, but nothing rose there
        v["fell_near" if far else "fell_far"] = s
    return [v[k] for k in TELLS]


def near_won(seen: list, start: float, end: float, model: dict) -> float | None:
    """log odds that the near side won the rally; None: the ball was not seen"""
    v = tells(seen, start, end)
    return None if v is None else sum(a * b for a, b in zip(v, model["winner"]))


# --------------------------------------------------------------------------
# a whole video
# --------------------------------------------------------------------------

def load_model() -> dict:
    return json.loads(MODEL.read_text(encoding="utf-8"))


def read_ball(video: Path) -> dict | None:
    """{"table": {...} or None, "why": there is none, "seen": [[from, to],
    ...], "bounces": [...], "left": the user did not want to wait, see leave()}"""
    try:
        d = json.loads(ball_path(video).read_text(encoding="utf-8"))
        return d if d["version"] == VERSION else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def alternates(seen: list) -> int:
    """In a rally the ball bounces on one half after the other. With a table
    in the wrong place it does not: changes of the half minus twice the repeats"""
    full = [(a, b) for a, b in zip(seen, seen[1:]) if a[KIND] == b[KIND] == FULL and b[T] - a[T] < 1.2]
    return sum(1 if (a[U] > 1) != (b[U] > 1) else -2 for a, b in full)


TRUST = 0.4                      # alternates() per rally in a whole video: 0.7 to 3 with the right table, at most 0.2 with a wrong one


def trusted(d: dict | None) -> bool:
    return bool(d and d["table"] and d["seen"]) and alternates(d["bounces"]) >= TRUST * len(d["seen"])


def missing(d: dict | None, spans) -> list[tuple[float, float]]:
    """The rallies whose end was not looked at yet, as times to look at"""
    out: list = []
    for s, e in sorted((r[0], r[1]) for r in spans):
        need, at = (max(s, e - LAST), e + 0.2), max(s, e - LAST)
        for a, b in sorted(d["seen"]) if d else ():
            if a <= at + 0.05:
                at = max(at, b)
        if at < need[1]:
            s, e = max(0.0, s - BEFORE), e + AFTER
            if out and s < out[-1][1]:
                out[-1] = out[-1][0], max(e, out[-1][1])
            else:
                out.append((s, e))
    return out


def winners(video: Path, zones: dict | None):
    """A function (start, end) -> log odds that the near side of the zones won
    the rally, or None where the ball was not seen; None without a table."""
    d = read_ball(video)
    if not trusted(d):
        return None
    model, seen, sign = load_model(), d["bounces"], facing(d["table"], zones)

    def won(start: float, end: float) -> float | None:
        z = near_won(seen, start, end, model)
        return None if z is None else sign * z
    return won


def facing(table: dict, zones: dict | None) -> int:
    """1 if the first side of the zones is the end of the table next to the camera, -1 if it is the other one"""
    import numpy as np
    if not zones or len(zones.get("sides", {})) != 2:
        return 1
    ends = project(np.array([table["camera"]]), [(WIDE / 2, -0.6, 0), (WIDE / 2, LONG + 0.6, 0)])[0] / (W, H)
    if table["mirrored"]:
        ends[:, 0] = 1 - ends[:, 0]
    a, b = (np.mean(np.array(p, float), 0) for p in zones["sides"].values())
    away = lambda p, q: float(np.hypot(*((p - q) * (W, H))))
    return 1 if away(a, ends[0]) + away(b, ends[1]) <= away(a, ends[1]) + away(b, ends[0]) else -1


# in processes of their own: Python does one thing at a time

def _calm() -> None:
    """Leave the computer usable: one thread each, behind everything else, and
    nothing goes on when ttcut itself was killed."""
    import multiprocessing

    def last() -> None:
        multiprocessing.parent_process().join()
        os._exit(1)
    threading.Thread(target=last, daemon=True).start()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    try:
        if os.name == "nt":
            import ctypes
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)     # BELOW_NORMAL, also for its ffmpeg
        else:
            os.nice(5)
    except (OSError, AttributeError):
        pass


def _tables(video: Path, hwaccel: str) -> dict:
    """{"way": how the video can be read, "tables"} or {"why": this video cannot be used, also not later}"""
    import cv2
    cv2.setNumThreads(1)
    fps, duration = probe(video)
    if not FPS_OK[0] <= fps <= FPS_OK[1]:
        return {"why": f"{fps:.0f} Bilder pro Sekunde, gebraucht werden etwa 60"}
    if not (way := readable(video, duration / 2, hwaccel)):
        raise OSError("das Video ist nicht lesbar")
    img = next((p for w in (way, ways("none")[0]) if (p := empty_hall(video, duration, w)) is not None), None)
    if img is None:
        raise OSError("das Video ist nicht lesbar")
    found = find_tables(img)
    return {"way": way, "tables": found} if found else {"why": "die Linien des Tisches sind nicht zu finden"}


def short(n: int, a: float, b: float) -> bool:
    """Whether pictures are missing between two times"""
    return n < 0.9 * ((b - a) * FPS - 2 * STEP) - 5


def _look(video: Path, a: float, b: float, tables: list[dict], way) -> list:
    """The bounces between two times for each of the tables. The graphics card
    may be too busy to read it: then the processor does."""
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    np.seterr(all="ignore")
    n, spot = spots(video, a, b, way)
    if short(n, a, b) and way != (cpu := ways("none")[0]):
        n, spot = spots(video, a, b, cpu)
    if short(n, a, b) and short(n, a, min(b, probe(video)[1])):       # not only the end of the video
        raise OSError(f"bei {a:.0f} s nicht lesbar")
    model = load_model()
    return [in_spots(n, spot, a + STEP / FPS, t, model) for t in tables]


def leave(rallies: dict[Path, list]) -> None:
    """The user stopped it: what is done counts, but cutting must not go on
    with the rest of the rallies {video: [(start, end), ...]} on its own."""
    from ttcut import write_atomic
    for v, spans in rallies.items():
        d = read_ball(v) or {"version": VERSION, "table": None, "seen": [], "bounces": []}
        if (d["table"] or not d.get("why")) and missing(d, spans):
            write_atomic(ball_path(v), json.dumps({**d, "left": True}, separators=(",", ":")))


SAMPLE = 8                       # the longest rallies tell which table it is
RIGHT = 0.8                      # alternates() per rally there: 1.25 to 5 with the right table, at most 0.5 with a wrong one


class Stopped(Exception):
    pass


def follow(rallies: dict[Path, list], hwaccel: str = "none", report=None, stop: threading.Event | None = None, ready=None,
           workers: int | None = None, left_too: bool = True) -> int:
    """Follow the ball in the rallies {video: [(start, end), ...]} that were
    not looked at yet, and store the bounces. report(share done, seconds left
    or None) is called now and then, ready(video) when one is finished; what
    is done when `stop` is set stays. left_too: also videos the user did not
    want to wait for before. Returns how many videos are finished."""
    import multiprocessing
    from ttcut import write_atomic
    todo = {}
    for v, spans in rallies.items():
        d = read_ball(v)
        if d and (d.get("why") or d.pop("left", False) and not left_too):
            continue
        if gaps := missing(d, spans):
            todo[v] = d if d and d["table"] else None, gaps
    if not todo:
        return 0
    stop, lock = stop or threading.Event(), threading.Lock()
    total, done, first = sum(b - a for _, gaps in todo.values() for a, b in gaps), 0.0, None
    if report:
        report(0.0, None)                         # finding the table comes first
    most = 6 if hwaccel == "cuda" else 10         # the graphics card reads all of it: more only take its memory
    pool = ProcessPoolExecutor(workers or max(2, min(most, (os.cpu_count() or 4) // 2)), multiprocessing.get_context("spawn"), _calm)

    def result(f):
        while not wait([f], 0.3).done:
            if stop.is_set():
                raise Stopped
        return f.result()

    def tell(seconds: float) -> None:
        nonlocal done, first
        with lock:
            done += seconds
            first = first or (time.monotonic(), done)
            t, since = time.monotonic() - first[0], done - first[1]
            if report:
                report(min(1.0, done / total), max(0.0, total - done) * t / since if t > 3 and since else None)

    def one(video: Path, d: dict | None, gaps: list) -> None:
        saved, failed = time.monotonic(), []

        def save() -> None:
            nonlocal saved
            write_atomic(ball_path(video), json.dumps(d, separators=(",", ":")))
            saved = time.monotonic()

        def give_up(why: str, seconds: float) -> None:
            write_atomic(ball_path(video), json.dumps({"version": VERSION, "table": None, "why": why, "seen": [], "bounces": []}, ensure_ascii=False))
            print(f"{video.name}: Ball nicht verfolgt: {why}", file=sys.stderr)
            tell(seconds)
            if ready:
                ready(video)

        def looks(parts: list, tables: list[dict], done=lambda part, seen: None) -> tuple[list, list]:
            """What is seen in the parts, and these parts. One that cannot be read is not stored: next time again."""
            seen, good = [], []
            for part, f in [(g, pool.submit(_look, video, *g, tables, way)) for g in parts]:
                try:
                    s = result(f)
                except OSError as e:
                    failed.append(e)
                    tell(part[1] - part[0])
                    continue
                seen.append(s)
                good.append(part)
                done(part, s)
            return seen, good

        def take(part, seen) -> None:
            a, b = part
            d["seen"] = sorted([[c, e] for c, e in d["seen"] if c < a - 0.01 or e > b + 0.01] + [[round(a, 2), round(b, 2)]])
            d["bounces"] = sorted([e for e in d["bounces"] if not a <= e[T] <= b] + seen)
            tell(b - a)

        if d:
            way = result(pool.submit(readable, video, gaps[0][0], hwaccel)) or ways("none")[0]
        else:
            found = result(pool.submit(_tables, video, hwaccel))
            if "why" in found:
                return give_up(found["why"], sum(b - a for a, b in gaps))
            way, tables = found["way"], found["tables"]
            sample = some = sorted(gaps, key=lambda g: g[0] - g[1])[:SAMPLE]    # which table: where the ball bounces from one half to the other
            seen, some = looks(some, tables)
            if not some:
                raise failed[0]
            fits = [sum(alternates(s[k]) for s in seen) for k in range(len(tables))]
            best = max(range(len(tables)), key=lambda k: fits[k])
            if fits[best] < RIGHT * len(some):
                return give_up("der Ball springt nicht abwechselnd auf beiden Hälften auf, der Tisch ist wohl falsch erkannt", sum(b - a for a, b in gaps))
            d = {"version": VERSION, "table": tables[best], "seen": [], "bounces": []}
            for part, s in zip(some, seen):
                take(part, s[best])
            save()
            gaps = [g for g in gaps if g not in sample]

        def store(part, seen) -> None:
            take(part, seen[0])
            if time.monotonic() - saved > 5:      # what is done stays when it is stopped
                save()
        looks(gaps, [d["table"]], store)
        save()
        if ready:
            ready(video)
        if failed:
            raise OSError(f"{len(failed)} Ballwechsel nicht gelesen, {failed[0]}")

    try:
        with ThreadPoolExecutor(len(todo)) as threads:
            jobs = [(v, threads.submit(one, v, *o)) for v, o in todo.items()]
        for v, f in jobs:
            if (e := f.exception()) and not isinstance(e, Stopped):
                print(f"{v.name}: Ball nicht verfolgt: {e}", file=sys.stderr)
        return sum(not f.exception() for _, f in jobs)
    finally:
        running = list((getattr(pool, "_processes", None) or {}).values())
        pool.shutdown(wait=not stop.is_set(), cancel_futures=True)
        for w in running if stop.is_set() else ():       # do not wait for what nobody wants any more
            w.terminate()


def draw(video: Path, out: Path) -> str:
    """A picture of the table that was found with the bounces on it, to check them"""
    import cv2
    import numpy as np
    d, (_, duration) = read_ball(video), probe(video)
    img = empty_hall(video, duration, ways("none")[-1])
    if img is None:
        return "das Video ist nicht lesbar"
    tables = [d["table"]] if d and d["table"] else find_tables(img)
    if not tables:
        return "die Linien des Tisches sind nicht zu finden"
    camera, flip = np.array([tables[0]["camera"]]), lambda x: np.stack([W - 1 - x[:, 0], x[:, 1]], 1) if tables[0]["mirrored"] else x
    for points, _ in table_lines():
        cv2.polylines(img, [np.rint(flip(project(camera, points)[0]) * 8).astype(int)], False, (0, 0, 255), 1, cv2.LINE_AA, 3)
    seen = [e for e in d["bounces"] if e[KIND] == FULL] if d else []
    for x, y in flip(project(camera, [(e[V] * WIDE, e[U] / 2 * LONG, 0) for e in seen])[0]) if seen else ():
        cv2.circle(img, (round(x), round(y)), 4, (0, 255, 255), -1, cv2.LINE_AA)
    cv2.imencode(".png", img)[1].tofile(str(out))
    return f"{out}: Tisch{'' if d else ' (nicht mit dem Ball geprüft)'}, {len(seen)} Aufsprünge" + ("" if trusted(d) or not d else ", unsicher: wird nicht verwendet")


if __name__ == "__main__":
    for name in sys.argv[1:] or sys.exit("python ball.py VIDEO …: zeichnet den gefundenen Tisch und die Aufsprünge in ein Bild neben dem Video"):
        print(draw(Path(name), Path(name).with_suffix(".ttcut.ball.png")))
