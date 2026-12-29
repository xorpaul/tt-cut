#!/usr/bin/env python3
"""Reads a flip scoreboard standing in the hall ("Anzeigetafel").

The user marks the row of digits once (four corners, from the upper left
corner of the left number to the lower left one, clockwise). Two frames per
second are compared with drawn digits (digits.png), then the most likely
sequence of scores is searched: it starts at 0:0 and only ever goes up by one
point, so moments in which a player hides the board or the digits are
misread do not matter. The digits of this board are learned on the way. A
video may hold several sets: then the board goes back to 0:0 in between.
Boards differ in the colour and shape of the digits and in where the sets
stand, between the points or outside: see KINDS.

    python board.py VIDEO x,y x,y x,y x,y [11:8]     (corners in 0..1; a result: only one set)
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np

NO_WINDOW = {"creationflags": 0x08000000} if os.name == "nt" else {}   # CREATE_NO_WINDOW
FPS = 2
TW, TH, MARGIN = 20, 30, 0.12          # size of a digit picture, border around the digit
TOP = 20                               # highest score of one player
SHIFTS = [(dx, dy) for dx in (-2, -1, 0, 1, 2) for dy in (-2, -1, 0, 1, 2)]   # 1/16 of a number's width
FIRST, SURE = 0.62, 0.75               # similarity needed with drawn / learned digits
GAP = 10                               # least number of frames between two points, 5 s
LIKE = 0.65                            # the numbers read must look like drawn ones this much (boards 0.72 to 0.87, other things mostly up to 0.66)
TRUST = 20                             # the reported result may fit this much worse (a wrong one: about 40)
LEARN = 0.05                           # a frame teaches a number only if no other one fits much better
OTHER = 0.15                           # a picture says nothing for a number if another one fits this much better (cards turned back: 2 is a bit like 7)
NEW_SET, NOT_SHOWN = 6.0, 2.0          # cost of a new set, and if the last point of the set before was never turned
WIDER = (0.6, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.75)      # sizes tried for a row of numbers found or marked roughly
TURNED = 6.0                           # cost of the numbers changing places at the change of ends in the deciding set


class Kind(NamedTuple):
    """What a scoreboard looks like."""
    white: bool                        # white digits, otherwise coloured ones on black
    card: float                        # width of a number, as part of the marked row
    slim: float                        # width of a number, as part of its height
    square: bool                       # narrow digits with corners, a 10 is twice as wide


# The known boards: the marked row holds the two numbers of the points only.
KINDS = [Kind(False, 0.285, 0.67, False),     # Donic: green and red points outside, the sets in white between them
         Kind(True, 0.17, 0.49, False),       # JOOLA, black: narrow white points far apart, the sets between them
         Kind(True, 0.35, 0.66, True)]        # JOOLA, green: the points side by side, the sets outside
ANY = [k._replace(white=w) for w in (False, True) for k in KINDS]     # tried where a board was marked


def norm(p):
    p = p - p.mean(-1, keepdims=True)
    return p / (np.linalg.norm(p, axis=-1, keepdims=True) + 1e-6)


def templates(kind: Kind):
    """[number][variant][pixels]; digits.png has one row per variant, the last one with square digits."""
    from PIL import Image
    a = np.asarray(Image.open(Path(__file__).with_name("digits.png")).convert("L"), np.float32)
    a = a.reshape(a.shape[0] // TH, TH, a.shape[1] // TW, TW).transpose(2, 0, 1, 3)
    a = a if kind.square else a[:, :-1]
    return norm(a.reshape(a.shape[0], a.shape[1], TW * TH))


workers = ThreadPoolExecutor(min(6, os.cpu_count() or 2))
halt = threading.Event()         # set: what is being searched or read is not wanted any more


class Stopped(Exception):
    pass


def go_on() -> None:
    if halt.is_set():
        raise Stopped


def ffmpeg(cmd: list[str]) -> subprocess.CompletedProcess:
    """Like subprocess.run, but ends at once when `halt` is set."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **NO_WINDOW)
    while True:
        try:
            out, err = p.communicate(timeout=0.2)
            return subprocess.CompletedProcess(cmd, p.returncode, out, err)
        except subprocess.TimeoutExpired:
            if halt.is_set():
                p.kill()
                p.communicate()
                raise Stopped from None


def read_frames(video: Path, quad, size: tuple[int, int]):
    """Board pictures [n][h][w][3] and the marked corners in them. Only key
    frames are decoded (the review copies have one every 0.5 s)."""
    q = np.array(quad, float) * size
    lo = np.maximum(0, np.floor(q.min(0) - 0.25 * np.ptp(q, 0) - 4)).astype(int)
    hi = np.minimum(size, np.ceil(q.max(0) + 0.25 * np.ptp(q, 0) + 4)).astype(int)
    w, h = (int(x) for x in hi - lo)
    f = min(1.0, 40 / max(1.0, np.linalg.norm(q[3] - q[0])))      # large boards: smaller is enough
    ow, oh = max(8, round(w * f)), max(8, round(h * f))
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-discard:v", "nokey", "-i", str(video), "-an", "-vf",
           f"fps={FPS},crop={w}:{h}:{lo[0]}:{lo[1]}:exact=1,scale={ow}:{oh}:flags=area", "-pix_fmt", "rgb24",
           "-f", "rawvideo", "-"]
    r = ffmpeg(cmd)
    a = np.frombuffer(r.stdout, np.uint8)
    n = len(a) // (ow * oh * 3)
    if r.returncode or n < 2:
        raise RuntimeError(r.stderr.decode(errors="replace").strip()[-300:] or "keine Bilder gelesen")
    return a[:n * ow * oh * 3].reshape(n, oh, ow, 3), (q - lo) * (ow / w, oh / h)


def plain(frames, kind: Kind):
    """[frame][y][x]: how colourful or how white each pixel is. patches() is much
    faster with a few of these, in memory they lie as it needs them: [y][x][frame]."""
    low = frames.min(3)
    return (low if kind.white else frames.max(3) - low).transpose(1, 2, 0).astype(np.float32, order="C").transpose(2, 0, 1)


def patches(frames, quad, side: int, kind: Kind, shifts=SHIFTS):
    """[frame][shift][pixels]: how colourful or how white each pixel of one number is. frames: colour pictures or plain() ones."""
    u, v = np.meshgrid(np.linspace(-MARGIN, 1 + MARGIN, TW), np.linspace(-MARGIN, 1 + MARGIN, TH))
    u = u * kind.card + (1 - kind.card if side else 0)
    g = sum(c[..., None] * quad[i] for i, c in enumerate(((1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v)))
    step = np.linalg.norm(quad[1] - quad[0]) * kind.card / 16
    n, h, w = frames.shape[:3]
    if frames.ndim == 3:
        import cv2
        x, y = (np.clip(g[..., i].ravel() + np.array(shifts)[:, i, None] * step, 0, m - 1.001).astype(np.float32) for i, m in enumerate((w, h)))
        return norm(cv2.remap(frames.transpose(1, 2, 0), x, y, cv2.INTER_LINEAR).reshape(len(shifts), TW * TH, n).transpose(2, 0, 1))
    flat = frames.reshape(n, h * w, 3)
    out = np.empty((n, len(shifts), TW * TH), np.float32)

    def one(k: int) -> None:
        x, y = (np.clip(g[..., i] + shifts[k][i] * step, 0, m - 1.001).ravel() for i, m in enumerate((w, h)))
        x0, y0 = x.astype(int), y.astype(int)
        fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
        at, c = y0 * w + x0, 0
        for i, f in ((at, (1 - fx) * (1 - fy)), (at + 1, fx * (1 - fy)), (at + w, (1 - fx) * fy), (at + w + 1, fx * fy)):
            c = c + flat[:, i] * f[:, None]
        r, gr, bl = c[..., 0], c[..., 1], c[..., 2]
        low = np.minimum(np.minimum(r, gr), bl)
        out[:, k] = norm(low if kind.white else np.maximum(np.maximum(r, gr), bl) - low)
    if len(shifts) == 1:
        one(0)
    else:
        list(workers.map(one, range(len(shifts))))
    return out


def refine(frames, quad, drawn, kind: Kind, steps=(2, 1, 0.5)):
    """Corners are clicked by hand: move them until the numbers look most
    like drawn digits in the frames where they can be seen."""
    some = frames[::max(1, len(frames) // 150)]
    flat = drawn.reshape(-1, TW * TH)

    def quality(q):
        best = np.stack([(patches(some, q, s, kind, [(0, 0)])[:, 0] @ flat.T).max(1) for s in (0, 1)])
        return float(np.sort(best, 1)[:, len(some) // 2:].mean())
    unit = np.linalg.norm(quad[1] - quad[0]) * kind.card / 16
    moves = [np.eye(8)[i].reshape(4, 2) for i in range(8)]
    moves += [np.tile(m, (4, 1)) for m in ([[1, 0]], [[0, 1]])]                   # the whole row
    top = quality(quad)
    for step in steps:
        for _ in range(3):
            before = top
            for m in moves:
                for sign in (step, -step):
                    q = quad + m * unit * sign
                    if (x := quality(q)) > top:
                        top, quad = x, q
            if top - before < 0.002:
                break
    return quad


def nudge(frames, quad, drawn, kind: Kind):
    """Corners clicked far off: move each number on its own, up to half its
    width, to where it looks most like a digit."""
    grid = [(dx, dy) for dx in range(-8, 9, 2) for dy in range(-8, 9, 2)]
    flat, out = drawn.reshape(-1, TW * TH), quad.copy()
    for s, corners in ((0, [0, 3]), (1, [1, 2])):
        fit = np.sort((patches(frames, quad, s, kind, grid) @ flat.T).max(2), 0)
        k = int(fit[len(fit) // 2:].mean(0).argmax())
        out[corners] += np.array(grid[k]) * np.linalg.norm(quad[1] - quad[0]) * kind.card / 16
    return out


def follow(frames, quad, drawn, kind: Kind, step: int = 40):
    """The board may be pushed a little during the set (turning a number is
    enough): where it stands in every stretch of 20 s. Returns the offset
    of every frame in pixels of the frames."""
    unit = np.linalg.norm(quad[1] - quad[0]) * kind.card / 16
    grid = [(dx, dy) for dx in range(-10, 11, 2) for dy in range(-6, 7, 2)]
    some = np.arange(0, len(frames), 2)
    flat = drawn.reshape(-1, TW * TH)
    fit = np.zeros((len(some), len(grid)), np.float32)
    for s in (0, 1):
        p = patches(frames[some], quad, s, kind, grid)
        fit += (p @ flat.T).max(2) / 2
    parts = [np.arange(i, min(i + step, len(frames))) for i in range(0, len(frames), step)]
    # per stretch the mean of the better half: a player hides the board in the others
    q = np.stack([np.sort(fit[(some >= p[0]) & (some <= p[-1])], 0)[-max(1, len(p) // 4):].mean(0) for p in parts])
    q -= 0.002 * np.abs(np.array(grid)).sum(1)
    move = 0.03 * (np.abs(np.array(grid)[:, None] - np.array(grid)[None]).sum(2) > 0)
    v, back = q[0], []
    for row in q[1:]:
        c = v[None] - move
        back.append(c.argmax(1))
        v = c.max(1) + row
    k = int(v.argmax())
    way = [k]
    for b in reversed(back):
        way.append(k := int(b[k]))
    out = np.empty((len(frames), 2))
    for p, k in zip(parts, reversed(way)):
        out[p] = np.array(grid[k]) * unit
    return out


def left_out(a: int, b: int) -> tuple[int, int] | None:
    """The result of a set if a:b is one point before its end: many umpires
    clear the board without turning the last point."""
    return next((s for s in ((a + 1, b), (a, b + 1)) if finished(*s)), None) if not finished(a, b) else None


def decode(sim, need: float, finals, several: bool = False):
    """Most likely score per frame, and how well it fits. After a point the
    score stays for at least GAP frames: a rally takes its time. several: a
    set may be followed by another one, from 0:0 again."""
    ev = [np.where(s < s.max(1, keepdims=True) - OTHER, -1.5, np.maximum(8 * (s - need), -1.5)) for s in sim]
    n, k = sim[0].shape
    none, step = -1e9, 3.0
    v = np.full((GAP, k, k), none)                   # frames since the last point, the score
    v[-1, 0, 0] = 0
    back = np.zeros((n, k, k), np.int8)              # how the point was made: 1 left, 2 right, 3 new set, 4 the numbers changed places
    stay = np.zeros((n, k, k), bool)                 # or the score was there for longer
    ends = np.array([[0.0 if finished(a, b) and (max(a, b) == 11 or abs(a - b) == 2) else NOT_SHOWN if left_out(a, b) else np.inf
                      for b in range(k)] for a in range(k)])
    ended = np.array([[finished(a, b) for b in range(k)] for a in range(k)])       # no more points then
    before = np.zeros(n, int)                        # the last score of the set before, if a set begins here
    for i in range(n):
        new = np.full_like(v, none)
        if i:                                        # the first picture shows 0:0
            left, right = new[0].copy(), new[0].copy()
            on = np.where(ended, none, v[-1]) - step
            left[1:], right[:, 1:] = on[:-1], on[:, :-1]
            back[i] = np.where(left >= right, 1, 2)
            new[0] = np.maximum(left, right)
            if several:
                over = v[-1] - ends - NEW_SET
                before[i] = over.argmax()
                if over.max() > new[0][0, 0]:
                    new[0][0, 0], back[i][0, 0] = over.max(), 3
                for a in range(5):
                    for x, y in ((a, 5), (5, a)):
                        if v[-1][y, x] - TURNED > new[0][x, y]:
                            new[0][x, y], back[i][x, y] = v[-1][y, x] - TURNED, 4
        new[1:] = v[:-1]
        stay[i] = v[-1] >= v[-2]
        new[-1] = np.maximum(v[-1], v[-2])
        v = new + (ev[0][i][:, None] + ev[1][i][None, :])[None]
    finals = [f for f in finals if max(f) < k]
    end = v.max(0)
    a, b = max(finals, key=lambda f: end[f]) if finals else np.unravel_index(end.argmax(), end.shape)
    age, end_score = int(v[:, a, b].argmax()), end[a, b]
    path = []
    for i in range(n - 1, -1, -1):
        path.append((int(a), int(b)))
        if age == 0:
            how = back[i][a, b]
            a, b = (a - 1, b) if how == 1 else (a, b - 1) if how == 2 else np.unravel_index(before[i], end.shape) if how == 3 else (b, a)
            age = GAP - 1
        elif age < GAP - 1 or not stay[i][a, b]:
            age -= 1
    return path[::-1], end_score


def suiting(frames, quad, kinds) -> list[tuple[float, Kind, np.ndarray]]:
    """How much the numbers look like drawn digits if this is a board of each
    kind, and the corners that suit it: (likeness, kind, corners), best first."""
    some = frames[::max(1, len(frames) // 150)]

    def one(kind: Kind):
        go_on()
        drawn, tries = templates(kind), []
        for start in (quad, nudge(some[::3], quad, drawn, kind)):
            q = refine(some, start, drawn, kind)
            tries.append((likeness(compare([patches(some, q, s, kind) for s in (0, 1)], [drawn, drawn])), kind, q))
        return tries[1] if tries[1][0] > tries[0][0] + 0.02 else tries[0]
    with ThreadPoolExecutor(min(6, os.cpu_count() or 2)) as pool:        # not `workers`: patches() waits for those
        return sorted(pool.map(one, kinds), key=lambda x: -x[0])


def numbers_seen(pics, quad, kind: Kind) -> list[int]:
    """How many different numbers can be seen on each side."""
    fit = compare([patches(pics, quad, s, kind) for s in (0, 1)], [templates(kind)] * 2)
    return [int((np.bincount(f.argmax(1)[f.max(1) > FIRST]) >= max(1, len(pics) // 75)).sum()) for f in fit]


def settle(pics, quad, kind: Kind) -> tuple[float, Kind, np.ndarray]:
    """Where the sets stand next to the points, a set and a point look like the
    two numbers as well: tries the neighbours too, returns the same as suiting()."""
    step = (quad[1] - quad[0] + quad[2] - quad[3]) / 2 * (1 - kind.card)
    with ThreadPoolExecutor(3) as pool:
        return changing(pics, list(pool.map(lambda n: suiting(pics, quad + n * step, [kind])[0], (0, -1, 1))))


def changing(pics, tries, near: float = 0.1):
    """Of what looks like numbers the pair that both change the most: these are
    the points, sets hardly ever change. tries: see suiting(), the first one wins a tie.
    near: how much less one may look like numbers than the best one."""
    top = max(t[0] for t in tries)
    return max((t for t in tries if t[0] > top - near), key=lambda t: min(numbers_seen(pics, t[2], t[1])))


class Look(NamedTuple):
    """One way to see the marked place: as a board of this kind."""
    kind: Kind
    pic: list                          # per side the pictures of the number, see patches()
    fit: list                          # per side [frame][number], how much it looks like the drawn ones
    score: float                       # how well the best sequence of scores fits


def compare(pic, use) -> list:
    return [np.stack([(p @ t.T).max((1, 2)) for t in tt], 1) for p, tt in zip(pic, use)]


def look(frames, q, kind: Kind, finals=(), several: bool = False) -> Look:
    drawn = templates(kind)
    q = refine(frames, q, drawn, kind)
    off = follow(frames, q, drawn, kind)
    places, which, many = np.unique(off, axis=0, return_inverse=True, return_counts=True)
    if len(places) > 1:                          # pushed: fit the corners again where it stood longest
        k = many.argmax()
        q = refine(frames[which.ravel() == k], q + places[k], drawn, kind)
        off = follow(frames, q, drawn, kind)
    pic = [np.empty((len(frames), len(SHIFTS), TW * TH), np.float32) for _ in (0, 1)]
    for o in np.unique(off, axis=0):
        at = np.flatnonzero((off == o).all(1))
        for s in (0, 1):
            pic[s][at] = patches(frames[at], q + o, s, kind)
    fit = compare(pic, [drawn, drawn])
    return Look(kind, pic, fit, decode(fit, FIRST, () if several else finals, several)[1])


def read_board(video: Path, quad, size: tuple[int, int], finals=(), both: bool = True, several: bool = False, kinds=ANY) -> dict:
    """finals: possible results of the set, both: in either order. Returns
    points [[not before, not after, left, right], ...], visible (0..1), final,
    like (see likeness) and the number of sets. several: there may be more than one set, and
    finals does not count. A new set is in points as 0:0; the same score the
    other way round means that the numbers changed places."""
    frames, q = read_frames(video, quad, size)
    finals = {f for a, b in finals for f in (((a, b), (b, a)) if both else ((a, b),))}
    tries = suiting(frames, q, kinds)
    tries = [t for t in tries[:2] if t[0] > tries[0][0] - 0.1]       # two kinds may look alike: which one makes a better set?
    seen_as = max((look(frames, q, kind, finals, several) for _, kind, q in tries), key=lambda x: x.score)
    pic, drawn, like = seen_as.pic, templates(seen_as.kind), likeness(seen_as.fit)
    use, need = [drawn, drawn], FIRST
    for turn in range(5):
        fit = compare(pic, use) if turn else seen_as.fit
        path, score = decode(fit, need, () if several else finals, several)
        if turn == 4:
            break
        for s in (0, 1):                             # learn this board's digits from the clear frames
            new = []
            for k in range(len(drawn)):
                idx = [i for i in range(len(path)) if path[i][s] == k and fit[s][i, k] > max(need, fit[s][i].max() - LEARN)]
                if len(idx) >= 3:
                    best = [pic[s][i][(pic[s][i] @ use[s][k].T).max(1).argmax()] for i in idx]
                    new.append(np.repeat(norm(np.median(best, 0))[None], drawn.shape[1], 0))
                else:
                    new.append(drawn[k])
            use[s] = np.stack(new)
        need = SURE
    seen = np.array([[fit[s][i, path[i][s]] > SURE for s in (0, 1)] for i in range(len(path))])
    points, last = [], len(path) - 1
    while last and path[last] == (0, 0):         # cleared after the last set
        last -= 1
    path = path[:last + 1] if last else path
    for i in range(1, len(path)):
        (a, b), (x, y) = path[i - 1], path[i]
        if (x, y) == (0, 0) != (a, b) or (x, y) == (b, a) != (a, b):
            both = seen[:len(path)].all(1)
            lo, hi = i - 1, i
            while lo > 0 and path[lo] == path[i - 1] and not both[lo]:
                lo -= 1
            while hi < len(path) - 1 and path[hi] == path[i] and not both[hi]:
                hi += 1
            points.append([lo / FPS, hi / FPS, x, y])
            continue
        for s in (0, 1):
            if path[i][s] == path[i - 1][s]:
                continue
            x, y = i - 1, i
            while x > 0 and path[x][s] == path[i - 1][s] and not seen[x][s]:
                x -= 1
            while y < len(path) - 1 and path[y][s] == path[i][s] and not seen[y][s]:
                y += 1
            points.append([x / FPS, y / FPS, *path[i]])
    return {"points": points, "visible": round(float(seen.mean()), 2), "final": list(path[-1]),
            "score": round(float(score), 1), "like": round(like, 2), "kind": seen_as.kind, "sets": 1 + sum(p[2:] == [0, 0] for p in points)}


def some_frames(video: Path, size: tuple[int, int], duration: float, frames: int, crop: str = ""):
    """Pictures [n][h][w][3] from the whole video, evenly spread. size: of the pictures."""
    w, h = size
    r = ffmpeg(["ffmpeg", "-nostdin", "-v", "error", "-discard:v", "nokey", "-i", str(video), "-an", "-vf",
                f"fps={frames / max(duration, 1):.6f},{crop}scale={w}:{h}:flags=area", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    a = np.frombuffer(r.stdout, np.uint8)
    n = len(a) // (w * h * 3)
    if r.returncode or n < 4:
        raise RuntimeError(r.stderr.decode(errors="replace").strip()[-300:] or "keine Bilder gelesen")
    return a[:n * w * h * 3].reshape(n, h, w, 3)


def find_places(pictures, heights=(20, 26, 34, 44), apart: float = 40, kinds=KINDS, thin=(1, 0.7)) -> list[tuple[float, list, Kind]]:
    """Places where two numbers stand side by side and change during the
    video: (score, corners in 0..1, kind), best first. A wall may look like one
    digit all the time, but only a scoreboard shows many different ones.
    thin: how narrow the numbers may be, less than 1 on a board seen from the side."""
    import cv2
    h, w = pictures.shape[1:3]
    size, seen = (w, h), {white: [] for white in {k.white for k in kinds}}
    for f in pictures:
        go_on()
        for white, pics in seen.items():
            pics.append(f.min(2) if white else f.max(2) - f.min(2))
    dh, full = 12, 1 + 2 * MARGIN                        # height of a digit in the shrunken pictures

    def search(job):
        kind, height, shear, narrow = job
        drawn = templates(kind)[:10, -1 if kind.square else 0].reshape(10, TH, TW)
        drawn = (drawn - drawn.min((1, 2), keepdims=True)).astype(np.float32)
        dw, wide = max(4, round(dh * kind.slim * narrow)), (1 - kind.card) / kind.card      # distance of the numbers in digit widths
        f = dh / height
        pics = []
        for c in seen[kind.white]:
            go_on()
            pics.append(cv2.resize(c, None, fx=f, fy=f, interpolation=cv2.INTER_AREA).astype(np.float32))
        slope = -0.1 * np.sign(shear)                    # the row rises towards the far side
        off = np.array([max(0, -shear) * dh, max(0, -slope) * dw])
        m = np.float32([[dw * full / TW, shear * dh * full / TH, off[0]], [slope * dw * full / TW, dh * full / TH, off[1]]])
        box = (int(np.ceil(dw * full + abs(shear) * dh)), int(np.ceil(dh * full + abs(slope) * dw)))
        if any(p.shape[0] <= box[1] or p.shape[1] <= box[0] + 1.2 * wide * dw for p in pics):
            return []
        total = 0
        for d in drawn:                                  # second best fit of every digit over time
            t, first, second = cv2.warpAffine(d, m, box), None, None
            for p in pics:
                go_on()
                x = cv2.matchTemplate(p, t, cv2.TM_CCOEFF_NORMED)
                if first is None:
                    first, second = x, np.full_like(x, -1)
                else:
                    second = np.maximum(second, np.minimum(first, x))
                    first = np.maximum(first, x)
            total = total + np.clip(second, 0, 1)
        total /= len(drawn)
        out = []
        for gap in (0.88, 1, 1.12):
            dx = round(gap * wide * dw)
            for dy in range(round(slope * dx * 0.7) - 1, round(slope * dx * 0.7) + 2):
                up, down = max(0, -dy), max(0, dy)
                both = np.minimum(total[up:total.shape[0] - down, :-dx], total[down:total.shape[0] - up, dx:])
                if not both.size:
                    continue
                y, x = np.unravel_index(both.argmax(), both.shape)
                mid = m[:, :2] @ (TW / 2, TH / 2) + m[:, 2] + (x, y + up)
                row = np.array([dx, dy]) / (1 - kind.card)    # the marked row, seen from the middle of the left number
                left, tall = mid - row * kind.card / 2, np.array([shear * dh, dh]) / 2
                quad = np.array([left - tall, left + row - tall, left + row + tall, left + tall]) / f / size
                out.append((float(both[y, x]), np.clip(quad, 0, 1).tolist(), kind))
        return out

    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(min(6, os.cpu_count() or 2)) as pool:
            jobs = [(kind, height, shear, narrow) for kind in kinds for height in heights for shear in (-0.35, 0, 0.35) for narrow in thin]
            found = sorted((c for cs in pool.map(search, jobs) for c in cs), key=lambda c: -c[0])
    finally:
        cv2.setNumThreads(threads)
    best: list[tuple[float, list, Kind]] = []
    for score, quad, kind in found:                            # one per place and kind: the sets may stand between the points
        mid = np.mean(quad, 0) * size
        if all(k != kind or np.linalg.norm(mid - np.mean(q, 0) * size) > apart for _, q, k in best):
            best.append((score, quad, kind))
    return best


def best_size(frames, q, kind: Kind, quick: bool = False) -> tuple[float, Kind, np.ndarray]:
    """The place is known, but the size of the numbers only roughly, and on a
    board seen from the side they are narrower. Half a digit looks like
    another one, so the wrong size may fit almost as well: several are fitted
    closely, then the likeness counts and how much the numbers change. Corners
    in pixels, returns the same as suiting(). quick: only good enough to tell
    a scoreboard from something else."""
    drawn = templates(kind)
    flat = drawn.reshape(-1, TW * TH)
    some = frames[::max(1, len(frames) // 60)]
    few, some = plain(some[::2], kind), plain(some, kind)
    shifts = [(dx, dy) for dx in (-8, -4, 0, 4, 8) for dy in (-4, 0, 4)]
    mid, across, down = q.mean(0), (q[1] - q[0] + q[2] - q[3]) / 4, (q[3] - q[0] + q[2] - q[1]) / 4
    tries = []
    for i, wx in enumerate(WIDER):
        go_on()
        for j, wy in enumerate(WIDER):
            if not 0.45 < wx / wy < 1.25:
                continue
            a, d = across * wx, down * wy
            c = np.array([mid - a - d, mid + a - d, mid + a + d, mid - a + d])
            fit = sum((patches(few, c, s, kind, shifts) @ flat.T).max(2) for s in (0, 1)) / 2     # [frame][shift]
            score = np.sort(fit, 0)[len(fit) // 2:].mean(0)
            k = int(score.argmax())
            tries.append((float(score[k]), i, j, c + np.array(shifts[k]) * np.linalg.norm(c[1] - c[0]) * kind.card / 16))
    sizes: list[tuple] = []
    for t in sorted(tries, key=lambda t: -t[0]):         # not next to each other
        if len(sizes) < (3 if quick else 5) and all(max(abs(t[1] - b[1]), abs(t[2] - b[2])) > 1 for b in sizes):
            sizes.append(t)

    def fitted(q, steps):
        go_on()
        q = refine(some, q, drawn, kind, steps)
        return likeness(compare([patches(some, q, s, kind) for s in (0, 1)], [drawn, drawn])), kind, q
    starts = [q for t in sizes for q in ((t[3],) if quick else (t[3], nudge(few, t[3], drawn, kind)))]
    found = sorted((fitted(q, (2,)) for q in starts), key=lambda t: -t[0])
    return changing(some, found if quick else [fitted(t[2], (1, 0.5)) for t in found[:3]], 0.05)


def scoreboards(pictures, places) -> list[tuple[Kind, list, list]]:
    """Those of find_places() where both numbers change, the most first:
    (kind, corners as found, corners fitted), in 0..1."""
    size = np.array([pictures.shape[2], pictures.shape[1]])

    def fit(place):
        _, quad, kind = place
        q = np.array(quad) * size
        more = np.ptp(q, 0) + 10
        lo, hi = np.maximum(0, q.min(0) - more).astype(int), np.minimum(size, q.max(0) + more).astype(int)
        cut = pictures[:, lo[1]:hi[1], lo[0]:hi[0]]
        like, _, q = best_size(cut, q - lo, kind, True)
        seen = numbers_seen(cut, q, kind)
        return min(seen) if sum(seen) >= 6 else 0, like, kind, quad, ((q + lo) / size).tolist()
    found: list[tuple] = []
    with ThreadPoolExecutor(min(6, os.cpu_count() or 2)) as pool:
        for i in range(0, len(places), 6):
            found += [f for f in pool.map(fit, places[i:i + 6]) if f[0]]
            if any(f[0] >= 6 and f[1] > LIKE for f in found):            # clear
                break
    return [f[2:] for f in sorted(found, key=lambda f: (-f[0], -f[1]))]


def fit_size(video: Path, quads, size: tuple[int, int], kind: Kind) -> list:
    """best_size() with many more pictures of the place, from several first guesses."""
    quads = np.array(quads, float)
    lo, hi = quads.min((0, 1)), quads.max((0, 1))
    more = (hi - lo) * 0.5
    wide = np.clip([lo - more, [hi[0] + more[0], lo[1] - more[1]], hi + more, [lo[0] - more[0], hi[1] + more[1]]], 0, 1)
    frames, box = read_frames(video, wide, size)
    scale = np.linalg.norm(box[1] - box[0]) / np.linalg.norm((wide[1] - wide[0]) * size)
    some = frames[::max(1, len(frames) // 60)]
    best = changing(some, [best_size(some, box[0] + (q - wide[0]) * size * scale, kind) for q in quads], 0.05)[2]
    return np.clip(wide[0] + (best - box[0]) / scale / size, 0, 1).tolist()


def likeness(sims) -> float:
    """How much the numbers look like drawn digits where they can be seen, the
    worse one of the two. sims: per side [frame][number]."""
    return min(float(np.sort(s.max(1))[len(s) // 2:].mean()) for s in sims)


def locate(video: Path, quad, size: tuple[int, int], duration: float) -> tuple[list, list[Kind]]:
    """The numbers within what was marked by hand: often that is the whole
    board, and then something else in it may be taken for a number. Returns
    the corners and what kinds of board it may be."""
    q = np.array(quad, float) * size
    tall = np.linalg.norm(q[3] - q[0] + q[2] - q[1]) / 2
    more = np.maximum(0.15 * np.ptp(q, 0), 0.6 * tall) + 4     # the mark may also be too small
    lo = np.maximum(0, np.floor(q.min(0) - more)).astype(int)
    hi = np.minimum(size, np.ceil(q.max(0) + more)).astype(int)
    f = min(1.0, 80 / max(1.0, tall))
    w, h = (max(8, round(x * f)) for x in (hi - lo).tolist())
    pics = some_frames(video, (w, h), duration, 150, "crop={}:{}:{}:{}:exact=1,".format(*(hi - lo), *lo))
    marked = suiting(pics, (q - lo) * f, ANY)[0]
    places = find_places(pics, [tall * f * x for x in (0.4, 0.5, 0.63, 0.8, 1.0)], tall * f / 3)[:6]
    with ThreadPoolExecutor(4) as pool:
        near = [(marked[2], marked[1])] + [(np.array(p[1]) * (w, h), p[2]) for p in places]
        tries = list(pool.map(lambda p: best_size(pics, *p), near))
    best = changing(pics, [marked, *tries])
    if best is marked:                                   # marked well
        return quad, ANY
    best = settle(pics, best[2], best[1])
    return np.clip((best[2] / f + lo) / size, 0, 1).tolist(), [best[1]]


def finished(a: int, b: int) -> bool:
    return max(a, b) >= 11 and abs(a - b) >= 2


def split(points) -> list[list[list]]:
    """The points of every set. If its last one was never turned it is added:
    played after the one before and before the board was cleared."""
    sets: list[list[list]] = [[]]
    for p in [*points, [float("inf"), float("inf"), 0, 0]]:
        if p[2:4] != [0, 0]:
            sets[-1].append(p)
            continue
        if sets[-1] and (end := left_out(*sets[-1][-1][2:4])):
            sets[-1].append([sets[-1][-1][1], p[0], *end])
        sets.append([])
    return sets[:-1]


def side_of(final, results) -> str | None:
    """Which player has the left number, judged by the reported set results.
    The report may be wrong, so the nearest one counts, if it is close and
    clearly nearer than with the players the other way round. The page does the same (whoLeft)."""
    a, b = final
    top = min((abs(a - x) + abs(b - y) for x, y in results), default=99)
    bottom = min((abs(a - y) + abs(b - x) for x, y in results), default=99)
    near, clear = min(top, bottom), abs(top - bottom)
    if not clear or near > 5 or (near > 3 and clear < 5) or (near and len(results) > 1 and (near > 3 or clear < 4)):
        return None
    return "top" if top < bottom else "bottom"


def far(final, results) -> int:
    a, b = final
    return min((min(abs(a - x) + abs(b - y), abs(a - y) + abs(b - x)) for x, y in results), default=0)


def misfit(res: dict, results) -> int:
    """How far what was read is from the reported results, 0 if there are none."""
    if res["sets"] == 1 or not results:
        return far(res["final"], results)
    read = [s[-1][2:4] if s else (0, 0) for s in split(res["points"])]
    n = len(read)                                        # the video may hold only some of the sets of the match, one after the other
    return min((max(far(a, [b]) for a, b in zip(read, results[i:])) for i in range(len(results) - n + 1)), default=99)


def plausible(res: dict, visible: float = 0.25) -> bool:
    """Read without knowing the result: does it look like a set (or several)?"""
    pts = res["points"]
    if res["visible"] < visible or res["like"] < LIKE or res["sets"] == 1 and max(res["final"]) < 9:
        return False
    if res["sets"] > 1 and min(sum(s[-1][2 + k] for s in split(pts) if s) for k in (0, 1)) <= res["sets"]:
        return False                                     # one of the numbers hardly ever changes: that is the sets
    seen = [p[1] for p in pts]                           # points need time: five took 30 s at least
    return sum(b - a < 25 for a, b in zip(seen, seen[4:])) <= res["sets"]


def try_board(video: Path, quad, size: tuple[int, int], finals=(), visible: float = 0.25, several: bool = False,
              kinds=ANY, res: dict | None = None) -> dict | None:
    """What the board at this place shows, or None if that is not a set. The
    reported result is taken if it fits the pictures almost as well, e.g.
    because the last point is hidden; otherwise the board is right. several:
    the video may hold more than one set. res: what read_board() found there, if that is known already."""
    res = res or read_board(video, quad, size, several=several, kinds=kinds)
    if not plausible(res, visible):
        return None
    if res["sets"] > 1:
        return {"quad": quad, **res}
    a, b = res["final"]
    more = [f for x, y in finals for f in ((x, y), (y, x)) if f[0] >= a and f[1] >= b]     # never fewer points
    if more and (len(finals) == 1 or not finished(a, b)):       # a set that is over may look like another one of the match
        known = read_board(video, quad, size, more, both=False, kinds=[res["kind"]])
        if plausible(known, visible) and res["score"] - known["score"] <= TRUST:
            res = known
    return {"quad": quad, **res}


def read_marked(video: Path, quad, size: tuple[int, int], duration: float, finals=(), several: bool = False) -> dict | None:
    """The scoreboard marked by hand. If that is not one, or not the result
    that was reported, it may stand somewhere else."""
    quad, kinds = locate(video, quad, size, duration)
    seen = read_board(video, quad, size, several=several, kinds=kinds)
    res = try_board(video, quad, size, finals, several=several, res=seen)
    if res and misfit(res, finals) <= 3:
        return res
    other = find_board(video, size, duration, finals, several)
    if other and (not res or misfit(other, finals) < misfit(res, finals)):
        return other
    return res or try_board(video, quad, size, finals, 0.12, several, res=seen)


def find_board(video: Path, size: tuple[int, int], duration: float, finals=(), several: bool = False) -> dict | None:
    """Search the whole picture for a scoreboard and read it. A place that
    does not fit the reported result is only taken if no other one does."""
    other = None
    pics = some_frames(video, size, duration, 45)
    for kind, *quads in scoreboards(pics, find_places(pics[::3])[:20])[:3]:
        quad = settle(pics, np.array(fit_size(video, quads, size, kind)) * size, kind)[2]
        if sum(numbers_seen(pics, quad, kind)) < 7:      # boards: 10 and more, other things: up to 6
            continue
        if res := try_board(video, np.clip(quad / size, 0, 1).tolist(), size, finals, several=several, kinds=[kind]):
            if misfit(res, finals) <= 3:
                return res
            other = other or (res if res["sets"] > 1 or finished(*res["final"]) else None)
    return other


if __name__ == "__main__":
    from ttcut import probe_video
    corners = [tuple(float(x) for x in a.split(",")) for a in sys.argv[2:6]]
    res = [tuple(int(x) for x in a.split(":")) for a in sys.argv[6:]]
    r = read_board(Path(sys.argv[1]), corners, probe_video(Path(sys.argv[1]))[:2], res, several=not res)
    for n, pts in enumerate(split(r["points"]), 1):
        print(f"Satz {n}: {len(pts)} Punkte bis {pts[-1][2]}:{pts[-1][3]}" if pts else f"Satz {n}: kein Punkt")
        for a, b, x, y in pts:
            print(f"  {x}:{y}  zwischen {a:.1f} und {b:.1f} s")
    print(f"Ziffern {r['visible']:.0%} der Zeit lesbar")
