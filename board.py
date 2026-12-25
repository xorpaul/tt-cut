#!/usr/bin/env python3
"""Reads a flip scoreboard standing in the hall ("Anzeigetafel").

The user marks the row of digits once (four corners, from the upper left
corner of the left number to the lower left one, clockwise). Two frames per
second are compared with drawn digits (digits.png), then the most likely
sequence of scores is searched: it starts at 0:0 and only ever goes up by one
point, so moments in which a player hides the board or the digits are
misread do not matter. The digits of this board are learned on the way.

    python board.py VIDEO x,y x,y x,y x,y [11:8]     (corners in 0..1)
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

NO_WINDOW = {"creationflags": 0x08000000} if os.name == "nt" else {}   # CREATE_NO_WINDOW
FPS = 2
TW, TH, MARGIN = 20, 30, 0.12          # size of a digit picture, border around the digit
TOP = 20                               # highest score of one player
CARD = 0.285                           # width of a number, as part of the marked row
SHIFTS = [(dx, dy) for dx in (-2, -1, 0, 1, 2) for dy in (-2, -1, 0, 1, 2)]   # 1/16 of a number's width
FIRST, SURE = 0.62, 0.75               # similarity needed with drawn / learned digits


def norm(p):
    p = p - p.mean(-1, keepdims=True)
    return p / (np.linalg.norm(p, axis=-1, keepdims=True) + 1e-6)


def templates():
    """[number][variant][pixels]; digits.png has one row per variant."""
    from PIL import Image
    a = np.asarray(Image.open(Path(__file__).with_name("digits.png")).convert("L"), np.float32)
    a = a.reshape(a.shape[0] // TH, TH, a.shape[1] // TW, TW).transpose(2, 0, 1, 3)
    return norm(a.reshape(a.shape[0], a.shape[1], TW * TH))


def read_frames(video: Path, quad, size: tuple[int, int]):
    """Board pictures [n][h][w][3] and the marked corners in them. Only key
    frames are decoded (the review copies have one every 0.5 s)."""
    q = np.array(quad, float) * size
    lo = np.maximum(0, np.floor(q.min(0) - 0.25 * np.ptp(q, 0) - 4)).astype(int)
    hi = np.minimum(size, np.ceil(q.max(0) + 0.25 * np.ptp(q, 0) + 4)).astype(int)
    w, h = (int(x) for x in hi - lo)
    f = min(1.0, 40 / max(1.0, np.linalg.norm(q[3] - q[0])))      # large boards: smaller is enough
    ow, oh = max(8, round(w * f)), max(8, round(h * f))
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-skip_frame", "nokey", "-i", str(video), "-an", "-vf",
           f"fps={FPS},crop={w}:{h}:{lo[0]}:{lo[1]}:exact=1,scale={ow}:{oh}:flags=area", "-pix_fmt", "rgb24",
           "-f", "rawvideo", "-"]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **NO_WINDOW)
    a = np.frombuffer(r.stdout, np.uint8)
    n = len(a) // (ow * oh * 3)
    if r.returncode or n < 2:
        raise RuntimeError(r.stderr.decode(errors="replace").strip()[-300:] or "keine Bilder gelesen")
    return a[:n * ow * oh * 3].reshape(n, oh, ow, 3), (q - lo) * (ow / w, oh / h)


def patches(frames, quad, side: int, shifts=SHIFTS):
    """[frame][shift][pixels]: how colourful each pixel of one number is."""
    u, v = np.meshgrid(np.linspace(-MARGIN, 1 + MARGIN, TW), np.linspace(-MARGIN, 1 + MARGIN, TH))
    u = u * CARD + (1 - CARD if side else 0)
    g = sum(c[..., None] * quad[i] for i, c in enumerate(((1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v)))
    step = np.linalg.norm(quad[1] - quad[0]) * CARD / 16
    h, w = frames.shape[1:3]
    out = np.empty((len(frames), len(shifts), TW * TH), np.float32)
    for k, s in enumerate(shifts):
        x, y = (np.clip(g[..., i] + s[i] * step, 0, m - 1.001) for i, m in enumerate((w, h)))
        x0, y0 = x.astype(int), y.astype(int)
        fx, fy = (x - x0)[..., None], (y - y0)[..., None]
        c = (frames[:, y0, x0] * (1 - fx) * (1 - fy) + frames[:, y0, x0 + 1] * fx * (1 - fy)
             + frames[:, y0 + 1, x0] * (1 - fx) * fy + frames[:, y0 + 1, x0 + 1] * fx * fy)
        out[:, k] = (c.max(-1) - c.min(-1)).reshape(len(frames), -1)
    return norm(out)


def refine(frames, quad, drawn):
    """Corners are clicked by hand: move them until the numbers look most
    like drawn digits in the frames where they can be seen."""
    some = frames[::max(1, len(frames) // 150)]
    flat = drawn.reshape(-1, TW * TH)

    def quality(q):
        best = np.stack([(patches(some, q, s, [(0, 0)])[:, 0] @ flat.T).max(1) for s in (0, 1)])
        return float(np.sort(best, 1)[:, len(some) // 2:].mean())
    unit = np.linalg.norm(quad[1] - quad[0]) * CARD / 16
    moves = [np.eye(8)[i].reshape(4, 2) for i in range(8)]
    moves += [np.tile(m, (4, 1)) for m in ([[1, 0]], [[0, 1]])]                   # the whole row
    top = quality(quad)
    for step in (2, 1, 0.5):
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


def decode(sim, need: float, finals):
    """Most likely score per frame, and how well it fits."""
    ev = [np.maximum(8 * (s - need), -1.5) for s in sim]
    n, k = sim[0].shape
    none, step = -1e9, 3.0
    v = np.full((k, k), none)
    v[0, 0] = 0
    back = np.empty((n, k, k), np.int8)
    for i in range(n):
        left, right = np.full((k, k), none), np.full((k, k), none)
        left[1:], right[:, 1:] = v[:-1] - step, v[:, :-1] - step
        c = np.stack([v, left, right])
        back[i] = c.argmax(0)
        v = c.max(0) + ev[0][i][:, None] + ev[1][i][None, :]
    finals = [f for f in finals if max(f) < k]
    a, b = max(finals, key=lambda f: v[f]) if finals else np.unravel_index(v.argmax(), v.shape)
    path = []
    for i in range(n - 1, -1, -1):
        path.append((int(a), int(b)))
        a, b = a - (back[i][a, b] == 1), b - (back[i][a, b] == 2)
    return path[::-1]


def read_board(video: Path, quad, size: tuple[int, int], finals=()) -> dict:
    """finals: possible results of the set; both orders are tried. Returns
    points [[not before, not after, left, right], ...], visible (0..1), final."""
    frames, q = read_frames(video, quad, size)
    finals = {f for a, b in finals for f in ((a, b), (b, a))}
    drawn = templates()
    q = refine(frames, q, drawn)
    pic = [patches(frames, q, s) for s in (0, 1)]
    use, need = [drawn, drawn], FIRST
    for turn in range(5):
        fit = [np.stack([(p @ t.T).max((1, 2)) for t in tt], 1) for p, tt in zip(pic, use)]
        path = decode(fit, need, finals)
        if turn == 4:
            break
        for s in (0, 1):                             # learn this board's digits from the clear frames
            new = []
            for k in range(len(drawn)):
                idx = [i for i in range(len(path)) if path[i][s] == k and fit[s][i, k] > need]
                if len(idx) >= 3:
                    best = [pic[s][i][(pic[s][i] @ use[s][k].T).max(1).argmax()] for i in idx]
                    new.append(np.repeat(norm(np.median(best, 0))[None], drawn.shape[1], 0))
                else:
                    new.append(drawn[k])
            use[s] = np.stack(new)
        need = SURE
    seen = np.array([[fit[s][i, path[i][s]] > SURE for s in (0, 1)] for i in range(len(path))])
    points = []
    for i in range(1, len(path)):
        for s in (0, 1):
            if path[i][s] == path[i - 1][s]:
                continue
            x, y = i - 1, i
            while x > 0 and path[x][s] == path[i - 1][s] and not seen[x][s]:
                x -= 1
            while y < len(path) - 1 and path[y][s] == path[i][s] and not seen[y][s]:
                y += 1
            points.append([x / FPS, y / FPS, *path[i]])
    return {"points": points, "visible": round(float(seen.mean()), 2), "final": list(path[-1])}


if __name__ == "__main__":
    from ttcut import probe_video
    corners = [tuple(float(x) for x in a.split(",")) for a in sys.argv[2:6]]
    res = [tuple(int(x) for x in a.split(":")) for a in sys.argv[6:]]
    r = read_board(Path(sys.argv[1]), corners, probe_video(Path(sys.argv[1]))[:2], res)
    print(f"{len(r['points'])} Punkte bis {r['final'][0]}:{r['final'][1]}, Ziffern {r['visible']:.0%} der Zeit lesbar")
    for a, b, x, y in r["points"]:
        print(f"  {x}:{y}  zwischen {a:.1f} und {b:.1f} s")
