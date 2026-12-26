"""Thumbnail for YouTube: a frame of the match with up to three lines of text
(event or teams at the top, round and players at the bottom)."""
from __future__ import annotations

import functools
import subprocess
from pathlib import Path

FONT = Path(__file__).resolve().parent / "fonts" / "Exo.ttf"      # SIL Open Font License, see Exo-OFL.txt
SIZE = (1280, 720)
TEXT_WIDTH = 1240
STROKE = 7
# line: centre of the capitals and their largest height; long lines get smaller
LINES = {"top": (78, 80), "middle": (552, 57), "bottom": (648, 74)}
STRIP_COLUMNS, STRIP_ROWS, STRIP_STEP = 6, 2, 0.25     # frames around a serve to choose from
STRIP_FIRST = 0.25                                     # after the start of the rally
SERVE = 1.5                                            # usual time of the toss after the start


@functools.lru_cache(maxsize=64)
def _font(size: int):
    from PIL import ImageFont
    f = ImageFont.truetype(str(FONT), size)
    f.set_variation_by_axes([800])
    return f


def _cap_height(size: int) -> int:
    box = _font(size).getbbox("H", anchor="ls")
    return box[3] - box[1]


def fit_font(text: str, cap: int):
    """The largest font with capitals up to `cap` pixels with which the line fits."""
    size = 10
    while _cap_height(size + 1) <= cap and _font(size + 1).getlength(text) <= TEXT_WIDTH:
        size += 1
    return _font(size), _cap_height(size)


def crop_box(width: int, height: int, zoom: float = 1.0, cx: float = 0.5, cy: float = 0.5) -> tuple[float, float, float, float]:
    """The 16:9 part of the frame, `zoom` times smaller than the largest one,
    around (cx, cy) (0 to 1), moved so that it stays inside."""
    w = min(width, height * SIZE[0] / SIZE[1]) / max(1.0, zoom)
    h = w * SIZE[1] / SIZE[0]
    x = min(max(0.0, cx * width - w / 2), width - w)
    y = min(max(0.0, cy * height - h / 2), height - h)
    return x, y, x + w, y + h


def crop(frame, zoom: float = 1.0, cx: float = 0.5, cy: float = 0.5):
    from PIL import Image
    return frame.convert("RGB").resize(SIZE, Image.LANCZOS, box=crop_box(*frame.size, zoom, cx, cy))


def blur_areas(frame, areas: list[tuple[float, float, float, float]]):
    """The frame with these parts (x0, y0, x1, y1, each 0 to 1) made unreadable, e.g. a burnt-in scoreboard."""
    from PIL import Image, ImageDraw, ImageFilter
    out = frame.convert("RGB")                   # a copy when it is RGB already
    if out is frame:
        out = frame.copy()
    for x0, y0, x1, y1 in areas:
        x0, x1 = sorted(round(min(1.0, max(0.0, x)) * out.width) for x in (x0, x1))
        y0, y1 = sorted(round(min(1.0, max(0.0, y)) * out.height) for y in (y0, y1))
        w, h = x1 - x0, y1 - y0
        if w < 2 or h < 2:
            continue
        soft = max(1, min(w, h) // 12)           # the edge fades outside of the area: all of it is unreadable
        box = (max(0, x0 - 3 * soft), max(0, y0 - 3 * soft), min(out.width, x1 + 3 * soft), min(out.height, y1 + 3 * soft))
        part = out.crop(box)
        mask = Image.new("L", part.size)
        ImageDraw.Draw(mask).rectangle((x0 - box[0] - 2 * soft, y0 - box[1] - 2 * soft,
                                        x1 - box[0] + 2 * soft, y1 - box[1] + 2 * soft), fill=255)
        out.paste(part.filter(ImageFilter.GaussianBlur(max(6, min(w, h) / 3))), box[:2],
                  mask.filter(ImageFilter.GaussianBlur(soft / 2)))
    return out


@functools.lru_cache(maxsize=4)
def _text_masks(top: str, middle: str, bottom: str) -> tuple:
    """Shadow, black edge and white letters; kept, because drawing them takes longer than all the rest."""
    from PIL import Image, ImageDraw, ImageFilter
    shadow, edge, letters = (Image.new("L", SIZE) for _ in range(3))
    for key, text in (("top", top), ("middle", middle), ("bottom", bottom)):
        text = " ".join(text.split()).upper()
        if text:
            centre, cap = LINES[key]
            font, height = fit_font(text, cap)
            at = (SIZE[0] / 2, centre + height / 2)
            for mask, stroke in ((shadow, STROKE + 2), (edge, STROKE), (letters, 0)):
                ImageDraw.Draw(mask).text(at, text, font=font, fill=255, anchor="ms", stroke_width=stroke)
    return shadow.filter(ImageFilter.GaussianBlur(4)), edge, letters


def draw_text(picture, top: str = "", middle: str = "", bottom: str = ""):
    """The lines in white capitals with a black edge and a soft shadow on a picture of SIZE."""
    out = picture.copy()
    for mask, colour in zip(_text_masks(top, middle, bottom), ((0, 0, 0), (0, 0, 0), (255, 255, 255))):
        out.paste(colour, (0, 0), mask)
    return out


def rally_starts(video: str, detector: str = "") -> list[float]:
    """Starts of the rallies as in "Schnitt prüfen" (with some time before the
    serve), else as detected; empty when the video is not analysed yet."""
    import ttcut
    path = Path(video)
    try:
        done = ttcut.read_review(path)
        if done:
            return [a for a, _, let in done["rallies"] if not let]
        p = ttcut.Params()
        rows = ttcut.read_csv(path.with_suffix(".ttcut.csv"), ttcut.load_detector(detector))
        return [max(0.0, a - p.pre) for a, _ in ttcut.rally_phases(rows, p)]
    except (Exception, SystemExit):              # not analysed, damaged, numpy missing: any place will do
        return []


def grab_strip(video: str, start: float, cell: int, **run) -> bytes:
    """Frames every STRIP_STEP seconds from `start` as one PNG, `cell` pixels wide each."""
    n = STRIP_COLUMNS * STRIP_ROWS
    out = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", video, "-an",
                          "-t", f"{n * STRIP_STEP + 0.2:.2f}", "-vf",
                          f"fps={1 / STRIP_STEP:g}:round=up:start_time=0,scale={cell}:{cell * 9 // 16},tile={STRIP_COLUMNS}x{STRIP_ROWS}",
                          "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                         capture_output=True, timeout=60, **run)
    if out.returncode or not out.stdout:
        raise RuntimeError(out.stderr.decode(errors="replace").strip() or f"ffmpeg code {out.returncode}")
    return out.stdout
