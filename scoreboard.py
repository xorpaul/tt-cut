"""Table tennis score keeping and scoreboard rendering for ttcut.

The match file (JSON) says who won each rally; every detected rally is one
point. Example:

    {
      "top": "Max Mustermann",
      "bottom": "John Doe",
      "top_color": "#41ee15",
      "bottom_color": "#2e22d3",
      "first_server": "top",
      "best_of": 5,
      "title": "Bezirksoberliga: TV Neuweier - SG Sinzheim/Weitenung, D2",
      "set_scores": ["9:11", "10:12", "11:9", "11:13"],
      "sets": ["TTBTBBTTTBTTBT", "BBTB..."]
    }

`title` (optional) is shown above the scoreboard. `set_scores` (optional,
top:bottom) is the real result, e.g. from the click-tt report; ttcut checks
the detected rallies and the sequences in `sets` against it. `sets` may be
left out or empty: then the scoreboard is not available, only the check.

`sets` holds one string per set in recording order, T = top won the rally,
B = bottom won it (spaces are ignored). Rules: a set is won with 11 points
and 2 points ahead, from 10:10 on every point alternates the serve, before
that every 2 points; the player who received first in a set serves first in
the next one; the match ends when one side has won best_of // 2 + 1 sets.
"""
from __future__ import annotations

import functools
import json
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class State:
    top_points: int
    bottom_points: int
    top_games: int
    bottom_games: int
    server: str          # "top" or "bottom"
    flag: str            # "", "GAME POINT", "MATCH POINT"


@dataclass
class Match:
    top: str
    bottom: str
    top_color: str
    bottom_color: str
    first_server: str
    best_of: int
    sets: list[str]
    title: str = ""
    set_scores: list = None


def load_match(path: Path) -> Match:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    sets = ["".join(s.split()).upper() for s in cfg.get("sets", [])]
    for i, s in enumerate(sets, 1):
        bad = set(s) - {"T", "B"}
        if bad:
            sys.exit(f"{path}: set {i} contains {''.join(sorted(bad))!r}, only T and B are allowed")
    first = cfg.get("first_server", "top")
    if first not in ("top", "bottom"):
        sys.exit(f"{path}: first_server must be 'top' or 'bottom'")
    scores = []
    for x in cfg.get("set_scores", []) or []:
        a, _, b = str(x).partition(":")
        try:
            scores.append((int(a), int(b)))
        except ValueError:
            sys.exit(f"{path}: invalid set score {x!r}, expected e.g. 11:9")
    return Match(cfg.get("top", "Top"), cfg.get("bottom", "Bottom"),
                 cfg.get("top_color", "#41ee15"), cfg.get("bottom_color", "#2e22d3"),
                 first, int(cfg.get("best_of", 5)), sets, cfg.get("title", ""), scores)


def other(side: str) -> str:
    return "bottom" if side == "top" else "top"


def server_for(first: str, points: int) -> str:
    turns = points // 2 if points < 20 else 10 + (points - 20)
    return first if turns % 2 == 0 else other(first)


def set_won(a: int, b: int) -> bool:
    return max(a, b) >= 11 and abs(a - b) >= 2


def flag_for(tp: int, bp: int, tg: int, bg: int, need: int) -> str:
    lead = "top" if tp > bp else "bottom" if bp > tp else None
    if lead is None or max(tp, bp) < 10:
        return ""
    games = tg if lead == "top" else bg
    return "MATCH POINT" if games == need - 1 else "GAME POINT"


def score_sets(m: Match) -> tuple[list[list[State]], list[str]]:
    """Per set the list of states: index 0 before the first rally, index i
    after rally i. Returns the states and a list of rule problems."""
    need = m.best_of // 2 + 1
    problems = []
    tg = bg = 0
    first = m.first_server
    result = []
    for n, seq in enumerate(m.sets, 1):
        if tg >= need or bg >= need:
            problems.append(f"set {n}: the match was already over after set {n - 1}")
        tp = bp = 0
        states = [State(0, 0, tg, bg, first, "")]
        for i, c in enumerate(seq, 1):
            if set_won(tp, bp):
                problems.append(f"set {n}: set was over at {tp}:{bp} after {i - 1} rallies, "
                                f"{len(seq) - i + 1} more given")
                break
            if c == "T":
                tp += 1
            else:
                bp += 1
            done = set_won(tp, bp)
            states.append(State(tp, bp, tg + (done and tp > bp), bg + (done and bp > tp),
                                server_for(first, tp + bp),
                                "" if done else flag_for(tp, bp, tg, bg, need)))
        if m.set_scores and n <= len(m.set_scores) and (tp, bp) != tuple(m.set_scores[n - 1]):
            problems.append(f"set {n}: points give {tp}:{bp}, result says "
                            f"{m.set_scores[n - 1][0]}:{m.set_scores[n - 1][1]}")
        if set_won(tp, bp):
            tg, bg = states[-1].top_games, states[-1].bottom_games
        else:
            problems.append(f"set {n}: not finished at {tp}:{bp} (rally missing, or recording ends)")
        result.append(states)
        first = other(first)
    return result, problems


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------

FONT_CANDIDATES = {
    "regular": ["NimbusSans-Regular.otf", "Helvetica.ttf", "Arial.ttf", "arial.ttf",
                "DejaVuSans.ttf", "LiberationSans-Regular.ttf", "NotoSans-Regular.ttf"],
    "bold": ["NimbusSans-Bold.otf", "Helvetica-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf",
             "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "NotoSans-Bold.ttf", "DroidSans-Bold.ttf"],
}
FONT_DIRS = ["/usr/share/fonts", "/usr/local/share/fonts", str(Path.home() / ".fonts"),
             "/Library/Fonts", "/System/Library/Fonts", "C:/Windows/Fonts"]


@functools.lru_cache(maxsize=None)
def find_font(kind: str, override: str | None):
    if override:
        return override
    for d in FONT_DIRS:
        base = Path(d)
        if not base.is_dir():
            continue
        for name in FONT_CANDIDATES[kind]:
            hit = next(base.rglob(name), None)
            if hit:
                return str(hit)
    return None


def hex_rgb(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def jersey_tile(color: tuple[int, int, int], size: int):
    """Square in the main colour of the jersey that fades to black towards
    the bottom right corner. The thin grey edge keeps dark jerseys visible."""
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (size, size))
    px = img.load()
    for y in range(size):
        for x in range(size):
            k = min(1.0, 2 - (x + y) / max(1, size - 1))      # full colour up to the diagonal
            px[x, y] = (*(round(c * k) for c in color), 255)
    if max(color) < 90:
        ImageDraw.Draw(img).rectangle([0, 0, size - 1, size - 1], outline=(110, 110, 110, 255),
                                      width=max(1, size // 25))
    return img


def board_place(vw: int, vh: int, sw: int, sh: int, position: str) -> tuple[int, int]:
    """Top left corner of a scoreboard of sw x sh in a video of vw x vh."""
    m = round(vw * 0.02)
    x = m if position[1] == "l" else vw - sw - m
    y = m if position[0] == "t" else vh - sh - m
    return x // 2 * 2, y // 2 * 2


def load_logo(path: Path, video_height: int, ratio: float):
    """The logo without its transparent margin, `ratio` of the video height
    high, with even width and height."""
    from PIL import Image
    img = Image.open(path).convert("RGBA")
    box = img.getchannel("A").getbbox()
    if box:
        img = img.crop(box)
    h = max(2, round(video_height * ratio / 2) * 2)
    return img.resize((max(2, round(img.width * h / img.height / 2) * 2), h), Image.LANCZOS)


class Renderer:
    """Draws the scoreboard in the style of tabletennis_scoreboard_obs: dark
    panel, square in the jersey colour fading to black and name per side, serve triangle, games on an
    orange column, points in white, GAME/MATCH POINT tab above."""

    ORANGE = (252, 101, 0)

    def __init__(self, m: Match, width: int, font: str | None = None, font_bold: str | None = None):
        from PIL import ImageFont
        self.m = m
        self.w = width // 2 * 2         # even: the video has one colour value per 2 x 2 pixels
        self.s = width / 946           # design size of the original background
        reg = find_font("regular", font)
        bold = find_font("bold", font_bold)

        def f(path, size):
            return ImageFont.truetype(path, round(size * self.s)) if path else ImageFont.load_default(round(size * self.s))
        self._font = f
        self._reg, self._bold = reg, bold or reg
        self.f_num = f(bold or reg, 80)
        self.f_flag = f(bold or reg, 34)

    @staticmethod
    def _name_parts(name: str) -> list[str]:
        """[regular lead, bold rest]: 'Max Mustermann' -> ['MAX ', 'MUSTERMANN'],
        doubles ('A / B') completely bold."""
        parts = name.upper().rsplit(" ", 1)
        if len(parts) != 2 or "/" in name:
            return ["", name.upper()]
        return [parts[0] + " ", parts[1]]

    def _name_size(self, d, max_w: int) -> int:
        """One font size for both rows, the largest at which both names fit."""
        size = 52
        while size > 20:
            fr, fb = self._font(self._reg, size), self._font(self._bold, size)
            if all(d.textlength(a, font=fr) + d.textlength(b, font=fb) <= max_w
                   for a, b in (self._name_parts(self.m.top), self._name_parts(self.m.bottom))):
                break
            size -= 2
        return size

    def size(self) -> tuple[int, int]:
        return self.w, round(130 * self.s) * 2

    def render(self, st: State, path: Path) -> None:
        self.image(st).save(path)

    def image(self, st: State):
        from PIL import Image, ImageDraw
        s = self.s
        W, H = self.size()
        top_off = round(53 * s)        # room for the GAME POINT tab
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)

        # panel with a vertical gradient
        ph = H - top_off
        for y in range(ph):
            v = int(14 + 40 * y / ph)
            d.line([(0, top_off + y), (W, top_off + y)], fill=(v, v, v, 235))
        d.rectangle([0, top_off, W - 1, H - 1], outline=(0, 0, 0, 255), width=max(2, round(4 * s)))
        # orange games column
        ox0, ox1 = round(710 * s), round(822 * s)
        d.rectangle([ox0, top_off + round(4 * s), ox1, H - round(4 * s)], fill=self.ORANGE + (255,))

        rows = {"top": top_off + ph * 0.30, "bottom": top_off + ph * 0.75}
        name_size = None
        for side, cy in rows.items():
            name = self.m.top if side == "top" else self.m.bottom
            color = hex_rgb(self.m.top_color if side == "top" else self.m.bottom_color)
            q = round(50 * s)
            img.paste(jersey_tile(color, q), (round(15 * s), round(cy - q / 2)))
            # first name regular, last name bold, all upper case
            x = round(85 * s)
            if name_size is None:
                name_size = self._name_size(d, ox0 - round(60 * s) - x)
            fr, fb = self._font(self._reg, name_size), self._font(self._bold, name_size)
            lead, rest = self._name_parts(name)
            if lead:
                d.text((x, cy), lead, font=fr, fill="white", anchor="lm")
                x += d.textlength(lead, font=fr)
            d.text((x, cy), rest, font=fb, fill="white", anchor="lm")
            games = st.top_games if side == "top" else st.bottom_games
            points = st.top_points if side == "top" else st.bottom_points
            d.text(((ox0 + ox1) / 2, cy), str(games), font=self.f_num, fill="black", anchor="mm")
            d.text(((ox1 + W) / 2, cy), str(points), font=self.f_num, fill="white", anchor="mm")
            if st.server == side:
                t = round(25 * s)
                tx = ox0 - round(16 * s)
                d.polygon([(tx - t, cy), (tx, cy - t), (tx, cy + t)], fill=self.ORANGE + (255,))

        if self.m.title:
            tf = self._font(self._bold, 30)
            pad = round(13 * s)
            # leave room for a GAME POINT tab on the right
            max_w = round(560 * s) - 2 * pad
            text = self.m.title
            while d.textlength(text, font=tf) > max_w and len(text) > 4:
                text = text[:-2].rstrip() + "…" if not text.endswith("…") else text[:-2] + "…"
            tw = d.textlength(text, font=tf)
            d.rectangle([0, 0, tw + 2 * pad, top_off], fill=self.ORANGE + (255,))
            d.text((pad, top_off / 2), text, font=tf, fill="black", anchor="lm")

        if st.flag:
            tw = d.textlength(st.flag, font=self.f_flag)
            pad = round(13 * s)
            x1 = ox1
            x0 = x1 - tw - 2 * pad
            d.rectangle([x0, 0, x1, top_off], fill=(24, 24, 24, 235))
            d.text(((x0 + x1) / 2, top_off / 2), st.flag, font=self.f_flag, fill=self.ORANGE, anchor="mm")
        return img
