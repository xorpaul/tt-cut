#!/usr/bin/env python3
"""Small tkinter front end for ttcut.py.

Start on Windows with start_gui.bat (or: .venv\\Scripts\\pythonw gui.py).
The window collects videos, match type (league match from a click-tt report,
Firmenrunde Karlsruhe, tournament / club championship / free game), names,
results, scoreboard and hardware settings, then runs ttcut.py and shows its
output. Settings are remembered in ~/.ttcut_gui.json.
"""
from __future__ import annotations

import base64
import html as html_mod
import importlib.util
import io
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
SETTINGS = Path.home() / ".ttcut_gui.json"
LEAGUE_CACHE = Path.home() / ".ttcut_league_cache.json"
DEFAULT_LEAGUE_URL = ("https://www.mytischtennis.de/click-tt/TTBW/26--27/ligen/Erwachsene_Bezirksoberliga_/"
                      "gruppe/531217/tabelle/gesamt")
NO_WINDOW = {"creationflags": 0x08000000} if os.name == "nt" else {}   # CREATE_NO_WINDOW

# Emoji only on Windows: Tk on Linux can crash on colour emoji fonts.
_ICONS = os.name == "nt"
DEVICE_LABELS = {
    "auto": "🔄 auto" if _ICONS else "auto",
    "cpu": "🖥️ cpu" if _ICONS else "cpu",
    "cuda:0": ("🎮 " if _ICONS else "") + "cuda:0 (GPU)",
    "cuda:1": ("🎮 " if _ICONS else "") + "cuda:1 (GPU)",
}
# Python module -> pip package, for the check at start
REQUIRED = {"ultralytics": "ultralytics", "torch": "torch", "cv2": "opencv-python-headless",
            "numpy": "numpy", "PIL": "pillow"}

MATCH_TYPES = {
    "league": "Rundenspiel (click-tt Spielbericht)",
    "stc": "Sommer Team Cup (Spielbericht)",
    "firmenrunde": "Firmenrunde Karlsruhe",
    "free": "Turnier / Vereinsmeisterschaft / freies Spiel",
}

WITH_REPORT = ("league", "stc")           # match types with a report on mytischtennis.de

DEFAULTS = {
    "videos": [],
    "output": "",
    "match_type": "league",
    "report_url": "",
    "player_filter": "",
    "report_match": "",
    "event": "",
    "game": "",
    "played": "",                        # date of a match without a report
    "top": "",
    "bottom": "",
    "top_color": "#41ee15",
    "bottom_color": "#2e22d3",
    "auto_colors": True,
    "set_scores": "",
    "scoreboard": False,
    "first_server": "",
    "best_of": "5",
    "points": "",
    "find_board": True,
    "guess_points": False,
    "follow_ball": True,
    "scoreboard_pos": "tl",
    "top_qttr": "",                      # doubles: "1646 / 1216"
    "bottom_qttr": "",
    "qttr_known": "{}",                  # typed before, see known_qttr
    "youtube_client": "",
    "youtube_limit": "",                 # MB/s, empty: no limit
    "logo": False,
    "logo_file": str(APP_DIR / "stehtischtennis.png"),
    "logo_height": "0.15",
    "logo_pos": "br",
    "scoreboard_width": "0.35",
    "saturation": "0",
    "contrast": "0",
    "warmth": "0",
    "tint": "0",
    "device": "auto",
    "hwaccel": "none",
    "encoder": "libx264",
    "max_gap": "2.5",
    "min_len": "1.5",
    "pre": "0.5",
    "post": "2.0",
    "set_gap": "40",
    "reanalyze": False,
    "zones": str(APP_DIR / "zones.json"),
    "detector": "",
    "keep_clips": False,
    "audio": "keep",
    "dehum": False,
    "denoise": "keep",
    "volume": "keep",
    "detector_padding": False,
    "keep_end": True,
    "use_review": True,
    "dark_mode": False,
    "ffmpeg_dir": "",
    "league_url": DEFAULT_LEAGUE_URL,
    "stc_association": "TTBW",
}


# --------------------------------------------------------------------------
# pure logic (testable without a display)
# --------------------------------------------------------------------------

AUDIO = {"keep": "unverändert", "mono": "Mono: beide Kanäle mischen", "left": "Mono: nur linker Kanal",
         "right": "Mono: nur rechter Kanal"}
VOLUME = {"keep": "unverändert", "low": "leise", "medium": "mittel", "high": "laut"}
DENOISE = {"keep": "aus", "light": "leicht", "strong": "stark (dumpfer)"}
QTTR_KINDS = {"am Spieltag": "gültig am Spieltag", "Mannschaftsmeldung": "aus der Mannschaftsmeldung der Halbserie, etwas älter",
              "heute": "heutiger Wert, bitte prüfen"}           # of report.qttr_at_match
CORNERS = {"tl": "oben links", "tr": "oben rechts", "bl": "unten links", "br": "unten rechts"}


def title_for(cfg: dict) -> str:
    parts = [cfg.get("event", "").strip(), cfg.get("game", "").strip()]
    return ": ".join(p for p in parts if p)


def free_sides(cfg: dict) -> list[list[str]]:
    """The players of both sides; the player from the filter comes last, as for league matches."""
    sides = [[n.strip() for n in cfg.get(k, "").split("/") if n.strip()] for k in ("top", "bottom")]
    if any(plays_in(n, cfg.get("player_filter", "")) for n in sides[0]):
        sides.reverse()
    return sides


def name_key(name: str) -> str:
    """The same for "Andreas Paul" and "Paul, Andreas"."""
    return " ".join(sorted(name.casefold().replace(",", " ").split()))


def split_names(text: str) -> list[str]:
    return [n.strip() for n in text.split("/") if n.strip()]


def side_qttr(names: str, values: str) -> dict[str, int]:
    """name_key -> QTTR for "A / B" and "1646 / 1216"; "/ 1216" is only the second one."""
    return {name_key(n): int(q) for n, q in zip(split_names(names), (x.strip() for x in values.split("/")))
            if re.fullmatch(r"[0-9]{3,4}", q)}


def free_qttr(cfg: dict) -> dict[str, int]:
    return {**side_qttr(cfg.get("top", ""), cfg.get("top_qttr", "")),
            **side_qttr(cfg.get("bottom", ""), cfg.get("bottom_qttr", ""))}


def qttr_text(names: str, values: dict) -> str:
    """The text for the field of these players, values by name_key."""
    found = [str(values.get(name_key(n)) or "") for n in split_names(names)]
    return " / ".join(found) if any(found) else ""


def known_qttr(names: str, store: str, today: date | None = None) -> str:
    """What was typed for these players before, as text for the field. Only
    until the next day with new QTTR values."""
    import report
    since = report.qttr_since(today or date.today()).isoformat()
    try:
        d = json.loads(store)
        found = [str(d[k][0]) if k in d and d[k][1] == since else "" for k in map(name_key, split_names(names))]
    except (ValueError, TypeError, LookupError):
        return ""
    return " / ".join(found) if any(found) else ""


def remember_qttr(names: str, values: str, store: str, today: date | None = None) -> str:
    """The store with the values of these players, without outdated ones."""
    import report
    since = report.qttr_since(today or date.today()).isoformat()
    try:
        d = {k: x for k, x in json.loads(store).items() if x[1] == since}
    except (ValueError, TypeError, LookupError, AttributeError):
        d = {}
    for n in split_names(names):
        d.pop(name_key(n), None)
    d.update({k: [q, since] for k, q in side_qttr(names, values).items()})
    return json.dumps(d, ensure_ascii=False)


def recorded_on(video: str) -> str:
    """"10.05.2026" from the video file, empty when it does not say: the date of
    the file itself may be the one of a copy. Cameras often write their local
    time as if it was UTC, so it is not converted."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=creation_time", "-of", "csv=p=0", video],
                             capture_output=True, text=True, timeout=20, **NO_WINDOW).stdout
    except (OSError, ValueError, subprocess.SubprocessError):
        return ""
    m = re.match(r"(\d{4})-(\d\d)-(\d\d)T", out.strip())
    return f"{m[3]}.{m[2]}.{m[1]}" if m and int(m[1]) >= 2000 else ""       # 1904, 1970: clock not set


def last_name(name: str) -> str:
    return name.split(",")[0].strip() if "," in name else name.split()[-1]


def pair_text(cfg: dict) -> str:
    """"Imran (1710) - Schmidt (1609)"; doubles without QTTR, "Schneider/Horner - Paul/Meder", as on the channel."""
    sides, qttr = free_sides(cfg), free_qttr(cfg)

    def one(n: str) -> str:
        q = qttr.get(name_key(n))
        return last_name(n) + (f" ({q})" if q and max(map(len, sides)) == 1 else "")
    return " - ".join("/".join(map(one, side)) for side in sides if side)


def free_thumbnail_lines(cfg: dict) -> tuple[str, str, str]:
    """Top, middle and bottom line of the thumbnail of a match without a click-tt report."""
    event, game = cfg.get("event", "").strip(), cfg.get("game", "").strip()
    return event or game, game if event else "", pair_text(cfg)


def free_youtube_text(cfg: dict) -> tuple[str, str]:
    """Title and description of the video of a match without a click-tt report, like
    "Vereinsmeisterschaft Neureut: Finale Imran (1710) - Schmidt (1609)"; full names in the description."""
    qttr = free_qttr(cfg)
    sides = [" / ".join(n + (f" (QTTR {qttr[name_key(n)]})" if name_key(n) in qttr else "") for n in side)
             for side in free_sides(cfg)]
    lines = [*sides, cfg.get("event", "").strip(), cfg.get("game", "").strip(), cfg.get("played", "").strip()]
    return " ".join(x for x in (title_for(cfg), pair_text(cfg)) if x), "\n".join(x for x in lines if x)


def plays_in(pair: str, name: str) -> bool:
    """Is this player in "A / B – C / D"? All words of the name must belong
    to the same person, in any order ("Paul Andreas", "Paul, Andreas")."""
    words = name.casefold().replace(",", " ").split()
    return bool(words) and any(all(w in person.casefold() for w in words)
                               for person in re.split(r"\s+[/–]\s+", pair))


def device_label(raw: str) -> str:
    return DEVICE_LABELS.get(raw, raw)


def device_raw(label: str) -> str:
    """The value for --device from what the combobox shows."""
    raw = next((raw for raw, lab in DEVICE_LABELS.items() if lab == label), None)
    if raw:
        return raw
    m = re.search(r"\b(auto|cpu|mps|cuda(?::\d+)?)\b", label)   # label from another platform
    return m.group(1) if m else label.strip()


def find_ffmpeg_dir(custom: str = "") -> str:
    """Folder with ffmpeg to put in front of PATH: the chosen one; else, if
    ffmpeg is not on PATH, a winget installation (Windows). '' = nothing to add."""
    if custom.strip():
        return custom.strip()
    if shutil.which("ffmpeg"):
        return ""
    if os.name == "nt":
        links = Path.home() / "AppData/Local/Microsoft/WinGet/Links"
        if (links / "ffmpeg.exe").is_file():
            return str(links)
        pkgs = Path.home() / "AppData/Local/Microsoft/WinGet/Packages"
        if pkgs.is_dir():
            for exe in pkgs.glob("Gyan.FFmpeg*/**/bin/ffmpeg.exe"):
                return str(exe.parent)
    return ""


def use_ffmpeg_dir(custom: str = "") -> str:
    """Put the ffmpeg folder in front of PATH of this process; ttcut.py and
    ffmpeg started from here inherit it."""
    d = find_ffmpeg_dir(custom)
    if d and d not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    return d


def missing_packages() -> list[str]:
    return [pkg for mod, pkg in REQUIRED.items() if importlib.util.find_spec(mod) is None]


def app_version() -> str:
    try:
        out = subprocess.run(["git", "describe", "--always", "--dirty", "--tags"], cwd=APP_DIR,
                             capture_output=True, text=True, timeout=5, **NO_WINDOW)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def video_duration(path: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=noprint_wrappers=1:nokey=1", path],
                         capture_output=True, text=True, timeout=20, **NO_WINDOW)
    return float(out.stdout.strip())


def grab_png(path: str, sec: float, width: int) -> bytes:
    """One frame as PNG, `width` pixels wide (fast seek to the keyframe before)."""
    out = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{sec:.2f}", "-i", path,
                          "-frames:v", "1", "-vf", f"scale={width}:-2", "-f", "image2pipe", "-vcodec", "png", "-"],
                         capture_output=True, timeout=30, **NO_WINDOW)
    if out.returncode or not out.stdout:
        raise RuntimeError(out.stderr.decode(errors="replace").strip() or f"ffmpeg code {out.returncode}")
    return out.stdout


# ---- click-tt league schedule (Spielplan) ----

def schedule_url(url: str) -> str:
    """Spielplan of a click-tt group from any page of it (Tabelle, Spielplan, ...)."""
    url = url.strip().split("#")[0].split("?")[0]
    m = re.match(r"(.*?/gruppe/\d+)", url)
    return m.group(1) + "/spielplan/gesamt" if m else url


def _cell_text(fragment: str) -> str:
    return re.sub(r"\s+", " ", html_mod.unescape(re.sub(r"<[^>]+>", " ", fragment))).strip()


def parse_schedule(page: str, base: str = "https://www.mytischtennis.de") -> list[dict]:
    """Played matches of a Spielplan page: date, home, away, score, report URL."""
    out, seen, date = [], set(), ""
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", page, flags=re.S | re.I):
        cells = re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S | re.I)
        if not cells:
            continue
        first = _cell_text(cells[0])
        if re.search(r"\d{1,2}\.\d{1,2}\.\d{2,4}", first):
            date = first                       # empty date cell: same day as the row before
        rep = re.search(r'href="([^"]*/spielbericht/[^"]*)"[^>]*>(.*?)</a>', row, flags=re.S | re.I)
        if not rep:
            continue                           # not played yet
        url = html_mod.unescape(rep.group(1))
        if url.startswith("/"):
            url = base + url
        if url in seen:
            continue
        seen.add(url)
        teams = [_cell_text(t) for t in re.findall(r'href="[^"]*/mannschaft/[^"]*"[^>]*>(.*?)</a>', row,
                                                    flags=re.S | re.I)]
        teams = [t for t in teams if t and not t.isdigit()]   # the first link is the table rank
        out.append({"date": date, "home": teams[0] if teams else "", "away": teams[1] if len(teams) > 1 else "",
                    "score": _cell_text(rep.group(2)), "url": url})
    return out


def _league_cache() -> dict:
    try:
        cache = json.loads(LEAGUE_CACHE.read_text(encoding="utf-8"))
        return cache if "leagues" in cache else {"leagues": {}}
    except (OSError, ValueError):
        return {"leagues": {}}


def _save_league_cache(cache: dict) -> None:
    try:
        LEAGUE_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass


def games_of_report(rep) -> list[dict]:
    """The single games of a report as they are shown in the list."""
    return [{"label": g.label, "pair": f"{' / '.join(g.home)} – {' / '.join(g.away)}", "result": "{}:{}".format(*g.sets_won()),
             "sets": ", ".join(f"{a}:{b}" for a, b in g.sets)} for g in rep.matches]


def league_matches(url: str, force: bool = False, fetch_report=None, workers: int = 6) -> tuple[list[dict], float, str]:
    """Played matches of the league with the single games of each report, when
    they were loaded and what went wrong. Cached a day in
    ~/.ttcut_league_cache.json; reports already in the cache are not fetched
    again (they do not change), so a refresh only loads new ones."""
    import report
    fetch_report = fetch_report or report.fetch
    plan = schedule_url(url)
    cache = _league_cache()
    entry = cache["leagues"].get(plan)
    now = time.time()
    if entry and not force and now - entry["timestamp"] < 86400:
        return entry["matches"], entry["timestamp"], ""

    matches = parse_schedule(report._get(plan))
    known = {m["url"]: m["games"] for m in (entry or {}).get("matches", []) if m.get("games")}
    stopped: list[str] = []

    def games_of(m: dict) -> None:
        m["games"] = known.get(m["url"], [])
        if m["games"] or stopped:
            return
        try:
            m["games"] = games_of_report(fetch_report(m["url"]))
        except report.TooManyRequests as e:
            stopped.append(str(e))
        except Exception:  # noqa: BLE001 - one broken report must not stop the list
            pass

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(games_of, matches))
    # stopped: keep what is there, but ask for the rest the next time
    cache["leagues"][plan] = {"timestamp": 0 if stopped else now, "matches": matches}
    _save_league_cache(cache)
    return matches, now, stopped[0] if stopped else ""


def stc_season(year: int, month: int) -> int:
    """Year of the last Sommer Team Cup in that month; it starts in May."""
    return year if month >= 5 else year - 1


MAX_GROUPS = 8                            # of the Sommer Team Cup for one name; more means the name is too short


def stc_matches(association: str, year: int, player: str, force: bool = False) -> tuple[list[dict], float, str]:
    """Played matches of the groups of the Sommer Team Cup where that player is
    in a team, oldest first, as league_matches() returns them.

    The site has no search for players and allows 360 requests in 30 minutes.
    So the names of all groups of the association are loaded once and kept,
    then only the schedules of the right groups; finished groups never again."""
    from urllib.error import HTTPError

    import report
    cache = _league_cache()
    lists, groups = cache.setdefault("stc", {}), cache.setdefault("stc_groups", {})
    key, now = f"{association} {year}", time.time()

    def fresh(entry: dict | None, what: str, days: int) -> bool:
        return bool(entry) and (entry.get("final") is True or now - entry.get(what, 0) < 86400 * days)
    problems: list[Exception] = []

    def blocked(e: Exception) -> bool:           # offline or too many requests; an error of one page is neither
        return isinstance(e, OSError) and not isinstance(e, HTTPError)
    if not fresh(lists.get(key), "timestamp", 0 if force else 1):
        try:
            lists[key] = {"timestamp": now, "groups": report.stc_groups(association, year)}
        except Exception as e:  # noqa: BLE001 - an old list is better than none
            if key not in lists:
                raise
            problems.append(e)
    wanted = [(g, r) for g, r in lists[key]["groups"]]
    overviews: dict[str, dict] = {}              # only for this call, they have contact data

    def load(what, group: tuple[str, str]) -> None:
        if any(blocked(e) for e in problems):    # no more of them
            return
        try:
            what(*group)
        except Exception as e:  # noqa: BLE001 - one broken group must not stop the others
            problems.append(e)

    def names(group: str, round_: str) -> None:
        overviews[group] = over = report.stc_overview(group, year, round_)
        groups.setdefault(group, {}).update(names_at=now, players=report.stc_players(over))

    def schedule(group: str, round_: str) -> None:
        reps, final = report.stc_group(group, year, round_, overviews.get(group))
        groups[group].update(timestamp=now, final=final, matches=[
            {"date": rep.date, "home": rep.home_team, "away": rep.away_team, "score": rep.score, "url": rep.url,
             "games": games_of_report(rep)} for rep in reps])

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda g: load(names, g), [g for g in wanted if not fresh(groups.get(g[0]), "names_at", 1 if force else 7)]))
        mine = [g for g in wanted if any(plays_in(n, player) for n in groups.get(g[0], {}).get("players", []))]
        note = f"{len(mine)} Gruppen passen zu „{player}“, bitte den Namen genauer angeben" if len(mine) > MAX_GROUPS else ""
        mine = mine[:MAX_GROUPS]
        list(pool.map(lambda g: load(schedule, g), [g for g in mine if not fresh(groups[g[0]], "timestamp", 0 if force else 1)]))
    _save_league_cache(cache)
    loaded = [groups[g] for g, _ in mine if "matches" in groups[g]]
    matches = sorted((m for g in loaded for m in g["matches"]), key=lambda m: m["date"].split(".")[::-1])
    problems.sort(key=lambda e: not blocked(e))
    return matches, min((g["timestamp"] for g in loaded if not g["final"]), default=now), str(problems[0]) if problems else note


def points_lines(text: str) -> list[str]:
    """One set per line, only T/B and spaces kept; empty lines dropped."""
    out = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip().upper()
        if line:
            out.append(line)
    return out


def carry_colors(old: dict, new_names: tuple[str, str]) -> tuple[str, str]:
    """Jersey colours (top, bottom) after the names changed: a player who is
    still there keeps the colour, also on the other side; others get the default."""
    known = {old["bottom"]: old["bottom_color"], old["top"]: old["top_color"]}
    return tuple(known.get(name) or DEFAULTS[key]
                 for name, key in zip(new_names, ("top_color", "bottom_color")))


def main_color(pixels: list[tuple[int, int, int]]) -> str:
    """Median per channel as #rrggbb: single pixels of print or noise do not count."""
    return "#" + "".join(f"{sorted(ch)[len(pixels) // 2]:02x}" for ch in zip(*pixels))


def boost_percent(cfg: dict, key: str) -> int:
    """saturation or contrast from the settings, 0 to 60."""
    try:
        return min(60, max(0, round(float(cfg[key]))))
    except (ValueError, OverflowError):
        return 0


MAX_BALANCE = 30


def balance_percent(cfg: dict, key: str) -> int:
    """warmth or tint from the settings, -30 to 30."""
    try:
        return min(MAX_BALANCE, max(-MAX_BALANCE, round(float(cfg[key]))))
    except (ValueError, OverflowError):
        return 0


def balance_from(pixels: list[tuple[int, int, int]]) -> tuple[int, int] | None:
    """Warmth and tint that make these pixels grey; None when they are too
    dark, overexposed or too colourful to be something white."""
    r, g, b = (sum(p[i] for p in pixels) / len(pixels) for i in range(3))
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    if y < 50 or max(r, g, b) > 252:
        return None
    red, blue = 100 * (y - r) / y, 100 * (y - b) / y
    warmth, tint = round((red - blue) / 2), round((red + blue) / 2)
    return (warmth, tint) if max(abs(warmth), abs(tint)) <= MAX_BALANCE else None


def graded(img, saturation: int, contrast: int, warmth: int = 0, tint: int = 0):
    """The RGB picture as grade_filter() in ttcut.py changes the video."""
    if warmth or tint:
        red, blue = (tint + warmth) / 100, (tint - warmth) / 100
        luma = (0.2126, 0.7152, 0.0722)
        green = -(luma[0] * red + luma[2] * blue) / luma[1]      # the brightness stays
        img = img.convert("RGB", [x for i, add in enumerate((red, green, blue)) for x in
                                  (*(add * w + (i == j) for j, w in enumerate(luma)), 0)])
    if not saturation and not contrast:
        return img
    k, s = 1 + contrast / 100, 1 + saturation / 100
    grey = [k * (1 - s) * w for w in (0.2126, 0.7152, 0.0722)]      # BT.709, like the video
    return img.convert("RGB", [x for i in range(3) for x in
                               (*(g + (k * s if i == j else 0) for j, g in enumerate(grey)), 127.5 * (1 - k))])


def board_preview(frame, cfg: dict, percent: int):
    """The frame (PIL image) with scoreboard and logo as they are burnt in, at
    a score that shows everything: title, GAME POINT tab, serve triangle."""
    from scoreboard import Match, Renderer, State, board_place, load_logo
    out = frame.convert("RGB")
    if cfg["scoreboard"]:
        out = graded(out, boost_percent(cfg, "saturation"), boost_percent(cfg, "contrast"),
                     balance_percent(cfg, "warmth"), balance_percent(cfg, "tint"))
    if cfg["logo"] and Path(cfg["logo_file"]).is_file():
        logo = load_logo(Path(cfg["logo_file"]), out.height, float(cfg["logo_height"]))
        out.paste(logo, board_place(*out.size, *logo.size, cfg["logo_pos"]), logo)
        if not cfg["scoreboard"]:
            return out
    d = match_dict(cfg)
    r = Renderer(Match(d["top"], d["bottom"], d["top_color"], d["bottom_color"], "top", d["best_of"], [], d["title"]),
                 round(frame.width * percent / 100))
    board = r.image(State(10, 8, 1, 0, d["first_server"] or "top", "GAME POINT"))
    out.paste(board, board_place(*out.size, *board.size, cfg["scoreboard_pos"]), board)
    return out


def match_dict(cfg: dict) -> dict:
    """The match file for ttcut.py --scoreboard."""
    return {
        "top": cfg["top"].strip() or "Oben",
        "bottom": cfg["bottom"].strip() or "Unten",
        "top_color": cfg["top_color"],
        "bottom_color": cfg["bottom_color"],
        "first_server": cfg["first_server"],
        "best_of": int(cfg["best_of"]),
        "title": title_for(cfg),
        "set_scores": [s.strip() for s in re.split(r"[,;\s]+", cfg["set_scores"]) if s.strip()],
        "sets": points_lines(cfg["points"]),
    }


def board_missing(videos: list[str]) -> list[str]:
    """Videos whose scoreboard in the hall has not been read yet."""
    def read(v: str) -> bool:
        try:
            return "points" in json.loads(Path(v).with_suffix(".ttcut.board.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
    return [v for v in videos if not read(v)]


def same_file(a: str, b: str) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:                                      # one of them does not exist
        return False


def overwrite_text(output: str) -> str | None:
    """The question to ask before a cut if the output file is there already."""
    path = Path(output)
    if not path.exists():
        return None
    st = path.stat()
    size = f"{st.st_size / 1e9:.1f} GB" if st.st_size >= 1e9 else f"{st.st_size / 1e6:.0f} MB"
    return (f"{path.name} gibt es schon ({size}, vom {time.strftime('%d.%m.%Y %H:%M', time.localtime(st.st_mtime))}):\n{path.resolve().parent}\n\n"
            "Soll die Datei überschrieben werden? Das bisherige Video ist danach weg.")


def validate(cfg: dict, before_review: bool = False) -> list[str]:
    errs = []
    if not cfg["videos"]:
        errs.append("Keine Videos ausgewählt.")
    for v in cfg["videos"]:
        if not Path(v).is_file():
            errs.append(f"Video nicht gefunden: {v}")
    if not cfg["output"]:
        errs.append("Keine Ausgabedatei angegeben.")
    elif any(same_file(cfg["output"], v) for v in cfg["videos"]):
        errs.append("Die Ausgabedatei ist eines der Originalvideos. Bitte einen anderen Namen wählen.")
    if cfg.get("detector") and not Path(cfg["detector"]).is_file():
        errs.append(f"Erkennungsmodell nicht gefunden: {cfg['detector']}")
    for key in ("max_gap", "min_len", "pre", "post", "set_gap", "scoreboard_width"):
        try:
            float(cfg[key])
        except ValueError:
            errs.append(f"Kein gültiger Zahlenwert: {key} = {cfg[key]!r}")
    for s in match_dict(cfg)["set_scores"]:
        if not re.fullmatch(r"\d+:\d+", s):
            errs.append(f"Satzergebnis {s!r} ungültig, erwartet z. B. 11:9")
    if cfg["logo"]:
        if not Path(cfg["logo_file"]).is_file():
            errs.append(f"Logo nicht gefunden: {cfg['logo_file']}")
        if cfg["scoreboard"] and cfg["logo_pos"] == cfg["scoreboard_pos"]:
            errs.append("Logo und Scoreboard liegen in derselben Ecke, bitte eine andere wählen.")
    if cfg["scoreboard"]:
        lines = points_lines(cfg["points"])
        if cfg["first_server"] not in ("top", "bottom"):
            errs.append("Scoreboard: Bitte auswählen, wer im ersten Satz den ersten Aufschlag hat.")
        missing = board_missing(cfg["videos"])
        if not lines and missing and not before_review and not cfg.get("guess_points"):   # the board can be marked during the review
            errs.append("Scoreboard: Spielstand fehlt für " + ", ".join(Path(m).name for m in missing)
                        + ". In „Schnitt prüfen…“ die Tafel markieren, die Punktfolge eintragen oder „Punkte schätzen“ ankreuzen.")
        for i, line in enumerate(lines, 1):
            if set(line.replace(" ", "")) - {"T", "B"}:
                errs.append(f"Scoreboard: Satz {i} enthält andere Zeichen als T und B.")
    return errs


def build_command(cfg: dict, match_file: Path | None, dry_run: bool = False, overwrite: bool = False) -> list[str]:
    """Arguments for ttcut.py run. overwrite: the user agreed to replace the output file."""
    args = [sys.executable, "-u", str(APP_DIR / "ttcut.py"), "run", *cfg["videos"],
            "-o", cfg["output"], "--zones", cfg["zones"],
            "--device", cfg["device"], "--hwaccel", cfg["hwaccel"], "--set-gap", cfg["set_gap"]]
    if cfg.get("detector"):
        args += ["--detector", cfg["detector"]]       # smoothing comes from the detector
        if cfg.get("detector_padding"):
            args += ["--pre", cfg["pre"], "--post", cfg["post"]]
    else:
        args += ["--max-gap", cfg["max_gap"], "--min-len", cfg["min_len"], "--pre", cfg["pre"], "--post", cfg["post"]]
    title = title_for(cfg)
    if title:
        args += ["--title", title]
    scores = match_dict(cfg)["set_scores"]
    if scores:
        args += ["--expect", ",".join(scores)]
    if cfg["scoreboard"] and match_file:
        args += ["--scoreboard", str(match_file),
                 "--scoreboard-pos", cfg["scoreboard_pos"], "--scoreboard-width", cfg["scoreboard_width"]]
        if cfg.get("auto_colors"):
            args.append("--auto-colors")
        for key in ("saturation", "contrast"):
            if boost_percent(cfg, key):
                args += [f"--{key}", str(boost_percent(cfg, key))]
        for key in ("warmth", "tint"):
            if balance_percent(cfg, key):
                args.append(f"--{key}={balance_percent(cfg, key)}")
        if cfg.get("guess_points"):
            args += ["--guess-points", *([] if cfg.get("follow_ball") else ["--no-ball"])]
    if cfg["logo"] and not dry_run:
        args += ["--logo", cfg["logo_file"], "--logo-height", cfg["logo_height"], "--logo-pos", cfg["logo_pos"]]
    if (cfg["scoreboard"] and match_file) or (cfg["logo"] and not dry_run):
        args += ["--encoder", cfg["encoder"]]
    if cfg.get("audio", "keep") != "keep":
        args += ["--audio", cfg["audio"]]
    if cfg.get("dehum"):
        args.append("--dehum")
    if cfg.get("denoise", "keep") != "keep":
        args += ["--denoise", cfg["denoise"]]
    if cfg.get("volume", "keep") != "keep":
        args += ["--volume", cfg["volume"]]
    if not cfg.get("keep_end", True):
        args.append("--trim-end")
    if cfg.get("use_review", True):
        args.append("--reviewed")
    if cfg["reanalyze"]:
        args.append("--reanalyze")
    if cfg["keep_clips"]:
        args.append("--keep-clips")
    if dry_run:
        args.append("--dry-run")
    elif overwrite:
        args.append("--force")
    args.append("--events")
    return args


def learn_commands(cfg: dict, edit: str, out: Path) -> list[list[str]]:
    """Hand-cut video of the first set(s) -> labels -> analysis -> detector.
    The set scores (if given) also tune the smoothing on the other videos."""
    tt = [sys.executable, "-u", str(APP_DIR / "ttcut.py")]
    hw = ["--device", cfg["device"], "--hwaccel", cfg["hwaccel"]]
    scores = match_dict(cfg)["set_scores"]
    learn = [*tt, "learn", *cfg["videos"], "--zones", cfg["zones"], "-o", str(out), "--set-gap", cfg["set_gap"]]
    if scores:
        learn += ["--expect", ",".join(scores)]
    return [[*tt, "from-edit", edit, *cfg["videos"], "--no-score", "--force"],
            [*tt, "run", *cfg["videos"], "-o", cfg["output"], "--zones", cfg["zones"], *hw, "--dry-run",
             "--no-debug-log", "--events"],
            learn]


def review_commands(cfg: dict) -> list[list[str]]:
    """Analyse what is not analysed yet, then correct the rallies in the browser."""
    first = build_command({**cfg, "scoreboard": False, "reanalyze": False, "use_review": False}, None, True)
    cmd = [sys.executable, "-u", str(APP_DIR / "ttcut.py"), "review", *cfg["videos"], "--zones", cfg["zones"],
           "--hwaccel", cfg["hwaccel"], "--encoder", cfg["encoder"], "--set-gap", cfg["set_gap"], "--events"]
    if cfg.get("detector"):
        cmd += ["--detector", cfg["detector"]]
    if not cfg.get("detector") or cfg.get("detector_padding"):
        cmd += ["--pre", cfg["pre"], "--post", cfg["post"]]
    if not cfg.get("detector"):
        cmd += ["--max-gap", cfg["max_gap"], "--min-len", cfg["min_len"]]
    scores = match_dict(cfg)["set_scores"]
    if scores:
        cmd += ["--expect", ",".join(scores)]
    if cfg.get("find_board"):
        cmd.append("--find-board")
    if cfg.get("guess_points") and not points_lines(cfg["points"]):
        cmd += ["--guess-points", "--best-of", str(cfg["best_of"]), *([] if cfg.get("follow_ball") else ["--no-ball"])]
        if cfg.get("first_server") in ("top", "bottom"):
            cmd += ["--first-server", cfg["first_server"]]
        if cfg.get("auto_colors"):
            cmd.append("--auto-colors")
    if cfg.get("scoreboard") and not points_lines(cfg["points"]):
        cmd.append("--need-board")                    # the burnt-in score comes from it
    for side in ("top", "bottom"):
        if cfg.get(side, "").strip():
            cmd += [f"--{side}={cfg[side].strip()}"]
        if re.fullmatch(r"#[0-9a-fA-F]{6}", cfg.get(f"{side}_color", "")):
            cmd += [f"--{side}-color", cfg[f"{side}_color"]]
    return [[*first, "--no-debug-log"], cmd]


def improve_command(cfg: dict, now: str | None = None) -> tuple[list[str], Path]:
    """Train on all checked videos; the new detector gets a dated name next to ttcut."""
    base = cfg.get("detector") or cfg["zones"]
    stem = re.sub(r"-\d{8}-\d{4}$", "", Path(base).stem)
    if not cfg.get("detector"):
        stem = re.sub(r"^zones", "detector", stem)
    out = APP_DIR / f"{stem}-{now or time.strftime('%Y%m%d-%H%M')}.json"
    cmd = [sys.executable, "-u", str(APP_DIR / "ttcut.py"), "improve", "-o", str(out), "--events"]
    cmd += ["--detector", cfg["detector"]] if cfg.get("detector") else ["--zones", cfg["zones"]]
    return cmd, out


EVENT_PREFIX = "@TTCUT "


def debug_logs(output: str) -> tuple[Path, Path]:
    """The debug logs ttcut writes next to the output file."""
    base = Path(output).with_suffix("")
    return Path(f"{base}.debug.log"), Path(f"{base}.debug.jsonl")


def ai_summary(jsonl: Path) -> str:
    """The JSON log without the per-keyframe events: small enough to paste
    into a chat with an AI. The full file (with frames) can be attached."""
    keep = []
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("event") in ("frame", "progress"):
            continue
        keep.append(line)
    head = ("ttcut debug log (JSON lines, per-keyframe 'frame' and 'progress' events left out; "
            f"full file: {jsonl.name}). Events: start (args, environment), plan, analyze_start/end, "
            "set (detected rallies per set, times in seconds of the source video), check (detected rallies "
            "vs. real set scores), chapters, scoreboard, step (duration, speed and load of one step), written, error, "
            "summary (files, all steps, whole duration), end.")
    return head + "\n" + "\n".join(keep) + "\n"


def fmt_eta(sec) -> str:
    if sec is None:
        return "?"
    sec = int(sec)
    return f"{sec // 3600}:{sec // 60 % 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"


def title_text(part: float, eta, what: str) -> str:
    return f"{int(100 * min(1.0, part))} %, noch {fmt_eta(eta)} – {what}"


class ProgressModel:
    """Turns ttcut events into what the window shows (testable without tk)."""

    def __init__(self, scoreboard: bool, dry_run: bool):
        self.scoreboard = scoreboard and not dry_run
        self.dry_run = dry_run
        self.analysis = True
        self.overall = 0.0
        self.step = 0.0
        self.step_text = ""
        self.metrics = ""
        self.live = ""
        self.ball = False            # is it followed in this run?
        self.title = ""              # percent, remaining time and step for the window title
        self.sets: dict[int, dict] = {}

    def bounds(self, phase: str) -> tuple[float, float]:
        a = 0.0 if not self.analysis else (1.0 if self.dry_run else 0.6 if self.scoreboard else 0.9)
        rest = 1.0 - a
        b = a + 0.25 * rest if self.ball else a
        rest = 1.0 - b
        c, j = (b + 0.2 * rest, b + 0.35 * rest) if self.scoreboard else (b + 0.5 * rest, 1.0)
        return {"analyze": (0.0, a), "ball": (a, b), "cut": (b, c), "join": (c, j), "encode": (j, 1.0)}[phase]

    def handle(self, ev: dict) -> None:
        kind = ev.get("event")
        if kind == "plan":
            self.analysis = bool(ev.get("to_analyze"))
        elif kind == "progress":
            ph = ev["phase"]
            self.ball = self.ball or ph == "ball"
            lo, hi = self.bounds(ph)
            if ph == "analyze":
                frac = ev["frame"] / max(1, ev["frames"])
                total = ev["done"] / max(1, ev["total"])
                self.step_text = (f"Analyse Datei {ev['video_no']}/{ev['videos']}: {ev['video']}  "
                                  f"{ev['frame']}/{ev['frames']} Keyframes")
                self.metrics = (f"{ev['fps']:.1f} fps   {ev['realtime']:.1f}× Echtzeit   "
                                f"Restzeit Analyse {fmt_eta(ev.get('eta_s'))}")
                if "set" in ev:
                    n = ev["set"]
                    txt = f"Satz {n}: Ballwechsel {ev['rallies']}"
                    if "score" in ev:
                        txt += f"   Stand {ev['score']}   Sätze {ev['games']}"
                    if "expected" in ev:
                        txt += f"   (Ergebnis {ev['expected']} = {ev['expected_points']} Punkte)"
                    self.live = txt
                    row = self.sets.setdefault(n, {"set": n})
                    row.update({"video": ev["video"], "rallies": ev["rallies"], "status": "läuft",
                                "score": ev.get("score", ""), "expected": ev.get("expected", "")})
                    # earlier sets of the same video are finished
                    for k in range(n - len(ev.get("sets_in_video", [1])) + 1, n):
                        if k in self.sets:
                            self.sets[k]["status"] = "erkannt"
            elif ph == "ball":
                frac = total = ev["share"]
                self.step_text = "Ball verfolgen: wer hat welchen Ballwechsel gewonnen?"
                self.metrics = f"{100 * frac:.0f} %   Restzeit für diesen Schritt {fmt_eta(ev.get('eta_s'))}"
            elif ph in ("cut", "join"):
                frac = ev["bytes"] / ev["expected"]
                total = frac
                self.step_text = (f"Schneiden: Clip {ev['done']}/{ev['total']}" if ev.get("total") else "Schneiden") \
                    if ph == "cut" else "Clips zusammenfügen" if frac < 0.995 else "Datei wird abgeschlossen …"
                self.metrics = (f"{ev['bytes'] / 1e9:.1f} von {ev['expected'] / 1e9:.1f} GB   {ev['rate'] / 1e6:.0f} MB/s   "
                                f"Restzeit für diesen Schritt {fmt_eta(ev.get('eta_s'))}")
            else:
                frac = ev["t"] / ev["duration"] if ev.get("duration") else 0.0
                total = frac
                self.step_text = f"Scoreboard einbrennen: {ev['t']:.0f}/{ev['duration']:.0f} s"
                self.metrics = (f"{ev['fps']:.0f} fps   {ev['realtime']:.2f}× Echtzeit   "
                                f"Restzeit {fmt_eta(ev.get('eta_s'))}")
                if ev.get("finishing"):
                    self.step_text, self.metrics = "Datei wird abgeschlossen …", ""
            self.step = min(1.0, frac)
            what = {"analyze": "Analyse", "ball": "Ball verfolgen", "cut": "Schneiden", "join": "Zusammenfügen", "encode": "Einbrennen"}[ph]
            # the remaining time of the analysis is for all files, so its percent too
            self.title = "Datei wird abgeschlossen" if ev.get("finishing") else \
                title_text(total if ph == "analyze" else frac, ev.get("eta_s"), what)
            self.overall = lo + (hi - lo) * min(1.0, total)
        elif kind == "set":
            row = self.sets.setdefault(ev["set"], {"set": ev["set"]})
            row.update({"video": ev["video"], "rallies": ev["rallies"], "status": "erkannt",
                        "time": f"{fmt_eta(ev['start'])}–{fmt_eta(ev['end'])}" if ev.get("start") is not None else "",
                        "expected": ev.get("expected", ""), "score": ev.get("score", "")})
            if "diff" in ev:
                row["diff"] = ev["diff"]
        elif kind == "check":
            for r in ev["sets"]:
                row = self.sets.setdefault(r["set"], {"set": r["set"], "video": "-", "rallies": "-"})
                row["expected"] = r["expected"] or ""
                row["diff"] = r["diff"]
                row["status"] = "ok" if r["note"] == "ok" else ("fehlt im Video" if r["detected"] is None
                                                                else "prüfen")
        elif kind == "written":
            self.title = ""
            self.overall, self.step = 1.0, 1.0
            self.step_text = f"Fertig: {ev['output']}"
            if ev.get("bytes"):
                self.metrics = f"{ev['bytes'] / 1e9:.2f} GB"
        elif kind == "end" and self.dry_run:
            self.title = ""          # e.g. the review comes next
            self.overall, self.step = 1.0, 1.0
            self.step_text = "Prüfung fertig"


def detect_gpu() -> dict:
    """Best settings for this machine: CUDA for the model if torch sees a GPU,
    NVDEC/NVENC if ffmpeg offers them."""
    found = {"device": "cpu", "hwaccel": "none", "encoder": "libx264", "info": []}
    flags = {"creationflags": 0x08000000} if os.name == "nt" else {}   # CREATE_NO_WINDOW
    try:
        out = subprocess.run([sys.executable, "-c",
                              "import torch;print(torch.cuda.is_available() and torch.cuda.get_device_name(0) or '')"],
                             capture_output=True, text=True, timeout=60, **flags).stdout.strip()
        if out:
            found["device"] = "cuda:0"
            found["info"].append(f"GPU: {out}")
        else:
            found["info"].append("torch sieht keine CUDA-GPU (CPU-Version von torch installiert?)")
    except Exception as e:  # noqa: BLE001
        found["info"].append(f"torch-Prüfung fehlgeschlagen: {e}")
    try:
        hw = subprocess.run(["ffmpeg", "-hide_banner", "-hwaccels"], capture_output=True, text=True,
                            timeout=30, **flags).stdout
        enc = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True,
                             timeout=30, **flags).stdout
        if "cuda" in hw.split():
            found["hwaccel"] = "cuda"
        if "h264_nvenc" in enc:
            found["encoder"] = "h264_nvenc"
        found["info"].append(f"ffmpeg: Dekodierung {found['hwaccel']}, Kodierung {found['encoder']}")
    except FileNotFoundError:
        found["info"].append("ffmpeg nicht gefunden: bitte installieren (winget install Gyan.FFmpeg)")
    return found


def load_settings() -> dict:
    cfg = dict(DEFAULTS)
    try:
        cfg.update(json.loads(SETTINGS.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    if isinstance(cfg["denoise"], bool):         # settings of older versions
        cfg["denoise"] = "strong" if cfg["denoise"] else "keep"
    return cfg


# what belongs to one match and is kept next to its videos
GAME_KEYS = ("match_type", "report_url", "report_match", "event", "game", "played", "top", "bottom", "top_qttr", "bottom_qttr", "top_color", "bottom_color",
             "auto_colors", "set_scores", "first_server", "best_of", "points", "warmth", "tint")


def thumbnail_path(video: str) -> Path:
    return Path(video).with_suffix(".thumbnail.jpg")


def game_path(video: str) -> Path:
    return Path(video).with_suffix(".ttcut.game.json")


def save_game(cfg: dict, swap: bool = False) -> None:
    """Keep the details of the match next to each of its videos."""
    for video in cfg["videos"]:
        d = {k: cfg[k] for k in GAME_KEYS}
        d.update(swap=swap, videos=[Path(x).name for x in cfg["videos"]])
        game_path(video).write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")


def save_game_details(cfg: dict) -> None:
    """Date and QTTR values typed after cutting: into the details kept before, when they are of this match."""
    for video in cfg["videos"]:
        try:
            d = json.loads(game_path(video).read_text(encoding="utf-8"))
            new = {k: cfg[k] for k in ("played", "top_qttr", "bottom_qttr")}
            if all(d[k] == cfg[k] for k in ("event", "game", "top", "bottom")) and any(d.get(k, "") != x for k, x in new.items()):
                game_path(video).write_text(json.dumps({**d, **new}, indent=2, ensure_ascii=False), encoding="utf-8")
        except (OSError, ValueError, TypeError, LookupError):
            continue


def load_game(videos: list[str]) -> dict | None:
    """The details kept for the first of these videos that has some."""
    for video in videos:
        try:
            d = json.loads(game_path(video).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict):
            continue
        out = {k: d[k] for k in GAME_KEYS if type(d.get(k)) is type(DEFAULTS[k])}
        if out.get("match_type", "free") not in MATCH_TYPES:
            del out["match_type"]
        names = d.get("videos")
        out["videos"] = [x for x in names if isinstance(x, str)] if isinstance(names, list) else []
        out["swap"] = d.get("swap") is True
        return out
    return None


def work_area(width: int, height: int) -> tuple[int, int, int, int]:
    """x, y, width, height of the screen without the taskbar."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        r = wintypes.RECT()
        if ctypes.windll.user32.SystemParametersInfoW(0x30, 0, ctypes.byref(r), 0):    # SPI_GETWORKAREA
            return r.left, r.top, r.right - r.left, r.bottom - r.top
    return 0, 0, width, height - 50


def save_settings(cfg: dict) -> None:
    try:
        SETTINGS.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


# --------------------------------------------------------------------------
# window
# --------------------------------------------------------------------------

def main() -> None:
    import tkinter as tk
    from tkinter import colorchooser, filedialog, messagebox, ttk
    from tkinter.scrolledtext import ScrolledText

    import report

    cfg = load_settings()
    use_ffmpeg_dir(cfg.get("ffmpeg_dir", ""))
    root = tk.Tk()
    version = app_version()
    base_title = "ttcut – Tischtennis-Ballwechsel schneiden" + (f" ({version})" if version else "")
    root.title(base_title)
    busy_titles = {"run": "", "upload": ""}      # both can be going on at the same time

    def set_title(kind: str, text: str):
        """Progress in front of the title of the main window, the one in the taskbar."""
        if busy_titles[kind] != text:
            busy_titles[kind] = text
            root.title(" – ".join([" | ".join(t for t in busy_titles.values() if t), base_title]) if any(busy_titles.values())
                       else base_title)

    v = {k: (tk.BooleanVar(value=val) if isinstance(val, bool) else tk.StringVar(value=str(val)))
         for k, val in cfg.items() if k not in ("videos", "points")}
    v["device"].set(device_label(cfg["device"]))
    state = {"proc": None, "report": None, "matches": [], "after": None, "cancel": False, "pick": None, "qttr": {}}
    q: queue.Queue = queue.Queue()

    def current() -> dict:
        c = {k: var.get() for k, var in v.items()}
        c["device"] = device_raw(c["device"])
        c["videos"] = list(videos.get(0, "end"))
        c["points"] = points.get("1.0", "end")
        return c

    # ---- top bar: ffmpeg folder, dark mode
    topbar = ttk.Frame(root, padding=(6, 4, 6, 0))
    topbar.pack(side="top", fill="x")
    ttk.Label(topbar, text="FFmpeg-Ordner:").pack(side="left")
    ttk.Entry(topbar, textvariable=v["ffmpeg_dir"], width=40).pack(side="left", padx=(4, 2))
    ttk.Button(topbar, text="…", width=3, command=lambda: v["ffmpeg_dir"].set(
        filedialog.askdirectory(title="Ordner mit ffmpeg.exe und ffprobe.exe") or v["ffmpeg_dir"].get())
    ).pack(side="left")
    ttk.Label(topbar, text="leer = aus PATH bzw. winget", foreground="gray").pack(side="left", padx=6)
    dark_btn = ttk.Button(topbar, width=14, command=lambda: toggle_dark())
    dark_btn.pack(side="right")

    # ---- banner for missing Python packages (only shown when some are missing)
    req_banner = ttk.Frame(root, padding=(6, 4))
    req_lbl = ttk.Label(req_banner, text="", foreground="#c00000")
    req_lbl.pack(side="left", fill="x", expand=True)
    req_btn = ttk.Button(req_banner, text="Pakete jetzt installieren", command=lambda: install_packages())
    req_btn.pack(side="right")

    # ---- layout: left settings, right log
    paned = ttk.PanedWindow(root, orient="horizontal")
    paned.pack(fill="both", expand=True)
    # The start buttons stay visible at the bottom; the settings above them scroll if the screen is too small.
    side = ttk.Frame(paned)
    fb = ttk.Frame(side, padding=(6, 8))
    fb.pack(side="bottom", fill="x")
    scroll = ttk.Scrollbar(side, orient="vertical")
    form = tk.Canvas(side, highlightthickness=0, borderwidth=0, yscrollincrement=20, yscrollcommand=scroll.set)
    scroll.configure(command=form.yview)
    form.pack(side="left", fill="both", expand=True)
    left = ttk.Frame(form, padding=6)
    left_id = form.create_window(0, 0, window=left, anchor="nw")

    def fit_form(_e=None):
        need = left.winfo_reqheight()
        form.configure(scrollregion=(0, 0, 1, need), width=left.winfo_reqwidth())
        form.itemconfigure(left_id, width=form.winfo_width())
        if need > form.winfo_height() + 1:
            if not scroll.winfo_ismapped():
                scroll.pack(side="right", fill="y", before=form)
        elif scroll.winfo_ismapped():
            scroll.pack_forget()
            form.yview_moveto(0)

    def wheel(e):
        w = root.winfo_containing(e.x_root, e.y_root)
        inside = w is not None and str(w).startswith(str(form))
        if inside and w.winfo_class() not in ("Listbox", "Text", "TCombobox") and scroll.winfo_ismapped():
            form.yview_scroll(-1 if e.delta > 0 else 1, "units")
    left.bind("<Configure>", fit_form)
    form.bind("<Configure>", fit_form)
    root.bind_all("<MouseWheel>", wheel)
    right = ttk.Frame(paned, padding=6)
    paned.add(side, weight=2)
    paned.add(right, weight=3)

    # videos
    fv = ttk.LabelFrame(left, text="Videos (in Aufnahme-Reihenfolge)", padding=6)
    fv.pack(fill="x")
    videos = tk.Listbox(fv, height=5, selectmode="extended")
    videos.grid(row=0, column=0, rowspan=5, sticky="nsew")
    fv.columnconfigure(0, weight=1)
    for p in cfg["videos"]:
        videos.insert("end", p)

    def add_videos():
        files = filedialog.askopenfilenames(title="Videos wählen",
                                            filetypes=[("Videos", "*.mp4 *.MP4 *.mov *.MOV"), ("Alle", "*.*")])
        first = videos.size() == 0
        for f in files:
            videos.insert("end", f)
        game = load_game(list(files))
        if first and files:
            v["played"].set("")                               # never the one of the last match
        if first and game:
            show_game(game)
            missing = [n for n in game["videos"] if n not in {Path(f).name for f in files}]
            log("Spieldetails von diesem Video geladen." + (
                f" Zum Spiel gehören auch: {', '.join(missing)}" if missing else ""))
        elif first and files and (v["top"].get() or v["bottom"].get()):
            log("Für dieses Video sind noch keine Spieldetails gespeichert, es stehen noch die vom letzten Spiel da: "
                "bitte prüfen.")
        elif game and any(game.get(k, "") != v[k].get() for k in ("event", "game", "top", "bottom")):
            log("Zu den neuen Videos sind andere Spieldetails gespeichert. Zum Laden erst alle Videos aus der Liste "
                "entfernen und diese dann neu hinzufügen.")
        if files and (first or not v["output"].get()):        # a new match never keeps the output of the last one
            v["output"].set(str(Path(files[0]).with_name("schnitt.mp4")))
        propose_date()

    def propose_date():
        """The day of the recording, unless there is a date already."""
        vids = list(videos.get(0, "end"))
        if not vids or v["played"].get().strip():
            return
        use_ffmpeg_dir(v["ffmpeg_dir"].get())

        def work():
            day = recorded_on(vids[0])

            def show():
                if day and not v["played"].get().strip() and vids[0] in videos.get(0, "end"):
                    v["played"].set(day)
            q.put(("call", show))
        threading.Thread(target=work, daemon=True).start()

    def show_game(game: dict):
        state.update(report=None, matches=[], pick=None)      # the report of the last match
        match_box["values"] = []
        for k in GAME_KEYS:
            if k in game and k != "points":
                v[k].set(game[k])
        swap.set(game["swap"])
        points.delete("1.0", "end")
        points.insert("1.0", game.get("points", ""))
        show_type()

    def keep_game(c: dict):
        try:
            save_game(c, swap.get())
        except OSError as e:
            log(f"Spieldetails konnten nicht neben den Videos gespeichert werden: {e}")

    def remove_videos():
        for i in reversed(videos.curselection()):
            videos.delete(i)

    def move(delta):
        sel = list(videos.curselection())
        if len(sel) != 1:
            return
        i, j = sel[0], sel[0] + delta
        if 0 <= j < videos.size():
            item = videos.get(i)
            videos.delete(i)
            videos.insert(j, item)
            videos.selection_set(j)

    ttk.Button(fv, text="Hinzufügen…", command=add_videos).grid(row=0, column=1, sticky="ew", padx=4)
    ttk.Button(fv, text="Entfernen", command=remove_videos).grid(row=1, column=1, sticky="ew", padx=4)
    ttk.Button(fv, text="▲", command=lambda: move(-1)).grid(row=2, column=1, sticky="ew", padx=4)
    ttk.Button(fv, text="▼", command=lambda: move(1)).grid(row=3, column=1, sticky="ew", padx=4)
    ttk.Button(fv, text="Vorschau", command=lambda: preview_videos()).grid(row=4, column=1, sticky="ew", padx=4)
    videos.bind("<Double-Button-1>", lambda _e: preview_videos())

    fo = ttk.Frame(fv)
    fo.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(6, 0))
    ttk.Label(fo, text="Ausgabe:").pack(side="left")
    ttk.Entry(fo, textvariable=v["output"]).pack(side="left", fill="x", expand=True, padx=4)

    def pick_output():
        old = Path(v["output"].get() or "schnitt.mp4")
        folder = Path(videos.get(0)).parent if videos.size() else old.parent
        f = filedialog.asksaveasfilename(defaultextension=".mp4", filetypes=[("MP4", "*.mp4")], initialfile=old.name,
                                         initialdir=str(folder) if folder.is_dir() else None)
        if f:
            v["output"].set(f)
    ttk.Button(fo, text="…", width=3, command=pick_output).pack(side="left")
    fsnd = ttk.Frame(fv)
    fsnd.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(6, 0))
    ttk.Label(fsnd, text="Ton:").pack(side="left")

    def choice(key: str, names: dict, width: int, frame=fsnd):
        box = ttk.Combobox(frame, values=list(names.values()), width=width, state="readonly")
        box.pack(side="left", padx=4)
        box.set(names.get(v[key].get(), names["keep"]))

        def pick(_e=None):
            v[key].set(list(names)[box.current()])
            box.selection_clear()
        box.bind("<<ComboboxSelected>>", pick)
    choice("audio", AUDIO, 27)
    ttk.Label(fsnd, text="Lautstärke:").pack(side="left", padx=(8, 0))
    choice("volume", VOLUME, 11)
    fnoise = ttk.Frame(fv)
    fnoise.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(6, 0))
    ttk.Checkbutton(fnoise, text="Brummen entfernen", variable=v["dehum"]).pack(side="left")
    ttk.Label(fnoise, text="Rauschen mindern:").pack(side="left", padx=(16, 0))
    choice("denoise", DENOISE, 15, fnoise)

    # match type
    fm = ttk.LabelFrame(left, text="Spiel", padding=6)
    fm.pack(fill="x", pady=6)
    for i, (key, label) in enumerate(MATCH_TYPES.items()):
        ttk.Radiobutton(fm, text=label, value=key, variable=v["match_type"],
                        command=lambda: show_type()).grid(row=i // 2, column=i % 2, sticky="w", padx=(0, 10))

    league = ttk.Frame(fm)
    source_lbl = ttk.Label(league)
    source_lbl.grid(row=4, column=0, sticky="w", pady=(4, 0))
    league_entry = ttk.Entry(league, textvariable=v["league_url"])
    cup = ttk.Frame(league)
    cup_box = ttk.Combobox(cup, state="readonly", width=34, values=[f"{name} ({k})" for k, name in report.STC_ASSOCIATIONS.items()])
    cup_box.pack(side="left")
    if v["stc_association"].get() not in report.STC_ASSOCIATIONS:
        v["stc_association"].set(DEFAULTS["stc_association"])
    cup_box.current(list(report.STC_ASSOCIATIONS).index(v["stc_association"].get()))

    def pick_association(_e=None):
        v["stc_association"].set(list(report.STC_ASSOCIATIONS)[cup_box.current()])
        cup_box.selection_clear()
    cup_box.bind("<<ComboboxSelected>>", pick_association)
    ttk.Label(cup, text="Jahr:").pack(side="left", padx=(8, 0))
    last_cup = max(report.STC_FIRST_YEAR, stc_season(*time.localtime()[:2]))
    cup_year = ttk.Combobox(cup, state="readonly", width=6, values=list(range(last_cup, report.STC_FIRST_YEAR - 1, -1)))
    cup_year.current(0)
    cup_year.pack(side="left", padx=4)
    ttk.Button(league, text="Runde durchsuchen…", command=lambda: league_browser()).grid(
        row=4, column=3, sticky="w", pady=(4, 0))
    ttk.Label(league, text="Spielbericht-URL:").grid(row=0, column=0, sticky="w")
    ttk.Entry(league, textvariable=v["report_url"]).grid(row=0, column=1, columnspan=3, sticky="ew", padx=4)
    ttk.Label(league, text="Spieler (Filter):").grid(row=1, column=0, sticky="w")
    ttk.Entry(league, textvariable=v["player_filter"], width=24).grid(row=1, column=1, sticky="w", padx=4)
    ttk.Button(league, text="Spielbericht laden", command=lambda: load_report()).grid(row=1, column=2, sticky="w")
    ttk.Label(league, text="Spiel:").grid(row=2, column=0, sticky="w")
    match_box = ttk.Combobox(league, textvariable=v["report_match"], state="readonly")
    match_box.grid(row=2, column=1, columnspan=3, sticky="ew", padx=4, pady=2)
    swap = tk.BooleanVar(value=False)
    ttk.Checkbutton(league, text="Gast oben im Scoreboard", variable=swap,
                    command=lambda: apply_match()).grid(row=3, column=1, sticky="w")
    ttk.Button(league, text="YouTube…", command=lambda: youtube_window()).grid(row=3, column=3, sticky="w")
    ttk.Button(league, text="Vorschaubild…", command=lambda: youtube_window(True)).grid(row=3, column=2, sticky="e", padx=4)
    league.columnconfigure(1, weight=1)

    other = ttk.Frame(fm)
    ttk.Label(other, text="Veranstaltung:").grid(row=0, column=0, sticky="w")
    ttk.Entry(other, textvariable=v["event"]).grid(row=0, column=1, sticky="ew", padx=4)
    ttk.Label(other, text="Runde / Spiel:").grid(row=1, column=0, sticky="w")
    ttk.Entry(other, textvariable=v["game"]).grid(row=1, column=1, sticky="ew", padx=4)
    ttk.Label(other, text="Datum:").grid(row=2, column=0, sticky="w")
    ttk.Entry(other, textvariable=v["played"], width=12).grid(row=2, column=1, sticky="w", padx=4)
    ttk.Button(other, text="YouTube…", command=lambda: youtube_window()).grid(row=1, column=2, sticky="ew")
    ttk.Button(other, text="Vorschaubild…", command=lambda: youtube_window(True)).grid(row=0, column=2, sticky="ew")
    other.columnconfigure(1, weight=1)

    common = ttk.Frame(fm)
    common.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(6, 0))
    ttk.Label(common, text="Spieler oben:").grid(row=0, column=0, sticky="w")
    ttk.Label(common, text="Spieler unten:").grid(row=1, column=0, sticky="w")
    def player_fields(row: int, side: str):
        box = ttk.Frame(common)
        box.grid(row=row, column=1, sticky="ew", padx=4)
        box.columnconfigure(0, weight=1)
        ttk.Entry(box, textvariable=v[side]).grid(row=0, column=0, sticky="ew")
        extra = ttk.Frame(box)
        extra.grid(row=0, column=1)
        ttk.Label(extra, text="QTTR:").pack(side="left", padx=(8, 4))
        ttk.Entry(extra, textvariable=v[side + "_qttr"], width=11).pack(side="left")

        def new_name(*_):                        # never keep the value of another player
            free = v["match_type"].get() not in WITH_REPORT      # else load_qttr gets the ones of the match day
            v[side + "_qttr"].set(known_qttr(v[side].get(), v["qttr_known"].get()) if free else "")

        def new_value(*_):
            if v["match_type"].get() not in WITH_REPORT:
                v["qttr_known"].set(remember_qttr(v[side].get(), v[side + "_qttr"].get(), v["qttr_known"].get()))
        v[side].trace_add("write", new_name)
        v[side + "_qttr"].trace_add("write", new_value)
    player_fields(0, "top")
    player_fields(1, "bottom")

    def color_button(row: int, key: str, who: str):
        def choose():
            c = colorchooser.askcolor(color=v[key].get(), parent=root, title=f"Trikotfarbe {who}")[1]
            if c:
                v["auto_colors"].set(False)      # chosen by hand: this counts
                v[key].set(c)

        def show(*_):
            btn.configure(bg=v[key].get(), activebackground=v[key].get())
        ttk.Label(common, text="Trikot:").grid(row=row, column=2, sticky="e")
        btn = tk.Button(common, width=4, relief="solid", borderwidth=1, command=choose)
        btn.grid(row=row, column=3, padx=4, pady=1)
        v[key].trace_add("write", show)
        show()
    color_button(0, "top_color", "oben")
    color_button(1, "bottom_color", "unten")
    ttk.Checkbutton(common, text="automatisch\naus dem Video", variable=v["auto_colors"]).grid(row=0, column=4, rowspan=2, sticky="w")
    ttk.Label(common, text="Satzergebnisse (oben:unten):").grid(row=2, column=0, sticky="w")
    ttk.Entry(common, textvariable=v["set_scores"]).grid(row=2, column=1, sticky="ew", padx=4)
    ttk.Label(common, text="z. B. 9:11, 10:12, 11:9 – optional, dient zur Kontrolle der Erkennung; "
                           "Doppel: \"Name A / Name B\"", foreground="gray").grid(row=3, column=1, sticky="w")
    common.columnconfigure(1, weight=1)
    fm.columnconfigure(2, weight=1)

    def show_type():
        t = v["match_type"].get()
        league.grid_forget()
        other.grid_forget()
        if t in WITH_REPORT:
            league.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(6, 0))
            source_lbl.configure(text="Verband:" if t == "stc" else "Liga (click-tt):")
            for kind, widget in (("league", league_entry), ("stc", cup)):
                if kind == t:
                    widget.grid(row=4, column=1, columnspan=2, sticky="ew", padx=4, pady=(4, 0))
                else:
                    widget.grid_forget()
        else:
            other.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(6, 0))
            if t == "firmenrunde" and not v["event"].get():
                v["event"].set("Firmenrunde Karlsruhe")

    def load_report():
        url = v["report_url"].get().strip()
        if not url:
            messagebox.showwarning("Spielbericht", "Bitte die URL des Spielberichts auf mytischtennis.de eintragen oder das Spiel "
                                                   "über „Runde durchsuchen…“ auswählen.")
            return
        log(f"Lade Spielbericht {url}")

        def work():
            try:
                q.put(("report", report.fetch(url)))
            except Exception as e:  # noqa: BLE001
                q.put(("error", f"Spielbericht konnte nicht geladen werden: {e}"))
        threading.Thread(target=work, daemon=True).start()

    def show_report(rep):
        state["report"] = rep
        flt = v["player_filter"].get().strip()
        ms = rep.for_player(flt) if flt else rep.matches
        if not ms:
            ms = rep.matches
            log(f"Kein Spiel mit '{flt}' gefunden, zeige alle.")
        pick, state["pick"] = state["pick"], None
        if pick and not any(m.label == pick for m in ms):
            ms = rep.matches             # the game chosen in the league browser is not in the filter
        state["matches"] = ms
        match_box["values"] = [m.describe() for m in ms]
        # preselect: the game from the league browser, else the doubles if there is one, else the first
        idx = next((i for i, m in enumerate(ms) if m.label == pick), None) if pick else None
        if idx is None:
            idx = next((i for i, m in enumerate(ms) if m.doubles), 0)
        match_box.current(idx)
        log(f"{rep.date} {rep.league}: {rep.home_team} - {rep.away_team}, {len(rep.matches)} Spiele")
        apply_match()

    def apply_match(*_):
        rep = state["report"]
        i = match_box.current()
        if rep is None or i < 0:
            return
        m = state["matches"][i]
        top, bottom = " / ".join(m.home), " / ".join(m.away)
        scores = [(h, a) for h, a in m.sets]
        if swap.get():
            top, bottom = bottom, top
            scores = [(a, h) for h, a in scores]
        old, new = (v["top"].get(), v["bottom"].get()), (top, bottom)
        event = f"{rep.home_team} - {rep.away_team}".strip(" -")
        same = set(old) == set(new) and (v["event"].get(), v["game"].get()) == (event, m.label)
        typed = free_qttr(current()) if same else {}         # loaded again or swapped
        if new == old[::-1]:                     # only swapped: server and points move along
            v["first_server"].set({"top": "bottom", "bottom": "top"}.get(v["first_server"].get(), ""))
            flipped = points.get("1.0", "end").strip().upper().translate(str.maketrans("TB", "BT"))
            points.delete("1.0", "end")
            points.insert("1.0", flipped)
        elif new != old:                         # another match: nothing of the last one is valid
            v["first_server"].set("")
            points.delete("1.0", "end")
        if new != old:
            cols = carry_colors({k: v[k].get() for k in ("top", "bottom", "top_color", "bottom_color")}, new)
            v["top_color"].set(cols[0])
            v["bottom_color"].set(cols[1])
        v["top"].set(top)
        v["bottom"].set(bottom)
        v["set_scores"].set(", ".join(f"{a}:{b}" for a, b in scores))
        v["event"].set(event)
        v["game"].set(m.label)
        show_qttr(typed)
        load_qttr(rep, m.home + m.away)

    def show_qttr(values: dict):
        """values by name_key; what is in the fields stays."""
        values = {**values, **free_qttr(current())}
        for side in ("top", "bottom"):
            text = qttr_text(v[side].get(), values)
            if text != v[side + "_qttr"].get():
                v[side + "_qttr"].set(text)

    def match_qttr(rep, names: list) -> dict:
        """As report.qttr_at_match, but asks the site only once for each match. Takes some seconds."""
        key = (rep.url, tuple(sorted(names)))
        if key not in state["qttr"]:
            found = report.qttr_at_match(rep, names)
            if not all(val for val, _ in found.values()):
                return found                                  # maybe the next time
            state["qttr"][key] = found
        return state["qttr"][key]

    def load_qttr(rep, names: list):
        if (rep.url, tuple(sorted(names))) not in state["qttr"]:
            log("QTTR-Werte werden geladen …")

        def work():
            try:
                found, err = match_qttr(rep, names), ""
            except Exception as e:  # noqa: BLE001
                found, err = {}, f"QTTR-Werte nicht geladen: {e}"

            def show():
                if set(split_names(v["top"].get()) + split_names(v["bottom"].get())) != set(names):
                    return                                    # another match was chosen meanwhile
                show_qttr({name_key(n): val for n, (val, _) in found.items() if val})
                log(err or "QTTR: " + ", ".join(f"{n} {val} ({QTTR_KINDS.get(kind, kind)})" if val else f"{n} nicht gefunden, bitte eintragen"
                                                for n, (val, kind) in found.items()))
            q.put(("call", show))
        threading.Thread(target=work, daemon=True).start()

    match_box.bind("<<ComboboxSelected>>", apply_match)

    # scoreboard
    fs = ttk.LabelFrame(left, text="Scoreboard und Logo ins Video einbrennen (kodiert neu)", padding=6)
    fs.pack(fill="x")
    ttk.Checkbutton(fs, text="aktiv", variable=v["scoreboard"]).grid(row=0, column=0, sticky="w")
    ttk.Label(fs, text="Erster Aufschlag:").grid(row=0, column=1, sticky="e")
    server_box = ttk.Combobox(fs, width=26, state="readonly")
    server_box.grid(row=0, column=2, sticky="w", padx=4)

    def show_server(*_):
        server_box.configure(values=[v["top"].get().strip() or "Spieler oben", v["bottom"].get().strip() or "Spieler unten"])
        side = v["first_server"].get()
        server_box.set({"top": server_box["values"][0], "bottom": server_box["values"][1]}.get(side, "bitte wählen"))

    def pick_server(_e=None):
        v["first_server"].set(("top", "bottom")[server_box.current()])
        server_box.selection_clear()
    server_box.bind("<<ComboboxSelected>>", pick_server)
    for name in ("top", "bottom", "first_server"):
        v[name].trace_add("write", show_server)
    show_server()
    ttk.Label(fs, text="Best of:").grid(row=0, column=3, sticky="e")
    ttk.Combobox(fs, textvariable=v["best_of"], values=["3", "5", "7"], width=4,
                 state="readonly").grid(row=0, column=4, sticky="w", padx=4)
    ttk.Label(fs, text="Einblenden:").grid(row=0, column=5, sticky="e")
    corner = ttk.Combobox(fs, values=list(CORNERS.values()), width=12, state="readonly")
    corner.grid(row=0, column=6, sticky="w", padx=4)
    corner.set(CORNERS.get(v["scoreboard_pos"].get(), CORNERS["tl"]))

    def pick_corner(_e=None):
        v["scoreboard_pos"].set(list(CORNERS)[corner.current()])
        corner.selection_clear()
    corner.bind("<<ComboboxSelected>>", pick_corner)
    ttk.Checkbutton(fs, text="Anzeigetafel der Halle automatisch suchen, egal wo sie im Bild steht (bei „Schnitt prüfen…“)", variable=v["find_board"]).grid(
        row=1, column=0, columnspan=7, sticky="w", pady=(4, 0))
    ttk.Checkbutton(fs, text="Ohne Anzeigetafel: Punkte aus Aufschlag und Seitenwechsel schätzen (Gewinner in „Schnitt prüfen…“ mit G ändern)",
                    variable=v["guess_points"]).grid(row=6, column=0, columnspan=7, sticky="w", pady=(4, 0))
    ttk.Checkbutton(fs, text="… und dafür den Ball verfolgen: dauert einige Minuten, dafür stimmen die Gewinner viel öfter",
                    variable=v["follow_ball"]).grid(row=7, column=0, columnspan=7, sticky="w", padx=(20, 0))
    ttk.Label(fs, text="Punktfolge: leer lassen, wenn die Anzeigetafel der Halle im Bild ist oder die Punkte geschätzt werden.\n"
                       "Sonst eine Zeile pro Satz: T = oben gewinnt den Ballwechsel, B = unten").grid(
        row=2, column=0, columnspan=7, sticky="w", pady=(6, 0))
    points = tk.Text(fs, height=5, font=("Consolas", 10))
    points.grid(row=3, column=0, columnspan=7, sticky="ew")
    points.insert("1.0", cfg.get("points", ""))
    fs.columnconfigure(6, weight=1)
    flogo = ttk.Frame(fs)
    flogo.grid(row=5, column=0, columnspan=7, sticky="ew", pady=(6, 0))
    ttk.Checkbutton(flogo, text="Logo einblenden (auch ohne Scoreboard)", variable=v["logo"]).pack(side="left")
    ttk.Button(flogo, text="…", width=3, command=lambda: v["logo_file"].set(filedialog.askopenfilename(
        title="Logo (PNG, am besten mit durchsichtigem Hintergrund)",
        filetypes=[("Bilder", "*.png *.PNG *.webp *.jpg *.jpeg")]) or v["logo_file"].get())).pack(side="right")
    ttk.Entry(flogo, textvariable=v["logo_file"]).pack(side="left", fill="x", expand=True, padx=6)
    look = ttk.Frame(fs)
    look.grid(row=4, column=0, columnspan=7, sticky="w", pady=(6, 0))
    ttk.Button(look, text="Vorschau im Video: Größe, Trikotfarben, Logo, Farbe und Kontrast…",
               command=lambda: preview_board()).pack(side="left")
    size_lbl = ttk.Label(look)
    size_lbl.pack(side="left", padx=8)

    def board_percent() -> int:
        try:
            return min(60, max(10, round(float(v["scoreboard_width"].get()) * 100)))
        except ValueError:
            return 35

    def show_size(*_):
        c = {k: v[k].get() for k in ("saturation", "contrast", "warmth", "tint")}
        white = balance_percent(c, "warmth") or balance_percent(c, "tint")
        size_lbl.configure(text=f"Größe: {board_percent()} % der Videobreite, Farbe +{boost_percent(c, 'saturation')} %, "
                                f"Kontrast +{boost_percent(c, 'contrast')} %" + (", Weißabgleich" if white else ""))
    for name in ("scoreboard_width", "saturation", "contrast", "warmth", "tint"):
        v[name].trace_add("write", show_size)
    show_size()

    # hardware + advanced
    fh = ttk.LabelFrame(left, text="Hardware", padding=6)
    fh.pack(fill="x", pady=6)
    ttk.Label(fh, text="Erkennung:").grid(row=0, column=0, sticky="w")
    ttk.Combobox(fh, textvariable=v["device"], values=list(DEVICE_LABELS.values()), width=16).grid(
        row=0, column=1, sticky="w", padx=4)
    ttk.Label(fh, text="Dekodierung:").grid(row=0, column=2, sticky="w")
    ttk.Combobox(fh, textvariable=v["hwaccel"], values=["none", "cuda", "d3d11va", "auto"], width=8).grid(
        row=0, column=3, sticky="w", padx=4)
    ttk.Label(fh, text="Kodierung:").grid(row=0, column=4, sticky="w")
    ttk.Combobox(fh, textvariable=v["encoder"], values=["libx264", "h264_nvenc", "hevc_nvenc"], width=11).grid(
        row=0, column=5, sticky="w", padx=4)

    def gpu_detect():
        log("Suche GPU …")
        use_ffmpeg_dir(v["ffmpeg_dir"].get())

        def work():
            q.put(("gpu", detect_gpu()))
        threading.Thread(target=work, daemon=True).start()
    ttk.Button(fh, text="GPU erkennen", command=gpu_detect).grid(row=0, column=6, padx=4)
    ttk.Button(fh, text="Geschwindigkeit testen…", command=lambda: speed_window()).grid(row=0, column=7, padx=4)

    fa = ttk.LabelFrame(left, text="Erweitert", padding=6)
    fa.pack(fill="x")
    fields = [("max_gap", "Lücke zusammenführen (s)"), ("min_len", "Mindestlänge (s)"),
              ("pre", "Puffer vorher (s)"), ("post", "Puffer nachher (s)"), ("set_gap", "Satzpause ab (s)")]
    for i, (key, label) in enumerate(fields):
        ttk.Label(fa, text=label).grid(row=i // 3, column=(i % 3) * 2, sticky="w")
        ttk.Entry(fa, textvariable=v[key], width=6).grid(row=i // 3, column=(i % 3) * 2 + 1, sticky="w", padx=4)
    ttk.Checkbutton(fa, text="neu analysieren", variable=v["reanalyze"]).grid(row=1, column=4, sticky="w")
    ttk.Checkbutton(fa, text="Teilclips behalten", variable=v["keep_clips"]).grid(row=1, column=5, sticky="w")
    ttk.Label(fa, text="Zonen:").grid(row=2, column=0, sticky="w")
    ttk.Entry(fa, textvariable=v["zones"]).grid(row=2, column=1, columnspan=4, sticky="ew", padx=4)
    ttk.Button(fa, text="…", width=3, command=lambda: v["zones"].set(
        filedialog.askopenfilename(title="Zonendatei", initialdir=str(APP_DIR), filetypes=[("JSON", "*.json")])
        or v["zones"].get())).grid(row=2, column=5, sticky="w")
    ttk.Label(fa, text="Erkennungsmodell:").grid(row=3, column=0, sticky="w")
    ttk.Entry(fa, textvariable=v["detector"]).grid(row=3, column=1, columnspan=4, sticky="ew", padx=4)
    ttk.Button(fa, text="…", width=3, command=lambda: v["detector"].set(
        filedialog.askopenfilename(title="Erkennungsmodell", initialdir=str(APP_DIR), filetypes=[("JSON", "*.json")])
        or v["detector"].get())).grid(row=3, column=5, sticky="w")
    ttk.Button(fa, text="Aus Handschnitt lernen…", command=lambda: learn_from_edit()).grid(
        row=4, column=1, columnspan=2, sticky="w", padx=4, pady=(4, 0))
    ttk.Button(fa, text="Zonen zeigen", command=lambda: preview_zones()).grid(
        row=4, column=3, columnspan=2, sticky="w", padx=4, pady=(4, 0))
    ttk.Label(fa, text="Modell leer = Regel aus der Zonendatei; mit Modell gelten dessen Zonen und "
                       "Glättungswerte", foreground="gray").grid(row=5, column=1, columnspan=5, sticky="w")
    ttk.Checkbutton(fa, text="Puffer oben auch mit Modell verwenden", variable=v["detector_padding"]).grid(
        row=6, column=1, columnspan=2, sticky="w", padx=4)
    ttk.Checkbutton(fa, text="Nach dem letzten Ballwechsel alles behalten (Handschlag)", variable=v["keep_end"]).grid(
        row=6, column=3, columnspan=3, sticky="w", padx=4)
    ttk.Checkbutton(fa, text="Korrekturen aus „Schnitt prüfen“ verwenden", variable=v["use_review"]).grid(
        row=7, column=1, columnspan=2, sticky="w", padx=4)
    ttk.Button(fa, text="Modell verbessern", command=lambda: improve_model()).grid(
        row=7, column=3, columnspan=2, sticky="w", padx=4)
    fa.columnconfigure(4, weight=1)

    # actions
    run_btn = ttk.Button(fb, text="Analysieren + Schneiden", command=lambda: start(False))
    run_btn.pack(side="left")
    check_btn = ttk.Button(fb, text="Nur prüfen", command=lambda: start(True))
    check_btn.pack(side="left", padx=6)
    review_btn = ttk.Button(fb, text="Schnitt prüfen…", command=lambda: review_cut())
    review_btn.pack(side="left", padx=(0, 6))
    stop_btn = ttk.Button(fb, text="Abbrechen", command=lambda: stop(), state="disabled")
    stop_btn.pack(side="left")
    ttk.Button(fb, text="Ausgabeordner öffnen", command=lambda: open_folder()).pack(side="right")

    # progress
    fp = ttk.LabelFrame(right, text="Fortschritt", padding=6)
    fp.pack(fill="x")
    ttk.Label(fp, text="Gesamt").grid(row=0, column=0, sticky="w")
    bar_all = ttk.Progressbar(fp, maximum=1000)
    bar_all.grid(row=0, column=1, sticky="ew", padx=4)
    pct_all = ttk.Label(fp, text="", width=6)
    pct_all.grid(row=0, column=2)
    ttk.Label(fp, text="Schritt").grid(row=1, column=0, sticky="w")
    bar_step = ttk.Progressbar(fp, maximum=1000)
    bar_step.grid(row=1, column=1, sticky="ew", padx=4)
    pct_step = ttk.Label(fp, text="", width=6)
    pct_step.grid(row=1, column=2)
    status = ttk.Label(fp, text="bereit", anchor="w")
    status.grid(row=2, column=0, columnspan=3, sticky="ew")
    metrics = ttk.Label(fp, text="", anchor="w", style="Muted.TLabel")
    metrics.grid(row=3, column=0, columnspan=3, sticky="ew")
    live = ttk.Label(fp, text="", anchor="w", font=("Segoe UI", 11, "bold"))
    live.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(4, 0))
    fp.columnconfigure(1, weight=1)

    cols = [("set", "Satz", 40), ("video", "Datei", 110), ("rallies", "Ballw.", 55), ("expected", "Ergebnis", 70),
            ("diff", "Abw.", 45), ("score", "Stand", 55), ("time", "Zeit im Video", 100), ("status", "Status", 90)]
    table = ttk.Treeview(right, columns=[c[0] for c in cols], show="headings", height=6)
    for key, label, w in cols:
        table.heading(key, text=label)
        table.column(key, width=w, anchor="center", stretch=key == "video")
    table.tag_configure("bad", foreground="#b00000")
    table.tag_configure("ok", foreground="#006000")
    table.tag_configure("run", foreground="#0050a0")
    table.pack(fill="x", pady=6)

    fl = ttk.Frame(right)
    fl.pack(fill="x")
    debug_btn = ttk.Menubutton(fl, text="Debug")
    debug_btn.pack(side="left")
    debug_menu = tk.Menu(debug_btn, tearoff=False)
    debug_btn["menu"] = debug_menu
    debug_menu.add_command(label="Geschwindigkeit testen…", command=lambda: speed_window())
    debug_menu.add_separator()
    debug_menu.add_command(label="Log öffnen (für Menschen)", command=lambda: open_log(0))
    debug_menu.add_command(label="Log öffnen (JSON)", command=lambda: open_log(1))
    debug_menu.add_command(label="KI-Zusammenfassung kopieren", command=lambda: copy_ai())

    # log
    logbox = ScrolledText(right, font=("Consolas", 9), state="disabled", wrap="none")
    logbox.pack(fill="both", expand=True, pady=(6, 0))
    state["model"] = None

    def paint_bars(finished: bool, *bars):
        """Blue while something is going on, green when all of it is done."""
        for b in bars:
            b.configure(style=f"{'Done' if finished else 'Run'}.Horizontal.TProgressbar")

    def show_progress():
        m = state["model"]
        bar_all["value"] = m.overall * 1000
        bar_step["value"] = m.step * 1000
        pct_all.configure(text=f"{m.overall * 100:.0f} %")
        pct_step.configure(text=f"{m.step * 100:.0f} %")
        if m.step_text:
            status.configure(text=m.step_text)
        metrics.configure(text=m.metrics)
        set_title("run", m.title)
        live.configure(text=m.live)
        for n in sorted(m.sets):
            r = m.sets[n]
            diff = r.get("diff")
            vals = [n, r.get("video", ""), r.get("rallies", ""), r.get("expected", ""),
                    "" if diff is None else f"{diff:+d}", r.get("score", ""), r.get("time", ""),
                    r.get("status", "")]
            tag = "run" if r.get("status") == "läuft" else "ok" if r.get("status") == "ok" else \
                "bad" if (diff not in (None, 0) or r.get("status") in ("prüfen", "fehlt im Video")) else ""
            iid = f"set{n}"
            if table.exists(iid):
                table.item(iid, values=vals, tags=(tag,))
            else:
                table.insert("", "end", iid=iid, values=vals, tags=(tag,))

    def open_log(which: int):
        path = debug_logs(v["output"].get())[which]
        if not path.exists():
            messagebox.showinfo("Debug-Log", f"{path} gibt es noch nicht (wird beim Lauf geschrieben).")
            return
        if os.name == "nt":
            os.startfile(path)  # noqa: S606
        else:
            subprocess.Popen(["xdg-open", str(path)])

    def copy_ai():
        path = debug_logs(v["output"].get())[1]
        if not path.exists():
            messagebox.showinfo("Debug-Log", f"{path} gibt es noch nicht (wird beim Lauf geschrieben).")
            return
        text = ai_summary(path)
        root.clipboard_clear()
        root.clipboard_append(text)
        log(f"KI-Zusammenfassung ({len(text) // 1024} KB) in die Zwischenablage kopiert; "
            f"die vollständige Datei mit allen Keyframes: {path}")

    def log(text: str):
        logbox.configure(state="normal")
        logbox.insert("end", text + "\n")
        logbox.see("end")
        logbox.configure(state="disabled")

    def set_running(on: bool):
        run_btn.configure(state="disabled" if on else "normal")
        check_btn.configure(state="disabled" if on else "normal")
        review_btn.configure(state="disabled" if on else "normal")
        stop_btn.configure(state="normal" if on else "disabled")

    def ask_overwrite(text: str) -> bool:
        if root.state() == "iconic":
            root.deiconify()
        root.lift()
        root.attributes("-topmost", True)                # after the review the browser is in front
        try:
            return messagebox.askyesno("Ausgabedatei überschreiben?", text, icon="warning", default="no", parent=root)
        finally:
            root.attributes("-topmost", False)

    def start(dry_run: bool):
        c = current()
        errs = validate(c)
        if errs:
            messagebox.showerror("Eingaben prüfen", "\n".join(errs))
            return
        save_settings(c)
        keep_game(c)
        there = None if dry_run else overwrite_text(c["output"])
        if there and not ask_overwrite(there):
            status.configure(text="nicht geschnitten")
            log("Nicht geschnitten: Die Ausgabedatei gibt es schon. Unter „Ausgabe“ einen anderen Namen eintragen "
                "und „Analysieren + Schneiden“ klicken.")
            return
        match_file = None
        if c["scoreboard"]:
            match_file = Path(c["output"]).with_suffix(".match.json")
            match_file.write_text(json.dumps(match_dict(c), indent=2, ensure_ascii=False), encoding="utf-8")
            log(f"Match-Datei: {match_file}")
        def done():                     # match finished: offer title, description and upload
            if dry_run or c["match_type"] in WITH_REPORT and (not state["report"] or match_box.current() < 0):
                return
            if c["scoreboard"]:
                root.after(300, youtube_window)
            else:                       # the scoreboard may still be added elsewhere, e.g. with OBS
                log("Titel, Beschreibung und Upload für YouTube: Knopf „YouTube…“ beim Spiel, auch später "
                    "und für ein anderes Video, z. B. aus OBS.")
        launch([build_command(c, match_file, dry_run, bool(there))], ProgressModel(c["scoreboard"] or c["logo"], dry_run), done)

    def launch(cmds: list[list[str]], model, after=None):
        """Run the commands one after the other; stop at the first error.
        `after` is called in the GUI thread when all of them succeeded."""
        kw = {"cwd": APP_DIR, "stdout": subprocess.PIPE, "stderr": subprocess.STDOUT}
        if os.name == "nt":
            kw["creationflags"] = 0x08000000 | 0x00000200   # no window, new process group
        else:
            kw["start_new_session"] = True
        use_ffmpeg_dir(v["ffmpeg_dir"].get())
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        state["model"] = model
        state["after"] = after
        state["cancel"] = False
        table.delete(*table.get_children())
        paint_bars(False, bar_all, bar_step)
        show_progress()
        set_running(True)
        status.configure(text="läuft …")

        def reader():
            rc = 0
            for cmd in cmds:
                if state["cancel"]:
                    rc = -1
                    break
                q.put(("line", "> " + subprocess.list2cmdline(cmd[2:])))
                try:
                    proc = subprocess.Popen(cmd, env=env, **kw)
                except OSError as e:
                    q.put(("error", f"Start fehlgeschlagen: {e}"))
                    rc = -1
                    break
                state["proc"] = proc
                buf = b""
                while True:
                    ch = proc.stdout.read(1)
                    if not ch:
                        break
                    if ch in (b"\n", b"\r"):
                        text = buf.decode("utf-8", errors="replace")
                        buf = b""
                        at = text.find(EVENT_PREFIX)     # may follow a progress text without a line end
                        if at >= 0:
                            try:
                                q.put(("event", json.loads(text[at + len(EVENT_PREFIX):])))
                            except ValueError:
                                q.put(("line", text))
                        elif text.strip():
                            q.put(("line" if ch == b"\n" else "progress", text))
                    else:
                        buf += ch
                if buf.strip():
                    q.put(("line", buf.decode("utf-8", errors="replace")))
                rc = proc.wait()
                if rc:
                    break
            q.put(("done", rc))
        threading.Thread(target=reader, daemon=True).start()

    def review_cut():
        c = current()
        errs = validate(c, before_review=True)
        if errs:
            messagebox.showerror("Eingaben prüfen", "\n".join(errs))
            return
        save_settings(c)
        keep_game(c)
        state["review"] = None
        log("Schnitt prüfen: die Seite öffnet sich im Browser, sobald alle Videos analysiert sind.")

        def done():
            if state["review"] == "cut":
                v["use_review"].set(True)
                v["reanalyze"].set(False)
                root.after(200, lambda: start(False))
        launch(review_commands(c), ProgressModel(False, True), done)

    def improve_model():
        if state["proc"]:
            return
        c = current()
        if c["detector"] and not Path(c["detector"]).is_file():
            messagebox.showerror("Modell verbessern", f"Erkennungsmodell nicht gefunden: {c['detector']}")
            return
        cmd, out = improve_command(c)

        def done():
            if out.is_file():
                v["detector"].set(str(out))
                save_settings(current())
                messagebox.showinfo("Modell verbessern", "Verbessert und jetzt eingestellt:\n"
                                    f"{out.name}\n\nWas sich geändert hat, steht im Textfeld rechts im Fenster.")
            else:
                messagebox.showinfo("Modell verbessern", "Das neue Modell ist nicht besser, das bisherige bleibt "
                                                         "eingestellt. Der Vergleich steht im Textfeld rechts im Fenster.")
        launch([cmd], ProgressModel(False, True), done)

    def learn_from_edit():
        c = current()
        errs = [e for e in validate(c) if not e.startswith("Erkennungsmodell")]
        if errs:
            messagebox.showerror("Eingaben prüfen", "\n".join(errs))
            return
        edit = filedialog.askopenfilename(
            title="Von Hand geschnittenes Video (z. B. der erste Satz) wählen",
            filetypes=[("Videos", "*.mp4 *.MP4 *.mkv *.mov *.MOV"), ("Alle", "*.*")])
        if not edit:
            return
        out = Path(c["videos"][0]).with_name("detector.json")
        if not messagebox.askokcancel(
                "Aus Handschnitt lernen",
                f"Der Handschnitt wird den Videos in der Liste zugeordnet (Labels *.truth.csv), die Videos werden "
                f"analysiert (falls nötig) und ein Erkennungsmodell gelernt:\n\n{out}\n\n"
                "Satzergebnisse aus dem Feld oben stimmen die Glättung zusätzlich auf die anderen Sätze ab. "
                "Das Modell gilt für diese Kameraposition."):
            return
        c["detector"] = ""
        save_settings(c)

        def done():
            v["detector"].set(str(out))
            log(f"Erkennungsmodell gesetzt: {out}")
        launch(learn_commands(c, edit, out), ProgressModel(False, True), done)

    def stop():
        state["cancel"] = True
        proc = state["proc"]
        if not proc or proc.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True,
                           creationflags=0x08000000)
        else:
            os.killpg(proc.pid, signal.SIGTERM)
        log("abgebrochen")
        tmp = state.pop("tempdir", None)
        if tmp:                                  # a killed process cannot tidy up; many GB
            def tidy():
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    pass
                for _ in range(20):              # Windows: ffmpeg may hold the files a little longer
                    shutil.rmtree(tmp, ignore_errors=True)
                    if not Path(tmp).exists():
                        return
                    time.sleep(0.5)
                q.put(("line", f"Zwischendateien konnten nicht gelöscht werden: {tmp}"))
            threading.Thread(target=tidy).start()

    def open_folder():
        out = v["output"].get()
        folder = Path(out).parent if out else APP_DIR
        if os.name == "nt":
            os.startfile(folder)  # noqa: S606 - opens Explorer
        else:
            subprocess.Popen(["xdg-open", str(folder)])

    def poll():
        try:
            while True:
                kind, data = q.get_nowait()
                if kind == "line":
                    log(data)
                elif kind == "progress":
                    pass        # the same information comes as events
                elif kind == "event":
                    m = state["model"]
                    if m:
                        m.handle(data)
                        if data.get("event") != "progress" or data.get("finishing") or time_ok():
                            show_progress()
                    if data.get("event") == "tempdir":
                        state["tempdir"] = data["path"]
                    if data.get("event") in ("written", "end"):
                        state.pop("tempdir", None)
                    if data.get("event") == "review":
                        state["review"] = data["action"]
                    if data.get("event") == "jerseys" and v["auto_colors"].get():
                        v["top_color"].set(data["top"])
                        v["bottom_color"].set(data["bottom"])
                    if data.get("event") == "error":
                        log("FEHLER: " + data.get("message", ""))
                    elif data.get("event") == "end" and data.get("log_human"):
                        log(f"Debug-Logs: {data['log_human']}  |  {data['log_json']}")
                elif kind == "done":
                    state["proc"] = None
                    if data == 0 and state.get("after"):
                        state["after"]()
                    state["after"] = None
                    set_running(False)
                    if state["model"]:
                        state["model"].title = ""            # also after an error or "Abbrechen"
                        show_progress()
                    if data == 0 and not state["cancel"]:
                        paint_bars(True, bar_all, bar_step)
                        for b, pct in ((bar_all, pct_all), (bar_step, pct_step)):
                            b["value"] = 1000
                            pct.configure(text="100 %")
                    status.configure(text=(state["model"] and state["model"].step_text or "fertig") if data == 0
                                     else f"beendet mit Fehler {data}")
                    log(f"--- fertig (Code {data}) ---")
                elif kind == "report":
                    show_report(data)
                elif kind == "call":
                    data()
                elif kind == "gpu":
                    for line in data["info"]:
                        log(line)
                    v["device"].set(device_label(data["device"]))
                    v["hwaccel"].set(data["hwaccel"])
                    v["encoder"].set(data["encoder"])
                elif kind == "error":
                    log(data)
                    messagebox.showerror("Fehler", data)
        except queue.Empty:
            pass
        root.after(100, poll)

    last_draw = [0.0]

    def time_ok() -> bool:
        import time
        now = time.monotonic()
        if now - last_draw[0] >= 0.25:
            last_draw[0] = now
            return True
        return False

    # ---- video preview: three frames per video
    def preview_videos():
        vids = list(videos.get(0, "end"))
        if not vids:
            messagebox.showinfo("Vorschau", "Keine Videos in der Liste.")
            return
        use_ffmpeg_dir(v["ffmpeg_dir"].get())
        sel = videos.curselection()
        pos = [sel[0] if sel else 0]
        win = tk.Toplevel(root)
        win.title("Video-Vorschau")
        win.configure(bg=colors()["bg"])
        nav = ttk.Frame(win, padding=8)
        nav.pack(fill="x")
        prev_btn = ttk.Button(nav, text="◀ Vorheriges", command=lambda: show(pos[0] - 1))
        prev_btn.pack(side="left")
        title = ttk.Label(nav, text="", font=("", 10, "bold"))
        title.pack(side="left", expand=True)
        next_btn = ttk.Button(nav, text="Nächstes ▶", command=lambda: show(pos[0] + 1))
        next_btn.pack(side="right")
        box = ttk.Frame(win, padding=(8, 0, 8, 8))
        box.pack(fill="both", expand=True)
        slots = []
        for col in range(3):
            cell = ttk.Frame(box, padding=4)
            cell.grid(row=0, column=col, sticky="n")
            ts = ttk.Label(cell, text="")
            ts.pack()
            img = ttk.Label(cell)
            img.pack(pady=4)
            slots.append((ts, img))
        win.photos = []          # keep the images alive
        gen = [0]

        def show(i: int):
            pos[0] = i
            gen[0] += 1
            g = gen[0]
            path = vids[i]
            title.configure(text=f"({i + 1}/{len(vids)})  {Path(path).name}")
            prev_btn.configure(state="normal" if i > 0 else "disabled")
            next_btn.configure(state="normal" if i + 1 < len(vids) else "disabled")
            win.photos.clear()
            for ts, img in slots:
                ts.configure(text="lade …")
                img.configure(image="")

            def work():
                try:
                    dur = video_duration(path)
                    fracs = (0.35, 0.5, 0.65)
                    with ThreadPoolExecutor(max_workers=3) as pool:
                        pngs = list(pool.map(lambda f: grab_png(path, dur * f, 380), fracs))
                    res = [(f"{fmt_eta(dur * f)} ({f:.0%})", png) for f, png in zip(fracs, pngs)]
                except Exception as e:  # noqa: BLE001
                    res = [(f"Fehler: {e}", None)] * 3

                def apply():
                    if not win.winfo_exists() or g != gen[0]:
                        return
                    for (ts, img), (text, png) in zip(slots, res):
                        ts.configure(text=text)
                        if png:
                            photo = tk.PhotoImage(data=base64.b64encode(png).decode("ascii"))
                            win.photos.append(photo)
                            img.configure(image=photo)
                q.put(("call", apply))
            threading.Thread(target=work, daemon=True).start()
        show(pos[0])

    # ---- title and description for YouTube, for matches with a report with the QTTR values of the players
    def youtube_window(only_picture: bool = False):
        if v["match_type"].get() not in WITH_REPORT:
            youtube_for(None, None, only_picture)
            return
        i = match_box.current()
        if state["report"] is not None and i >= 0:
            youtube_for(state["report"], state["matches"][i], only_picture)
            return
        # after a restart: the match of the last time, without touching the settings of the main window
        url, label = v["report_url"].get().strip(), v["game"].get().strip()
        if not url or not label:
            messagebox.showinfo("YouTube", "Bitte zuerst den Spielbericht laden und das Spiel auswählen.")
            return
        log(f"Lade Spielbericht {url}")

        def work():
            try:
                rep = report.fetch(url)
                m = next((m for m in rep.matches if m.label == label), None)
                if m is None:
                    raise ValueError(f"Spiel {label} steht nicht in diesem Bericht, bitte „Spielbericht laden“")
                q.put(("call", lambda: youtube_for(rep, m, only_picture)))
            except Exception as e:  # noqa: BLE001
                q.put(("error", f"Spielbericht konnte nicht geladen werden: {e}"))
        threading.Thread(target=work, daemon=True).start()

    def youtube_for(rep, m, only_picture: bool = False):
        """rep and m: report and match, None for matches without a report.
        only_picture: just the window for the thumbnail, e.g. for a video that is on YouTube already."""
        own = v["player_filter"].get().strip()
        win = tk.Toplevel(root)
        win.title(f"YouTube – {m.label if m else title_for(current()) or 'Spiel'}")
        win.configure(bg=colors()["bg"])
        body = ttk.Frame(win, padding=10)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        names = m.home + m.away if m else []
        have = free_qttr(current())                          # of the main window
        if m and (v["game"].get(), v["event"].get()) != (m.label, f"{rep.home_team} - {rep.away_team}".strip(" -")):
            have = {}
        values = {n: tk.StringVar(value=str(have.get(name_key(n), ""))) for n in names}
        kinds: dict = {}
        if m:
            ttk.Label(body, text="QTTR:").grid(row=0, column=0, sticky="nw")
        ratings = ttk.Frame(body)
        ratings.grid(row=0, column=1, sticky="w", padx=4)
        for r, n in enumerate(names):
            ttk.Entry(ratings, textvariable=values[n], width=6).grid(row=r, column=0, pady=1)
            ttk.Label(ratings, text=n).grid(row=r, column=1, sticky="w", padx=6)
            kinds[n] = ttk.Label(ratings, text="", style="Muted.TLabel")
            kinds[n].grid(row=r, column=2, sticky="w", padx=6)
        info = ttk.Label(body, text="QTTR-Werte werden geladen …" if m else "Titel und Beschreibung sind hier änderbar. QTTR und Datum: im Hauptfenster beim Spiel.", style="Muted.TLabel")
        info.grid(row=1, column=1, sticky="w", padx=4, pady=(2, 8))
        ttk.Label(body, text="Titel:").grid(row=2, column=0, sticky="w")
        title = tk.StringVar()
        ttk.Entry(body, textvariable=title, width=90).grid(row=2, column=1, sticky="ew", padx=4)
        count = ttk.Label(body, text="")
        count.grid(row=3, column=1, sticky="w", padx=4)
        ttk.Label(body, text="Beschreibung:").grid(row=4, column=0, sticky="nw", pady=(6, 0))
        c = colors()
        desc = tk.Text(body, height=8, width=90, font=("Consolas", 10), bg=c.get("input", "white"),
                       fg=c.get("fg", "black"), insertbackground=c.get("fg", "black"))
        desc.grid(row=4, column=1, sticky="nsew", padx=4, pady=(6, 0))
        body.rowconfigure(4, weight=1)

        def copy(text: str, btn):
            root.clipboard_clear()
            root.clipboard_append(text)
            btn.configure(text="Kopiert")
        b1 = ttk.Button(body, text="Kopieren", command=lambda: copy(title.get(), b1))
        b1.grid(row=2, column=2)
        b2 = ttk.Button(body, text="Kopieren", command=lambda: copy(desc.get("1.0", "end").strip(), b2))
        b2.grid(row=4, column=2, sticky="n", pady=(6, 0))

        def show_count(*_):
            n = len(title.get())
            count.configure(text=f"{n} von 100 Zeichen" + (" – zu lang für YouTube" if n > 100 else ""))
        title.trace_add("write", show_count)

        lines = [tk.StringVar() for _ in range(3)]           # of the thumbnail: top, middle, bottom
        proposed = ["", "", ""]

        def fill(*_):
            q_now = {n: int(x.get()) if x.get().strip().isdigit() else None for n, x in values.items()}
            texts = (f"{rep.home_team} - {rep.away_team}", "", report.video_names(m, q_now, own)[1]) if m else \
                free_thumbnail_lines(current())
            for i, text in enumerate(texts):
                if lines[i].get() == proposed[i]:            # not changed by hand
                    lines[i].set(text)
                proposed[i] = text
            t, d = report.youtube_text(rep, m, q_now, own) if m else free_youtube_text(current())
            title.set(t)
            desc.delete("1.0", "end")
            desc.insert("1.0", d)
            b1.configure(text="Kopieren")
            b2.configure(text="Kopieren")
            if not m:
                save_game_details(current())
        for x in values.values():
            x.trace_add("write", fill)
        if not m:                                            # typed in the main window while this one is open
            typed = [(v[k], v[k].trace_add("write", fill)) for k in ("played", "top_qttr", "bottom_qttr")]
            body.bind("<Destroy>", lambda e: [x.trace_remove("write", t) for x, t in typed] if e.widget is body else None)
        fill()

        def work():
            try:
                found = match_qttr(rep, names)
                err = ""
            except Exception as e:  # noqa: BLE001
                found, err = {}, f"QTTR-Werte nicht geladen: {e}"

            def apply():
                if not win.winfo_exists():
                    return
                for n, (val, kind) in found.items():
                    if val and not values[n].get():         # keep what was typed meanwhile
                        values[n].set(str(val))
                    if val and values[n].get() == str(val):
                        kinds[n].configure(text=QTTR_KINDS.get(kind, kind))
                missing = [n for n, (val, _) in found.items() if not val]
                info.configure(text=err or ("Nicht gefunden: " + ", ".join(missing) if missing else
                                            "Werte von mytischtennis.de, hier änderbar."))
                if only_picture and (err or missing):    # nobody sees the label
                    log(info.cget("text") + " Bitte im Vorschaubild von Hand ergänzen.")
            q.put(("call", apply))
        if m:
            threading.Thread(target=work, daemon=True).start()

        # upload
        up = {"stop": False, "busy": False, "link": "", "limit": 0.0}
        fu = ttk.LabelFrame(body, text="Auf YouTube hochladen (privat, veröffentlichen in YouTube Studio)", padding=6)
        fu.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        fu.columnconfigure(1, weight=1)
        file = tk.StringVar(value=v["output"].get())         # any video, e.g. one recorded with OBS

        def choose_file():
            old = Path(file.get()) if file.get() else None
            f = filedialog.askopenfilename(parent=win, title="Video zum Hochladen",
                                           initialdir=str(old.parent) if old and old.parent.is_dir() else None,
                                           filetypes=[("Videos", "*.mp4 *.mkv *.mov *.MP4 *.MKV *.MOV"), ("Alle", "*.*")])
            if f:
                file.set(f)
        ttk.Label(fu, text="Video:").grid(row=0, column=0, sticky="w")
        ttk.Entry(fu, textvariable=file).grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Button(fu, text="…", width=3, command=choose_file).grid(row=0, column=2)
        ttk.Label(fu, text="Zugangsdatei:").grid(row=1, column=0, sticky="w")
        ttk.Entry(fu, textvariable=v["youtube_client"]).grid(row=1, column=1, sticky="ew", padx=4)
        ttk.Button(fu, text="…", width=3, command=lambda: v["youtube_client"].set(filedialog.askopenfilename(
            parent=win, title="client_secret….json aus der Google Cloud Console", filetypes=[("JSON", "*.json")])
            or v["youtube_client"].get())).grid(row=1, column=2)
        picture = tk.StringVar()                             # empty: YouTube takes a frame itself
        own = list(videos.get(0, "end"))                     # saved with "Vorschaubild…" in the main window: under any name, or the suggested one
        for made in (state.get("thumbnail", {}).get(tuple(own)), thumbnail_path(file.get().strip()) if file.get().strip() else None,
                     thumbnail_path(own[0]) if own else None):
            if made and made.is_file():
                picture.set(str(made))
                break
        ttk.Label(fu, text="Vorschaubild:").grid(row=2, column=0, sticky="w")
        ttk.Entry(fu, textvariable=picture).grid(row=2, column=1, sticky="ew", padx=4)
        ttk.Button(fu, text="…", width=3, command=lambda: picture.set(filedialog.askopenfilename(
            parent=win, title="Vorschaubild", filetypes=[("Bilder", "*.jpg *.jpeg *.png")])
            or picture.get())).grid(row=2, column=2)
        ttk.Button(fu, text="Erstellen…", command=lambda: thumbnail_window(win, lines, file.get().strip(), picture)).grid(
            row=2, column=3, padx=(4, 0))
        ttk.Label(fu, text="Playlist:").grid(row=3, column=0, sticky="w")
        lists: list = []                                     # (id, title)
        no_list = "keine"
        list_box = ttk.Combobox(fu, values=[no_list], state="readonly")
        list_box.set(no_list)
        list_box.grid(row=3, column=1, sticky="ew", padx=4)
        list_btn = ttk.Button(fu, text="Laden", command=lambda: load_lists(True))
        list_btn.grid(row=3, column=2, columnspan=2, sticky="ew")

        def load_lists(asked: bool):
            """asked: with the button, then the browser may open for the permission."""
            import youtube
            if up["busy"]:
                return
            try:
                client = youtube.load_client(Path(v["youtube_client"].get()))
            except RuntimeError as e:
                if asked:
                    messagebox.showerror("Playlisten", str(e), parent=win)
                return
            if not asked and not youtube.playlists_allowed(client):
                return
            list_btn.configure(state="disabled")
            up["stop"] = False                               # of an upload cancelled before
            before = str(up_btn.cget("state"))               # disabled when already uploaded
            up_btn.configure(state="disabled")               # not two logins at the same time
            up_lbl.configure(text="Playlisten werden geladen … beim ersten Mal öffnet sich der Browser für die Erlaubnis.")

            def fetch():
                found, msg = None, ""
                try:
                    found = youtube.playlists(client, lambda: up["stop"], may_login=asked)
                    msg = f"{len(found)} Playlisten geladen."
                except youtube.Cancelled:
                    msg = "Abgebrochen."
                except Exception as e:  # noqa: BLE001
                    msg = f"Playlisten nicht geladen: {e}"

                def show():
                    list_btn.configure(state="normal")
                    up_btn.configure(state=before)
                    up_lbl.configure(text=msg)
                    if found is not None:
                        lists[:] = found
                        list_box.configure(values=[no_list, *(name for _, name in found)])
                        list_box.current(0)
                post(show)
            threading.Thread(target=fetch, daemon=True).start()
        up_btn = ttk.Button(fu, text="Hochladen", command=lambda: begin())
        up_btn.grid(row=4, column=0, pady=(6, 0))
        bar = ttk.Progressbar(fu, maximum=1000, style="Run.Horizontal.TProgressbar")
        bar.grid(row=4, column=1, columnspan=3, sticky="ew", padx=4, pady=(6, 0))
        up_lbl = ttk.Label(fu, text="Einrichtung der Zugangsdatei: siehe README, „YouTube“")
        up_lbl.grid(row=5, column=0, columnspan=4, sticky="w", pady=(4, 0))
        pic_btn = ttk.Button(fu, text="Nur Vorschaubild setzen…", command=lambda: only_thumbnail())
        pic_btn.grid(row=7, column=0, columnspan=4, sticky="w", pady=(4, 0))
        fs = ttk.Frame(fu)
        fs.grid(row=6, column=0, columnspan=4, sticky="w", pady=(4, 0))
        speed_lbl = ttk.Label(fs, text="Upload: – MB/s", width=20)
        speed_lbl.pack(side="left")
        ttk.Label(fs, text="Limit:").pack(side="left")
        ttk.Entry(fs, textvariable=v["youtube_limit"], width=7).pack(side="left", padx=4)
        limit_lbl = ttk.Label(fs)
        limit_lbl.pack(side="left")

        def new_limit(*_):
            """Counts at once, also during an upload, which reads up["limit"] in its own thread."""
            import youtube
            try:
                up["limit"] = youtube.parse_limit(v["youtube_limit"].get())
                limit_lbl.configure(text="MB/s (leer = unbegrenzt)")
            except ValueError:                               # also while typing "0,5": the last limit stays
                limit_lbl.configure(text="MB/s – ungültig, z. B. 2,5 (leer = unbegrenzt)")
        limit_trace = v["youtube_limit"].trace_add("write", new_limit)
        fs.bind("<Destroy>", lambda e: v["youtube_limit"].trace_remove("write", limit_trace) if e.widget is fs else None)
        new_limit()

        def by_hand(vid: str, image_file: Path, playlist: str = ""):
            """The Google project has no quota for thumbnails: YouTube Studio and the folder of the picture side by side."""
            import youtube
            image_file = image_file.resolve()
            webbrowser.open(youtube.studio_url(vid))
            root.clipboard_clear()
            root.clipboard_append(str(image_file))
            try:
                if sys.platform == "win32":
                    subprocess.Popen(f'explorer /select,"{image_file}"')     # one string: explorer has its own quoting
                else:
                    subprocess.Popen(["xdg-open", str(image_file.parent)])
            except OSError:
                pass                                         # the path is in the message and the clipboard
            messagebox.showinfo("Vorschaubild", "Dein Google-Projekt hat kein Kontingent für Vorschaubilder, deshalb nimmt YouTube es nur "
                                "von Hand an. YouTube Studio und der Ordner mit dem Bild sind geöffnet:\n\n"
                                "In YouTube Studio bei „Thumbnail“ auf „Datei hochladen“ klicken und dieses Bild wählen (der Pfad ist "
                                f"schon kopiert, im Dateidialog einfügen):\n{image_file}"
                                + (f"\n\nDort auch die Playlist „{playlist}“ auswählen." if playlist else "")
                                + "\n\nDanach „Speichern“.", parent=win)

        def only_thumbnail():
            """For a video that is on YouTube already, so that it need not be uploaded again."""
            import youtube
            from tkinter import simpledialog
            if up["busy"]:
                return
            image_file = Path(picture.get().strip() or "?")
            try:
                image = image_file.read_bytes()
            except OSError:
                messagebox.showinfo("Vorschaubild", "Bitte zuerst oben ein Vorschaubild erstellen oder auswählen.", parent=win)
                return
            link = simpledialog.askstring("Vorschaubild", "Link zum Video auf YouTube oder in YouTube Studio:",
                                          initialvalue=up["link"], parent=win)
            if not link:
                return
            try:
                vid = youtube.video_id(link)
                client = youtube.load_client(Path(v["youtube_client"].get()))
            except RuntimeError as e:
                messagebox.showerror("Vorschaubild", str(e), parent=win)
                return
            up["stop"] = False
            before = str(up_btn.cget("state"))               # disabled when already uploaded
            for b in (up_btn, pic_btn, list_btn):
                b.configure(state="disabled")
            up_lbl.configure(text="Vorschaubild wird gesetzt …")

            def send():
                error, no_quota = "", False
                try:
                    youtube.set_thumbnail(vid, image, client, lambda: up["stop"])
                except youtube.Cancelled:
                    return                                   # the window was closed
                except youtube.NoQuota as e:
                    error, no_quota = str(e), True
                except Exception as e:  # noqa: BLE001
                    error = str(e)
                q.put(("line", f"Vorschaubild nicht gesetzt: {error}" if error else "Vorschaubild gesetzt: " + youtube.studio_url(vid)))

                def finish():
                    for b, was in ((up_btn, before), (pic_btn, "normal"), (list_btn, "normal")):
                        b.configure(state=was)
                    up_lbl.configure(text="Vorschaubild nicht gesetzt." if error else "Vorschaubild gesetzt.")
                    if no_quota:
                        by_hand(vid, image_file)
                    elif error:
                        messagebox.showwarning("Vorschaubild", f"YouTube hat das Vorschaubild nicht angenommen.\n\n{error}", parent=win)
                    else:
                        webbrowser.open(youtube.studio_url(vid))
                post(finish)
            threading.Thread(target=send, daemon=True).start()

        file.trace_add("write", lambda *_: None if up["busy"] else up_btn.configure(state="normal"))

        def post(fn):
            q.put(("call", lambda: fn() if win.winfo_exists() else None))

        name = win.title()

        def show_title():
            """Percent and remaining time in front of the window titles, and the speed: 0 when the connection hangs."""
            if not up["busy"]:
                return
            left = up["left"]
            if left is not None:
                left = max(0, left - (time.monotonic() - up["at"]))
            text = title_text(up["part"], left, "YouTube-Upload")
            win.title(f"{text} – {name}")
            speed_lbl.configure(text=f"Upload: {up['speed'].value(time.monotonic()) / 1e6:.1f} MB/s".replace(".", ","))
            set_title("upload", text)
            root.after(1000, show_title)

        def reset_title():
            win.title(name)
            speed_lbl.configure(text="Upload: – MB/s")
            set_title("upload", "")

        def begin():
            import youtube
            if up["busy"]:
                up["stop"] = True
                up_lbl.configure(text="wird abgebrochen …")
                return
            if state["proc"]:
                messagebox.showinfo("Hochladen", "Bitte warten, bis der laufende Schnitt fertig ist.", parent=win)
                return
            path = Path(file.get().strip())
            if not path.is_file():
                messagebox.showerror("Hochladen", "Bitte das fertige Video auswählen, diese Datei gibt es nicht.",
                                     parent=win)
                return
            head, text = title.get().strip(), desc.get("1.0", "end").strip()
            if not head:
                messagebox.showerror("Hochladen", "Bitte einen Titel eintragen.", parent=win)
                return
            try:
                client = youtube.load_client(Path(v["youtube_client"].get()))
            except RuntimeError as e:
                messagebox.showerror("Hochladen", str(e), parent=win)
                return
            try:
                youtube.parse_limit(v["youtube_limit"].get())
            except ValueError as e:
                messagebox.showerror("Hochladen", str(e), parent=win)
                return
            image, image_file = None, Path(picture.get().strip())
            if picture.get().strip():
                try:
                    image = image_file.read_bytes()
                except OSError:
                    messagebox.showerror("Hochladen", "Das Vorschaubild gibt es nicht. Bitte neu erstellen oder das Feld "
                                         "leeren.", parent=win)
                    return
            target = lists[list_box.current() - 1] if list_box.current() > 0 else None
            if not messagebox.askyesno("Hochladen", f"{path.name} ({path.stat().st_size / 1e9:.1f} GB) als privates "
                                       f"Video {'mit Vorschaubild' if image else 'OHNE Vorschaubild (das Feld ist leer)'} hochladen?\n\n{head}"
                                       + (f"\n\nPlaylist: {target[1]}" if target else ""), parent=win):
                return
            save_settings(current())
            up.update(stop=False, busy=True, part=0.0, left=None, at=time.monotonic(), speed=youtube.Speed())
            up_btn.configure(text="Abbrechen")
            bar.configure(value=0)
            paint_bars(False, bar)
            up_lbl.configure(text="Verbinde … beim ersten Mal öffnet sich der Browser für die Anmeldung.")
            show_title()

            def progress(sent, total, count):
                now = time.monotonic()

                def show():
                    if up["stop"]:
                        return
                    up["speed"].add(count, now)
                    rate = up["speed"].value(now)            # not the mean of all: the limit may have changed
                    left = (total - sent) / rate if rate else None
                    up.update(part=sent / total, left=left, at=now)
                    bar.configure(value=1000 * sent / total)
                    up_lbl.configure(text=f"{sent / 1e9:.1f} von {total / 1e9:.1f} GB, noch {fmt_eta(left)}")
                post(show)

            def send():
                vid, no_picture, no_quota, no_list_entry = None, "", False, False
                try:
                    vid = youtube.upload(path, head, text, client, progress, lambda: up["stop"],
                                         limit=lambda: up["limit"])
                    msg = "Hochgeladen, privat: " + youtube.studio_url(vid)
                    if image:
                        try:
                            youtube.set_thumbnail(vid, image, client, lambda: up["stop"])
                            msg += "\nVorschaubild gesetzt"
                        except Exception as e:  # noqa: BLE001 - the video is there all the same
                            no_picture = str(e) or "abgebrochen"
                            no_quota = isinstance(e, youtube.NoQuota)
                            msg += f"\nVorschaubild nicht gesetzt: {no_picture}"
                    if target:
                        try:
                            youtube.add_to_playlist(vid, target[0], client, lambda: up["stop"])
                            msg += f"\nPlaylist: {target[1]}"
                        except Exception as e:  # noqa: BLE001
                            no_list_entry = True
                            msg += f"\nNicht in die Playlist „{target[1]}“ eingetragen: {e}"
                except youtube.Cancelled:
                    msg = "Upload abgebrochen."
                except Exception as e:  # noqa: BLE001
                    msg = f"Fehler: {e}"
                q.put(("line", msg))

                def finish():
                    up["busy"] = False
                    reset_title()
                    up_btn.configure(text="Hochladen")
                    up_lbl.configure(text=msg)
                    if vid:
                        bar.configure(value=1000)
                        paint_bars(True, bar)
                        up_btn.configure(state="disabled")          # not twice
                        up["link"] = youtube.studio_url(vid)
                        if no_quota:                                # opens YouTube Studio itself
                            by_hand(vid, image_file, target[1] if no_list_entry else "")
                            return
                        webbrowser.open(up["link"])
                        if no_picture:
                            messagebox.showwarning("Vorschaubild", "Das Video ist hochgeladen, aber YouTube hat das Vorschaubild nicht "
                                                   f"angenommen.\n\n{no_picture}\n\nNoch einmal versuchen: „Nur Vorschaubild setzen…“, "
                                                   "das Video muss nicht neu hochgeladen werden.", parent=win)
                post(finish)
            threading.Thread(target=send, daemon=True).start()

        def close():
            if up["busy"] and not messagebox.askyesno("Hochladen", "Der Upload läuft noch. Abbrechen?", parent=win):
                return
            up.update(stop=True, busy=False)
            reset_title()
            win.destroy()
        win.protocol("WM_DELETE_WINDOW", close)
        if only_picture:
            win.withdraw()
            made = thumbnail_window(root, lines, file.get().strip(), None)
            if made is None:
                win.destroy()
            else:
                made.bind("<Destroy>", lambda e: win.destroy() if e.widget is made else None, add="+")
            return
        load_lists(False)

    # ---- thumbnail for YouTube: a frame of the original videos with the names
    def thumbnail_window(parent, lines, upload: str, picture):
        """lines: variables of the three lines; upload: the video to upload; picture: gets the path of the
        saved file; None: ask where to save it. Returns the window, None when there is no video."""
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            messagebox.showerror("Vorschaubild", "Das Python-Paket pillow fehlt.", parent=parent)
            return
        import thumbnail as th
        cfg = current()
        vids = [x for x in cfg["videos"] if Path(x).is_file()]
        original = bool(vids)
        if not original and Path(upload).is_file():
            vids = [upload]
        if not vids:
            messagebox.showinfo("Vorschaubild", "Bitte zuerst die Videos des Spiels in die Liste laden.", parent=parent)
            return
        use_ffmpeg_dir(v["ffmpeg_dir"].get())
        win = tk.Toplevel(parent)
        win.title("Vorschaubild für YouTube")
        win.configure(bg=colors()["bg"])
        width = max(480, min(960, root.winfo_screenwidth() - 60, (root.winfo_screenheight() - 505) * 16 // 9))
        cell = width // th.STRIP_COLUMNS // 2 * 2
        st = {"places": [], "i": 0, "sec": 0.0, "frame": None, "cx": 0.5, "cy": 0.5, "gen": 0, "strip_gen": 0,
              "load": None, "draw": None, "photo": None, "strip": None, "first": 0.0, "areas": [], "drag": None, "new": None, "clean": None}
        form = ttk.Frame(win, padding=(8, 8, 8, 4))
        form.pack(fill="x")
        form.columnconfigure(1, weight=1)
        for r, (name, var) in enumerate(zip(("Oben:", "Mitte:", "Unten:"), lines)):
            ttk.Label(form, text=name).grid(row=r, column=0, sticky="w")
            ttk.Entry(form, textvariable=var).grid(row=r, column=1, columnspan=3, sticky="ew", padx=4, pady=1)
        ttk.Label(form, text="Ballwechsel:").grid(row=3, column=0, sticky="w")
        where = ttk.Scale(form, from_=0, to=0)
        where.grid(row=3, column=1, sticky="ew", padx=4)
        steps = ttk.Frame(form)
        steps.grid(row=3, column=2, columnspan=2, sticky="w")
        for text, by in (("◀", -1), ("▶", 1)):
            ttk.Button(steps, text=text, width=3, command=lambda by=by: go(st["i"] + by)).pack(side="left")
        for text, by in (("−0,2 s", -0.2), ("−0,02 s", -0.02), ("+0,02 s", 0.02), ("+0,2 s", 0.2)):
            ttk.Button(steps, text=text, width=8, command=lambda by=by: seek(st["sec"] + by)).pack(side="left", padx=(4, 0))
        ttk.Label(form, text="Ausschnitt:").grid(row=4, column=0, sticky="w")
        zoom = ttk.Scale(form, from_=1.0, to=3.0, value=1.0, command=lambda _x: redraw())
        zoom.grid(row=4, column=1, sticky="ew", padx=4)
        ttk.Label(form, text="Mit der Maus im Bild:").grid(row=5, column=0, sticky="w")
        mouse = ttk.Frame(form)
        mouse.grid(row=5, column=1, columnspan=3, sticky="w", padx=4)
        mode = tk.StringVar(value="move")
        ttk.Radiobutton(mouse, text="Ausschnitt verschieben (wenn vergrößert)", value="move", variable=mode).pack(side="left")
        ttk.Radiobutton(mouse, text="Bereich unkenntlich machen, z. B. Scoreboard", value="blur", variable=mode).pack(
            side="left", padx=8)
        ttk.Button(mouse, text="Letzten Bereich entfernen", command=lambda: undo_area()).pack(side="left")
        info = ttk.Label(form, text="lade …")
        info.grid(row=6, column=0, columnspan=3, sticky="w", pady=(4, 0))
        save_btn = ttk.Button(form, text="Speichern und verwenden" if picture else "Speichern unter…", command=lambda: save(), state="disabled")
        save_btn.grid(row=6, column=3, sticky="e", pady=(4, 0))
        pic = tk.Label(win, borderwidth=0, highlightthickness=0, bg=colors()["bg"])
        pic.pack(padx=8)
        strip = tk.Label(win, borderwidth=0, highlightthickness=0, bg=colors()["bg"], cursor="hand2")
        strip.pack(padx=8, pady=8)

        def post(fn):
            q.put(("call", lambda: fn() if win.winfo_exists() else None))

        def photo(img):
            buf = io.BytesIO()
            img.save(buf, "PNG", compress_level=1)
            return tk.PhotoImage(data=base64.b64encode(buf.getvalue()).decode("ascii"))

        def result():
            key = (st["frame"], list(st["areas"]))
            if st["clean"] is None or st["clean"][0] != key:     # not again for every step of the mouse
                st["clean"] = key, th.blur_areas(*key)
            img = th.crop(st["clean"][1], float(zoom.get()), st["cx"], st["cy"])
            if cfg["scoreboard"] and original:           # as in the finished video
                img = graded(img, boost_percent(cfg, "saturation"), boost_percent(cfg, "contrast"),
                             balance_percent(cfg, "warmth"), balance_percent(cfg, "tint"))
            return th.draw_text(img, *(x.get() for x in lines))

        def draw():
            st["draw"] = None
            if st["frame"] is not None:
                img = result().resize((width, width * 9 // 16))
                if st["new"]:                            # the area being drawn
                    (ax, ay), (bx, by) = st["new"]
                    ImageDraw.Draw(img).rectangle((min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)),
                                                  outline="#ffdd00", width=2)
                st["photo"] = photo(img)
                pic.configure(image=st["photo"])

        def redraw(*_):
            if st["draw"] is None:
                st["draw"] = win.after(40, draw)

        def seek(sec: float):
            """Show the frame at this second of the current video."""
            if not st["places"]:
                return
            st["sec"] = max(0.0, sec)
            st["gen"] += 1
            gen, sec, path = st["gen"], st["sec"], st["places"][st["i"]][0]
            save_btn.configure(state="disabled")         # until the frame that will be saved is shown

            def work():
                frame = None
                text = f"{Path(path).name}  {int(sec // 60)}:{sec % 60:05.2f}"
                try:
                    frame = Image.open(io.BytesIO(grab_png(path, sec, 2560))).convert("RGB")
                except Exception as e:  # noqa: BLE001
                    text = f"Fehler: {e}"

                def apply():
                    if gen != st["gen"]:
                        return
                    if not original:
                        text_now = text + "  (Originalvideos nicht gefunden, Bild aus dem fertigen Video)"
                    else:
                        text_now = text
                    info.configure(text=text_now)
                    if frame is not None:
                        st["frame"] = frame
                        save_btn.configure(state="normal")
                        redraw()
                post(apply)
            threading.Thread(target=work, daemon=True).start()

        def go(i: int):
            """Another rally: the frames around its serve to choose from, and the usual moment of the toss."""
            if not st["places"]:
                return
            st["i"] = i = min(max(0, i), len(st["places"]) - 1)
            if round(float(where.get())) != i:
                where.configure(value=i)
            path, start = st["places"][i]
            st["strip_gen"] += 1
            gen, first = st["strip_gen"], start + th.STRIP_FIRST
            st["strip"] = None
            strip.configure(image="")
            seek(start + th.SERVE)

            def work():
                try:
                    png = th.grab_strip(path, first, cell, **NO_WINDOW)
                except Exception:  # noqa: BLE001 - the frame above tells what is wrong
                    return

                def apply():
                    if gen == st["strip_gen"]:
                        st["first"] = first
                        st["strip"] = tk.PhotoImage(data=base64.b64encode(png).decode("ascii"))
                        strip.configure(image=st["strip"])
                post(apply)
            threading.Thread(target=work, daemon=True).start()

        def slide(value):
            i = round(float(value))
            if st["load"] is not None:
                win.after_cancel(st["load"])
                st["load"] = None
            if i != st["i"]:
                st["load"] = win.after(250, lambda: go(i))      # when the slider rests
        where.configure(command=slide)

        def choose(e):
            if st["strip"] is not None:
                col, row = min(e.x // cell, th.STRIP_COLUMNS - 1), min(e.y // (cell * 9 // 16), th.STRIP_ROWS - 1)
                seek(st["first"] + (row * th.STRIP_COLUMNS + col) * th.STRIP_STEP)
        strip.bind("<Button-1>", choose)

        def shown():
            return th.crop_box(*st["frame"].size, float(zoom.get()), st["cx"], st["cy"])

        def press(e):
            if st["frame"] is not None:
                st["drag"] = (e.x, e.y, shown())

        def drag(e):
            if st["drag"] is None:
                return
            x, y, (x0, y0, x1, y1) = st["drag"]
            if mode.get() == "blur":
                st["new"] = ((x, y), (e.x, e.y))
            else:                                        # the picture follows the mouse, up to its edges
                f, scale = st["frame"], (x1 - x0) / width
                w, h = x1 - x0, y1 - y0
                left = min(max(0.0, x0 - (e.x - x) * scale), f.width - w)
                upper = min(max(0.0, y0 - (e.y - y) * scale), f.height - h)
                st["cx"], st["cy"] = (left + w / 2) / f.width, (upper + h / 2) / f.height
            redraw()

        def release(_e):
            new, held = st["new"], st["drag"]
            st["new"] = st["drag"] = None
            if not new:
                return
            (ax, ay), (bx, by) = new
            if abs(ax - bx) >= 5 and abs(ay - by) >= 5:  # kept as part of the frame: it stays there with every zoom
                f, (x0, y0, x1, _) = st["frame"], held[2]
                scale = (x1 - x0) / width
                st["areas"].append(((x0 + ax * scale) / f.width, (y0 + ay * scale) / f.height,
                                    (x0 + bx * scale) / f.width, (y0 + by * scale) / f.height))
            redraw()

        def undo_area():
            if st["areas"]:
                st["areas"].pop()
                redraw()
        pic.bind("<Button-1>", press)
        pic.bind("<B1-Motion>", drag)
        pic.bind("<ButtonRelease-1>", release)

        def save():
            target = thumbnail_path(upload or vids[0])
            if picture is None:
                chosen = filedialog.asksaveasfilename(
                    parent=win, title="Vorschaubild speichern", defaultextension=".jpg", initialfile=target.name,
                    initialdir=str(target.parent) if target.parent.is_dir() else None,
                    filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")])
                if not chosen:
                    return
                target = Path(chosen)
            try:
                result().save(target, quality=92)
            except (OSError, ValueError) as e:           # ValueError: unknown extension
                messagebox.showerror("Vorschaubild", f"Nicht gespeichert: {e}", parent=win)
                return
            if picture is not None:
                picture.set(str(target))
            else:                                        # for the YouTube window, as long as it is the same match
                state["thumbnail"] = {tuple(videos.get(0, "end")): target}
            log(f"Vorschaubild: {target}")
            win.destroy()

        def find():
            places = [(x, a) for x in vids for a in (th.rally_starts(x, cfg["detector"]) if original else [])]
            if not places:                               # not analysed yet: every 10 seconds
                for x in vids:
                    try:
                        places += [(x, float(a)) for a in range(0, max(1, int(video_duration(x)) - 3), 10)]
                    except Exception:  # noqa: BLE001
                        places.append((x, 0.0))

            def apply():
                st["places"] = places
                where.configure(to=len(places) - 1)
                go(len(places) // 2)
            post(apply)
        threading.Thread(target=find, daemon=True).start()
        traces = [(x, x.trace_add("write", redraw)) for x in lines]

        def closed(e):
            if e.widget is win:
                for var, trace in traces:
                    var.trace_remove("write", trace)
        win.bind("<Destroy>", closed)
        return win

    # ---- speed of the graphics card: decoding, encoders, scoreboard
    def speed_window():
        import speedtest
        vids = list(videos.get(0, "end"))
        if not vids:
            messagebox.showinfo("Geschwindigkeit testen", "Bitte zuerst ein Video in die Liste aufnehmen.")
            return
        use_ffmpeg_dir(v["ffmpeg_dir"].get())
        sel = videos.curselection()
        path = Path(vids[sel[0] if sel else 0])
        c = current()
        folder = Path(c["output"]).parent if c["output"] and Path(c["output"]).parent.is_dir() else path.parent
        win = tk.Toplevel(root)
        win.title(f"Geschwindigkeit testen – {path.name}")
        win.configure(bg=colors()["bg"])
        st = {"procs": [], "stop": False, "running": False, "text": ""}
        body = ttk.Frame(win, padding=10)
        body.pack(fill="both", expand=True)
        last = speedtest.last_burn(debug_logs(c["output"])[1]) if c["output"] else "keine Ausgabedatei gewählt"
        ttk.Label(body, text=f"Letztes Einbrennen: {last}", wraplength=820, justify="left").pack(anchor="w")
        ttk.Label(body, text="Der Test kodiert 15 Sekunden aus der Mitte des Videos auf verschiedene Arten "
                             "(etwa 1 bis 2 Minuten) und löscht die Testdateien wieder.",
                  style="Muted.TLabel").pack(anchor="w", pady=(4, 6))
        cols = {"test": ("Test", 330), "speed": ("Echtzeit", 80), "fps": ("Bilder/s", 80),
                "enc": ("Encoder", 80), "dec": ("Decoder", 80), "gpu": ("Grafik", 80), "clock": ("Takt MHz", 90)}
        grid = ttk.Treeview(body, columns=list(cols), show="headings", height=7, selectmode="none")
        for k, (name, w) in cols.items():
            grid.heading(k, text=name)
            grid.column(k, width=w, anchor="w" if k == "test" else "center", stretch=k == "test")
        for tag in ("bad", "run"):
            grid.tag_configure(tag, foreground=colors()[tag])
        grid.pack(fill="both", expand=True)
        result = ttk.Label(body, text="", wraplength=820, justify="left")
        result.pack(anchor="w", pady=8)
        row = ttk.Frame(body)
        row.pack(fill="x")

        def copy():
            root.clipboard_clear()
            root.clipboard_append(st["text"])
            copy_btn.configure(text="Kopiert")
        start_btn = ttk.Button(row, text="Test starten", command=lambda: begin())
        start_btn.pack(side="left")
        copy_btn = ttk.Button(row, text="Ergebnis kopieren", command=copy, state="disabled")
        copy_btn.pack(side="left", padx=6)

        def post(fn):               # from the test thread into the window
            q.put(("call", lambda: fn() if win.winfo_exists() else None))

        def show_case(case):
            post(lambda: grid.insert("", "end", iid=case["key"], values=[case["label"], "läuft …"], tags=("run",)))

        def show_row(case, r, fps):
            def pct(k):
                return f"{r[k]} %" if k in r else "–"
            vals = [case["label"], "Fehler"] if "error" in r else [
                case["label"], f"{r['speed']:.2f}×", f"{r['speed'] * fps:.0f}", pct("encoder"), pct("decoder"),
                pct("gpu"), r.get("clock", "–")]
            post(lambda: grid.item(case["key"], values=vals, tags=("bad",) if "error" in r else ()))

        def begin():
            if state["proc"]:
                messagebox.showinfo("Geschwindigkeit testen", "Es läuft gerade ein Vorgang. Der Test wäre dann "
                                    "falsch, bitte danach starten.", parent=win)
                return
            st.update(running=True, text="")
            grid.delete(*grid.get_children())
            result.configure(text="")
            start_btn.configure(state="disabled")
            copy_btn.configure(state="disabled", text="Ergebnis kopieren")

            def work():
                try:
                    fps = speedtest.video_info(path)["fps"]
                    res = speedtest.run(path, c["encoder"], board_ratio, c["scoreboard_pos"], folder,
                                        on_case=show_case, on_row=lambda k, r: show_row(k, r, fps),
                                        procs=st["procs"], cancelled=lambda: st["stop"])
                    if st["stop"]:
                        return
                    text = speedtest.report(res)
                    lines = [f"• {x}" for x in res["verdict"]]
                    lines += [f"Fehler bei {r['label']}: {r['error']}" for r in res["rows"].values() if "error" in r]
                except Exception as e:  # noqa: BLE001
                    text, lines = f"Test fehlgeschlagen: {e}", [f"Test fehlgeschlagen: {e}"]

                def finish():
                    st.update(running=False, text=text)
                    result.configure(text="\n".join(lines))
                    start_btn.configure(state="normal", text="Noch einmal")
                    copy_btn.configure(state="normal")
                    log(text)
                post(finish)
            threading.Thread(target=work, daemon=True).start()

        def closed(e):
            if e.widget is win:
                st["stop"] = True
                for p in st["procs"]:
                    if p.poll() is None:
                        p.kill()
        board_ratio = board_percent() / 100
        win.bind("<Destroy>", closed)

    # ---- scoreboard on a frame of the video: size, corner, jersey colours
    def preview_board():
        try:
            from PIL import Image
        except ImportError:
            messagebox.showerror("Scoreboard-Vorschau", "Das Python-Paket pillow fehlt.")
            return
        vids = list(videos.get(0, "end"))
        if not vids:
            messagebox.showinfo("Scoreboard-Vorschau", "Keine Videos in der Liste.")
            return
        use_ffmpeg_dir(v["ffmpeg_dir"].get())
        sel = videos.curselection()
        path = vids[sel[0] if sel else 0]
        width = min(1100, root.winfo_screenwidth() - 80) // 2 * 2
        win = tk.Toplevel(root)
        win.title(f"Scoreboard-Vorschau – {Path(path).name}")
        win.configure(bg=colors()["bg"])
        st = {"frame": None, "photo": None, "dur": None, "gen": 0, "draw": None, "load": None}

        bar = ttk.Frame(win, padding=8)
        bar.pack(fill="x")
        ttk.Label(bar, text="Größe:").grid(row=0, column=0, sticky="w")
        size = ttk.Scale(bar, from_=10, to=60, length=300, value=board_percent())
        size.grid(row=0, column=1, padx=4)
        pct = ttk.Label(bar, width=22, text=f"{board_percent()} % der Videobreite")
        pct.grid(row=0, column=2, sticky="w")
        ttk.Label(bar, text="Ecke:").grid(row=0, column=3, padx=(12, 4))
        place = ttk.Combobox(bar, values=list(CORNERS.values()), width=12, state="readonly")
        place.grid(row=0, column=4)
        place.set(CORNERS.get(v["scoreboard_pos"].get(), CORNERS["tl"]))
        ttk.Label(bar, text="Stelle im Video:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        where = ttk.Scale(bar, from_=0, to=99, length=300, value=50)
        where.grid(row=1, column=1, padx=4, pady=(6, 0))
        at = ttk.Label(bar, text="lade …")
        at.grid(row=1, column=2, columnspan=3, sticky="w", pady=(6, 0))

        def logo_percent() -> int:
            try:
                return min(40, max(5, round(float(v["logo_height"].get()) * 100)))
            except ValueError:
                return 15

        def resize_logo(value):
            p = round(float(value))
            logo_pct.configure(text=f"{p} % der Videohöhe")
            if p != logo_percent():
                v["logo_height"].set(f"{p / 100:.2f}")
        ttk.Checkbutton(bar, text="Logo:", variable=v["logo"]).grid(row=2, column=0, sticky="w", pady=(6, 0))
        ttk.Scale(bar, from_=5, to=40, length=300, value=logo_percent(), command=resize_logo).grid(
            row=2, column=1, padx=4, pady=(6, 0))
        logo_pct = ttk.Label(bar, text=f"{logo_percent()} % der Videohöhe")
        logo_pct.grid(row=2, column=2, sticky="w", pady=(6, 0))
        ttk.Label(bar, text="Ecke:").grid(row=2, column=3, padx=(12, 4), pady=(6, 0))
        logo_place = ttk.Combobox(bar, values=list(CORNERS.values()), width=12, state="readonly")
        logo_place.grid(row=2, column=4, pady=(6, 0))
        logo_place.set(CORNERS.get(v["logo_pos"].get(), CORNERS["br"]))

        def move_logo(_e=None):
            v["logo_pos"].set(list(CORNERS)[logo_place.current()])
            logo_place.selection_clear()
        logo_place.bind("<<ComboboxSelected>>", move_logo)

        boosts = []
        for row, (key, name) in enumerate((("saturation", "Farbe:"), ("contrast", "Kontrast:")), 3):
            def change(value, key=key):
                p = round(float(value))
                if p != boost_percent(current(), key):
                    v[key].set(str(p))
            ttk.Label(bar, text=name).grid(row=row, column=0, sticky="w", pady=(6, 0))
            slider = ttk.Scale(bar, from_=0, to=60, length=300, value=boost_percent(current(), key), command=change)
            slider.grid(row=row, column=1, padx=4, pady=(6, 0))
            text = ttk.Label(bar)
            text.grid(row=row, column=2, columnspan=3, sticky="w", pady=(6, 0))
            boosts.append((key, slider, text))

        for row, (key, name) in enumerate((("warmth", "Wärme:"), ("tint", "Tönung:")), 5):
            def shift(value, key=key):
                p = round(float(value))
                if p != balance_percent(current(), key):
                    v[key].set(str(p))
            ttk.Label(bar, text=name).grid(row=row, column=0, sticky="w", pady=(6, 0))
            slider = ttk.Scale(bar, from_=-MAX_BALANCE, to=MAX_BALANCE, length=300,
                               value=balance_percent(current(), key), command=shift)
            slider.grid(row=row, column=1, padx=4, pady=(6, 0))
            text = ttk.Label(bar)
            text.grid(row=row, column=2, sticky="w", pady=(6, 0))
            boosts.append((key, slider, text))

        def no_balance():
            v["warmth"].set("0")
            v["tint"].set("0")
        ttk.Button(bar, text="Weißabgleich zurücksetzen", command=no_balance).grid(
            row=5, column=3, columnspan=2, sticky="w", padx=(12, 0), pady=(6, 0))
        words = {"warmth": ("kälter", "wärmer"), "tint": ("grüner", "weniger grün")}

        def show_boosts(*_):                        # only with the scoreboard: else the video is not encoded again
            on = v["scoreboard"].get()
            for key, slider, text in boosts:
                slider.state(["!disabled" if on else "disabled"])
                p = (balance_percent if key in words else boost_percent)(current(), key)
                if round(float(slider.get())) != p:         # white was clicked, or reset
                    slider.configure(value=p)
                says = f"{words[key][p > 0]} {abs(p)} %" if key in words else f"+{p} %"
                text.configure(text=(says if p else "wie aufgenommen") if on else "nur mit „Scoreboard einbrennen“")
        show_boosts()

        pick = ttk.Frame(win, padding=(8, 0, 8, 8))
        pick.pack(fill="x")
        ttk.Label(pick, text="Trikotfarbe: ins Trikot klicken für").pack(side="left")
        pipette = tk.StringVar(value="top_color")
        for key, name in (("top_color", v["top"].get().strip() or "Spieler oben"),
                          ("bottom_color", v["bottom"].get().strip() or "Spieler unten")):
            ttk.Radiobutton(pick, text=name, value=key, variable=pipette).pack(side="left", padx=(8, 2))
        ttk.Label(pick, text="(von Hand ändern: Farbfeld „Trikot“ im Hauptfenster)").pack(side="left", padx=8)
        ttk.Radiobutton(pick, text="Weißabgleich: etwas Weißes oder Graues anklicken", value="white",
                        variable=pipette).pack(side="left", padx=(16, 2))
        pick_lbl = ttk.Label(pick, text="")
        pick_lbl.pack(side="left", padx=8)
        pic = tk.Label(win, borderwidth=0, highlightthickness=0, bg=colors()["bg"])
        pic.pack(padx=8, pady=(0, 8))

        def draw():
            st["draw"] = None
            if st["frame"] is None:
                return
            buf = io.BytesIO()
            board_preview(st["frame"], current(), board_percent()).save(buf, "PNG", compress_level=1)
            st["photo"] = tk.PhotoImage(data=base64.b64encode(buf.getvalue()).decode("ascii"))
            pic.configure(image=st["photo"])

        def redraw(*_):
            if st["draw"] is None:                  # several changes at once: draw once
                st["draw"] = win.after(40, draw)

        def resize(value):
            p = round(float(value))
            pct.configure(text=f"{p} % der Videobreite")
            if p != board_percent():
                v["scoreboard_width"].set(f"{p / 100:.2f}")
        size.configure(command=resize)

        def move(_e=None):
            v["scoreboard_pos"].set(list(CORNERS)[place.current()])
            corner.set(place.get())
            place.selection_clear()
        place.bind("<<ComboboxSelected>>", move)

        def load():
            st["load"] = None
            st["gen"] += 1
            gen, frac = st["gen"], float(where.get()) / 100
            at.configure(text="lade …")

            def work():
                frame = None
                try:
                    if st["dur"] is None:
                        st["dur"] = video_duration(path)
                    sec = st["dur"] * frac
                    frame = Image.open(io.BytesIO(grab_png(path, sec, width))).convert("RGB")
                    text = f"{int(sec // 60)}:{int(sec % 60):02d} ({frac:.0%})"
                except Exception as e:  # noqa: BLE001
                    text = f"Fehler: {e}"

                def apply():
                    if not win.winfo_exists() or gen != st["gen"]:
                        return
                    at.configure(text=text)
                    if frame is not None:
                        st["frame"] = frame
                        redraw()
                q.put(("call", apply))
            threading.Thread(target=work, daemon=True).start()

        def seek(_value):
            if st["load"] is not None:
                win.after_cancel(st["load"])
            st["load"] = win.after(250, load)       # when the slider rests
        where.configure(command=seek)

        def pick_color(e):
            f = st["frame"]
            if f is None or not (0 <= e.x < f.width and 0 <= e.y < f.height):
                return
            box = (max(0, e.x - 4), max(0, e.y - 4), min(f.width, e.x + 5), min(f.height, e.y + 5))
            pixels = [f.getpixel((x, y)) for x in range(box[0], box[2]) for y in range(box[1], box[3])]
            if pipette.get() == "white":
                found = balance_from(pixels) if v["scoreboard"].get() else None
                pick_lbl.configure(text="" if found else "nur mit „Scoreboard einbrennen“" if not v["scoreboard"].get()
                                   else "zu dunkel, zu hell oder zu bunt, bitte andere Stelle")
                if found:
                    v["warmth"].set(str(found[0]))
                    v["tint"].set(str(found[1]))
                return
            v["auto_colors"].set(False)          # chosen by hand: this counts
            v[pipette.get()].set(main_color(pixels))
        pic.bind("<Button-1>", pick_color)

        watched = [(v[k], v[k].trace_add("write", redraw)) for k in
                   ("scoreboard_width", "scoreboard_pos", "top_color", "bottom_color", "top", "bottom",
                    "event", "game", "first_server", "scoreboard", "logo", "logo_file", "logo_height", "logo_pos",
                    "saturation", "contrast", "warmth", "tint")]
        watched += [(v[k], v[k].trace_add("write", show_boosts)) for k in
                    ("scoreboard", "saturation", "contrast", "warmth", "tint")]

        def closed(e):
            if e.widget is win:
                for var, trace in watched:
                    var.trace_remove("write", trace)
        win.bind("<Destroy>", closed)
        load()

    # ---- zones (and the detector's zones) with the pose model on one frame
    def preview_zones():
        vids = list(videos.get(0, "end"))
        if not vids:
            messagebox.showinfo("Zonen zeigen", "Bitte zuerst ein Video hinzufügen.")
            return
        sel = videos.curselection()
        vid = vids[sel[0] if sel else 0]
        use_ffmpeg_dir(v["ffmpeg_dir"].get())
        out = Path(tempfile.gettempdir()) / "ttcut_zones_preview.png"
        cmd = [sys.executable, str(APP_DIR / "ttcut.py"), "preview", vid, "--zones", v["zones"].get(),
               "--model", "yolov8n-pose.pt", "-o", str(out)]
        detector = v["detector"].get().strip()
        if detector:
            cmd += ["--detector", detector]
        log(f"Zonen-Vorschau für {Path(vid).name} (Mitte des Videos, mit Posen) …")

        def work():
            r = subprocess.run(cmd, cwd=APP_DIR, capture_output=True, text=True, **NO_WINDOW)
            if r.returncode or not out.is_file():
                q.put(("line", f"Zonen-Vorschau fehlgeschlagen (Code {r.returncode}): {(r.stderr or r.stdout).strip()}"))
                return

            def show():
                win = tk.Toplevel(root)
                win.title(f"Zonen – {Path(vid).name}" + (f" – {Path(detector).name}" if detector else ""))
                win.configure(bg=colors()["bg"])
                win.photo = tk.PhotoImage(file=str(out))
                ttk.Label(win, image=win.photo).pack(padx=6, pady=6)
                ttk.Label(win, text="Bild aus der Videomitte. Fußpunkt rot = Bereitschaftsstellung (Knie gebeugt), Zahl = "
                                    "Kniewinkel, Kopfzeile = Urteil der Regel. Mit Modell: dessen Zonen", foreground="gray").pack(pady=(0, 6))
            q.put(("call", show))
        threading.Thread(target=work, daemon=True).start()

    # ---- league browser: all played games of the league or of the Sommer Team Cup, searchable
    def league_browser():
        cup_wanted = v["match_type"].get() == "stc"
        association, year = v["stc_association"].get(), int(cup_year.get())
        win = tk.Toplevel(root)
        win.title(f"Runde durchsuchen – {report.STC_NAME} {year}, {report.STC_ASSOCIATIONS[association]}" if cup_wanted else
                  "Runde durchsuchen – click-tt Spielplan")
        win.geometry("1000x600")
        win.configure(bg=colors()["bg"])
        top = ttk.Frame(win, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Suche (Verein, Spieler, Datum):").pack(side="left")
        needle = tk.StringVar(value="")
        entry = ttk.Entry(top, textvariable=needle, width=30)
        entry.pack(side="left", padx=6, fill="x", expand=True)
        info = ttk.Label(top, text="lade …")
        info.pack(side="left", padx=8)
        refresh = ttk.Button(top, text="Aktualisieren", command=lambda: load(True))
        refresh.pack(side="right")
        line = ttk.Frame(win, padding=(8, 0, 8, 8))
        line.pack(fill="x")
        ttk.Label(line, text="Spieler suchen:" if cup_wanted else "Spieler hervorheben:").pack(side="left")
        player = tk.StringVar(value=v["player_filter"].get())
        player_entry = ttk.Entry(line, textvariable=player, width=26)
        player_entry.pack(side="left", padx=6)
        if cup_wanted:                           # only the groups of this player are loaded
            ttk.Button(line, text="Suchen", command=lambda: load(False)).pack(side="left", padx=(0, 8))
            player_entry.bind("<Return>", lambda _e: load(False))
        only = tk.BooleanVar(value=False)
        ttk.Checkbutton(line, text="nur diese Spiele zeigen", variable=only, command=lambda: render()).pack(side="left")
        ttk.Button(line, text="Nächstes Spiel ▼", command=lambda: next_hit()).pack(side="left", padx=8)
        found = ttk.Label(line, text="")
        found.pack(side="left")
        cols = (("date", "Datum", 110), ("match", "Begegnung", 270), ("game", "Spiel", 60),
                ("pair", "Spieler", 330), ("result", "Sätze", 50), ("sets", "Satzergebnisse", 170))
        tree = ttk.Treeview(win, columns=[c[0] for c in cols], show="headings", selectmode="browse")
        for key, label, w in cols:
            tree.heading(key, text=label)
            tree.column(key, width=w, stretch=key in ("match", "pair"))
        dark = v["dark_mode"].get()
        tree.tag_configure("mine", background="#5c4a12" if dark else "#ffe58a", foreground="#ffffff" if dark else "#000000")
        tree.pack(fill="both", expand=True, padx=8)
        bot = ttk.Frame(win, padding=8)
        bot.pack(fill="x")
        ttk.Label(bot, text="Doppelklick oder „Übernehmen“ lädt den Spielbericht und wählt das Spiel.",
                  foreground="gray").pack(side="left")
        ttk.Button(bot, text="Übernehmen", command=lambda: pick()).pack(side="right")
        rows: dict[str, tuple[str, str]] = {}
        data: list[dict] = []
        hits: list[str] = []

        def next_hit():
            """Select the next (older) game of the player, after the last one the newest."""
            if hits:
                sel = tree.selection()
                i = hits.index(sel[0]) + 1 if sel and sel[0] in hits else 0
                tree.selection_set(hits[i % len(hits)])
                tree.see(hits[i % len(hits)])

        def new_player(*_):
            v["player_filter"].set(player.get().strip())       # the same name as in the main window, saved
            render()

        def render(*_):
            name = player.get()
            words = needle.get().casefold().split()
            tree.delete(*tree.get_children())
            rows.clear()
            hits.clear()
            for m in reversed(data):         # newest first
                team = f"{m['home']} – {m['away']}  {m['score']}"
                for g in m.get("games") or [{"label": "", "pair": "(keine Einzelergebnisse im Spielbericht)", "result": "",
                                             "sets": ""}]:
                    hay = f"{m['date']} {team} {g['label']} {g['pair']}".casefold()
                    mine = plays_in(g["pair"], name)
                    if all(w in hay for w in words) and (mine or not (only.get() and name.strip())):
                        iid = tree.insert("", "end", values=(m["date"], team, g["label"], g["pair"],
                                                             g["result"], g["sets"]), tags=("mine",) if mine else ())
                        rows[iid] = (m["url"], g["label"])
                        if mine:
                            hits.append(iid)
            found.configure(text=f"{len(hits)} Spiele" if name.strip() else "")
            if hits:
                tree.see(hits[0])

        def load(force: bool):
            name = player.get().strip()
            if cup_wanted and len(name) < 3:
                info.configure(text="Bitte den Namen des Spielers eintragen")
                player_entry.focus_set()
                return
            if str(refresh.cget("state")) == "disabled":
                return                           # still loading
            refresh.configure(state="disabled")
            info.configure(text="suche die Gruppen des Spielers …" if cup_wanted else "lade Spielplan und Spielberichte …")
            url = v["league_url"].get().strip() or DEFAULT_LEAGUE_URL

            def work():
                try:
                    ms, ts, note = stc_matches(association, year, name, force) if cup_wanted else league_matches(url, force)
                    err = None
                except Exception as e:  # noqa: BLE001
                    ms, ts, note, err = [], 0.0, "", e

                def done():
                    if not win.winfo_exists():
                        return
                    refresh.configure(state="normal")
                    if err:
                        info.configure(text=f"Fehler: {err}")
                        return
                    data[:] = ms
                    age = int((time.time() - ts) / 60)
                    info.configure(text=f"{len(ms)} Begegnungen, Stand "
                                        f"{'gerade eben' if age < 1 else f'vor {age} min' if age < 60 else f'vor {age // 60} h'}")
                    if note or not ms:
                        log("Runde durchsuchen: " + (note or "nichts gefunden"))
                        info.configure(text=note or f"„{name}“ steht in keiner Mannschaft dieses Verbands" if cup_wanted else
                                       note or "keine gespielten Begegnungen")
                    render()
                q.put(("call", done))
            threading.Thread(target=work, daemon=True).start()

        def pick(_e=None):
            sel = tree.selection()
            if not sel or sel[0] not in rows:
                return
            url, label = rows[sel[0]]
            win.destroy()
            v["match_type"].set("stc" if cup_wanted else "league")
            show_type()
            v["report_url"].set(url)
            state["pick"] = label or None
            load_report()

        needle.trace_add("write", render)
        player.trace_add("write", new_player)
        tree.bind("<Double-Button-1>", pick)
        entry.focus_set()
        load(False)

    # ---- missing Python packages
    def check_packages():
        missing = missing_packages()
        if missing:
            req_lbl.configure(text=f"Fehlende Python-Pakete: {', '.join(missing)}")
            req_banner.pack(side="top", fill="x", before=paned)
            log(f"WARNUNG: fehlende Python-Pakete: {', '.join(missing)} (pip install -r requirements.txt)")
        else:
            req_banner.pack_forget()
        return missing

    def install_packages():
        if not messagebox.askokcancel(
                "Pakete installieren",
                f"pip install -r requirements.txt in\n{sys.executable}\n\nFür die NVIDIA-GPU braucht torch die "
                "CUDA-Version (siehe README, Abschnitt GPU); pip installiert sonst die CPU-Version."):
            return

        def done():
            importlib.invalidate_caches()
            if not check_packages():
                log("Alle Pakete installiert.")
        launch([[sys.executable, "-m", "pip", "install", "-r", str(APP_DIR / "requirements.txt")]],
               ProgressModel(False, True), done)

    # ---- light / dark theme
    style = ttk.Style(root)
    light_theme = style.theme_use()
    light_tk = {w: {k: w.cget(k) for k in ("bg", "fg", "selectbackground", "selectforeground",
                                           "highlightbackground", "highlightcolor")}
                for w in (videos, points, logbox)}
    for w in (points, logbox):
        light_tk[w]["insertbackground"] = w.cget("insertbackground")
    light_root_bg = root.cget("bg")

    def colors() -> dict:
        if v["dark_mode"].get():
            return {"bg": "#1e1e1e", "surface": "#252526", "input": "#2d2d30", "fg": "#e0e0e0",
                    "muted": "#a0a0a0", "border": "#3c3c3c", "accent": "#0e639c",
                    "bad": "#f48771", "ok": "#89d185", "run": "#6cb6ff"}
        return {"bg": light_root_bg, "muted": "gray25", "bad": "#b00000", "ok": "#006000", "run": "#0050a0"}

    def apply_theme():
        c = colors()
        if v["dark_mode"].get():
            style.theme_use("clam")
            bg, surface, inp, fg, border, accent = (c[k] for k in ("bg", "surface", "input", "fg", "border",
                                                                    "accent"))
            style.configure(".", background=bg, foreground=fg, bordercolor=border, darkcolor=bg,
                            lightcolor=surface, troughcolor=surface, fieldbackground=inp,
                            selectbackground=accent, selectforeground="#ffffff", insertcolor=fg)
            style.configure("TButton", background=surface)
            style.map("TButton", background=[("disabled", bg), ("pressed", accent), ("active", "#3e3e42")],
                      foreground=[("disabled", "#6e6e6e")])
            for w in ("TCheckbutton", "TRadiobutton"):
                style.configure(w, indicatorbackground=inp, indicatorforeground=fg)
                style.map(w, background=[("active", bg)])
            style.map("TCombobox", fieldbackground=[("readonly", inp)], foreground=[("readonly", fg)],
                      selectbackground=[("readonly", inp)])
            style.configure("Treeview", background=inp, fieldbackground=inp, foreground=fg)
            style.configure("Treeview.Heading", background=surface, foreground=fg)
            style.map("Treeview", background=[("selected", accent)], foreground=[("selected", "#ffffff")])
            for w in (videos, points, logbox):
                w.configure(bg=inp, fg=fg, selectbackground=accent, selectforeground="#ffffff",
                            highlightbackground=border, highlightcolor=accent)
            for w in (points, logbox):
                w.configure(insertbackground=fg)
            root.configure(bg=bg)
            form.configure(bg=bg)
            dark_btn.configure(text="☀ Hell")
            req_lbl.configure(foreground="#ff8080")
        else:
            style.theme_use(light_theme)
            for w, opts in light_tk.items():
                w.configure(**opts)
            root.configure(bg=light_root_bg)
            form.configure(bg=light_root_bg)
            dark_btn.configure(text="🌙 Dunkel" if _ICONS else "Dunkel")
            req_lbl.configure(foreground="#c00000")
        # The bars of Windows are always green and ignore colours: use those of "clam" in every theme.
        # Elements and layouts belong to the theme, so they are made once for each.
        if "ttcut.pbar" not in style.element_names():
            style.element_create("ttcut.trough", "from", "clam", "Horizontal.Progressbar.trough")
            style.element_create("ttcut.pbar", "from", "clam", "Horizontal.Progressbar.pbar")
        for kind, color in (("Run", c.get("accent", "#1a73c8")), ("Done", "#2ea043")):
            name = f"{kind}.Horizontal.TProgressbar"
            style.layout(name, [("ttcut.trough", {"sticky": "nswe", "children": [
                ("ttcut.pbar", {"side": "left", "sticky": "ns"})]})])
            style.configure(name, background=color, lightcolor=color, darkcolor=color, thickness=18,
                            troughcolor=c.get("surface", "#e6e6e6"), bordercolor=c.get("border", "#bcbcbc"))
        # drop-down lists of comboboxes (created when first opened; already opened ones keep their colours)
        root.option_add("*TCombobox*Listbox.background", c.get("input", "white"))
        root.option_add("*TCombobox*Listbox.foreground", c.get("fg", "black"))
        style.configure("Muted.TLabel", foreground=c["muted"])
        for tag in ("bad", "ok", "run"):
            table.tag_configure(tag, foreground=c[tag])

    def toggle_dark():
        v["dark_mode"].set(not v["dark_mode"].get())
        apply_theme()
        save_settings(current())

    def on_close():
        save_settings(current())
        if state["proc"] and state["proc"].poll() is None:
            if not messagebox.askyesno("Beenden", "Es läuft noch ein Vorgang. Abbrechen und beenden?"):
                return
            stop()
        root.destroy()

    apply_theme()
    show_type()
    check_packages()

    # as high as the settings need, but never larger than the screen without the taskbar
    root.update_idletasks()
    x, y, w, h = work_area(root.winfo_screenwidth(), root.winfo_screenheight())
    need = root.winfo_reqheight() - form.winfo_reqheight() + left.winfo_reqheight()
    width, height = min(max(1200, root.winfo_reqwidth()), w - 16), min(max(700, need), h - 40)   # 40: title bar
    root.geometry(f"{width}x{height}+{x + (w - width) // 2 - 8}+{y + max(0, (h - 40 - height) // 2)}")
    root.protocol("WM_DELETE_WINDOW", on_close)
    root.after(100, poll)
    propose_date()
    if not SETTINGS.exists():
        gpu_detect()
    root.mainloop()


if __name__ == "__main__":
    main()
