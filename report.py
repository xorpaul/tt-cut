#!/usr/bin/env python3
"""Read a click-tt match report (Spielbericht) from mytischtennis.de.

    python report.py <URL>              list all matches with set scores
    python report.py <URL> --player "Andreas Paul"

Only the standard library is used, so the GUI can load reports without
extra packages. Proxies from http(s)_proxy are honoured by urllib.
"""
from __future__ import annotations

import argparse
import html as html_mod
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path


@dataclass
class MatchResult:
    label: str                       # "D2-D1", "3-4", ...
    home: list[str]                  # one name, or two for doubles
    away: list[str]
    sets: list[tuple[int, int]]      # (home, away) points per set

    @property
    def doubles(self) -> bool:
        return len(self.home) > 1 or self.label.upper().startswith("D")

    def sets_won(self) -> tuple[int, int]:
        return (sum(h > a for h, a in self.sets), sum(a > h for h, a in self.sets))

    def describe(self) -> str:
        h, a = self.sets_won()
        scores = ", ".join(f"{x}:{y}" for x, y in self.sets)
        return f"{self.label}: {' / '.join(self.home)} - {' / '.join(self.away)}  {h}:{a}  ({scores})"


@dataclass
class Report:
    url: str
    home_team: str = ""
    away_team: str = ""
    date: str = ""
    league: str = ""
    season: str = ""                 # "Bezirk Mittelbaden 2026/27 - Erwachsene Bezirksoberliga"
    matches: list[MatchResult] = field(default_factory=list)
    profiles: dict[str, str] = field(default_factory=dict)      # player -> address of the player page

    def for_player(self, name: str) -> list[MatchResult]:
        words = name.casefold().replace(",", " ").split()       # any order: "Paul, Andreas"
        return [m for m in self.matches if any(all(w in p.casefold() for w in words) for p in m.home + m.away)]


class _TableParser(HTMLParser):
    """Collects the cells of the first <table>; a cell keeps its text and,
    separately, the texts of its links (player names)."""

    def __init__(self):
        super().__init__()
        self.depth = 0
        self.done = False
        self.rows: list[list[dict]] = []
        self.cell: dict | None = None
        self.in_a = False
        self.hrefs: list[tuple[dict, int, str]] = []     # cell, index of the link, address

    def handle_starttag(self, tag, attrs):
        if self.done:
            return
        if tag == "table":
            self.depth += 1
        elif self.depth and tag == "tr":
            self.rows.append([])
        elif self.depth and tag in ("td", "th"):
            self.cell = {"text": "", "links": []}
        elif self.cell is not None and tag == "a":
            self.in_a = True
            self.cell["links"].append("")
            self.hrefs.append((self.cell, len(self.cell["links"]) - 1, dict(attrs).get("href") or ""))

    def handle_endtag(self, tag):
        if self.done:
            return
        if tag == "table" and self.depth:
            self.depth -= 1
            self.done = self.depth == 0
        elif tag in ("td", "th") and self.cell is not None:
            self.rows[-1].append(self.cell)
            self.cell = None
        elif tag == "a":
            self.in_a = False

    def handle_data(self, data):
        if self.cell is not None:
            self.cell["text"] += data
            if self.in_a:
                self.cell["links"][-1] += data


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _teams_from_url(url: str) -> tuple[str, str]:
    slug = urllib.parse.unquote(url.rstrip("/").rsplit("/", 1)[-1])
    if "-vs-" not in slug:
        return "", ""
    home, away = slug.split("-vs-", 1)
    fix = lambda t: _clean(t.replace("_--_", " / ").replace("_", " "))
    return fix(home), fix(away)


def _league_from_url(url: str) -> str:
    m = re.search(r"/ligen/([^/]+)/", url)
    return _clean(urllib.parse.unquote(m.group(1)).replace("_", " ")) if m else ""


def parse(html: str, url: str = "") -> Report:
    p = _TableParser()
    p.feed(html)
    rep = Report(url)
    rep.home_team, rep.away_team = _teams_from_url(url)
    rep.league = _league_from_url(url)
    m = re.search(r"\b(\d{2}\.\d{2}\.\d{4})\b", html)
    rep.date = m.group(1) if m else ""
    m = re.search(r'href="[^"]*/tabelle/[^"]*"[^>]*>([^<]*\d{4}/\d{2}[^<]*)<', html)
    rep.season = _clean(html_mod.unescape(m.group(1))) if m else ""
    for cell, i, href in p.hrefs:
        if "/click-tt/spieler/" in href:
            rep.profiles[_clean(cell["links"][i])] = urllib.parse.urljoin("https://www.mytischtennis.de", href)
    score = re.compile(r"^(\d+):(\d+)$")
    for row in p.rows:
        if len(row) < 4 or row[0]["text"].strip() == "":
            continue
        label = _clean(row[0]["text"])
        home = [_clean(x) for x in row[1]["links"] if _clean(x)] or [_clean(row[1]["text"])]
        away = [_clean(x) for x in row[2]["links"] if _clean(x)] or [_clean(row[2]["text"])]
        sets = []
        # set columns follow until the "Sätze" column; stop at the first empty one
        for cell in row[3:-2]:
            m = score.match(_clean(cell["text"]))
            if not m:
                break
            sets.append((int(m.group(1)), int(m.group(2))))
        if sets:
            rep.matches.append(MatchResult(label, home, away, sets))
    return rep


def _get(url: str, timeout: float = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ttcut)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


QTTR_CACHE = Path.home() / ".ttcut_qttr.json"
QTTR_DAYS = ((2, 11), (5, 11), (8, 11), (12, 11))           # new QTTR values on these days (month, day)
EXACT, LINEUP, TODAY = "am Spieltag", "Mannschaftsmeldung", "heute"


def _ready(url: str, pattern: str, tries: int = 6, wait: float = 2.0) -> str:
    """The page, asked again until it has the data: the site prepares it on demand."""
    for n in range(tries):
        page = _get(url)
        if re.search(pattern, page) or n + 1 == tries:
            return page
        time.sleep(wait)


def fetch_player(profile: str) -> tuple[int | None, str]:
    """Today's QTTR and the number of the club from the public player page."""
    m = re.search(r'"player_infos":(\{[^{}]*\})', _ready(profile, r'"player_infos":\{'))
    info = json.loads(m.group(1)) if m else {}
    return info.get("qttr"), info.get("clubnr") or ""


def fetch_lineup(url: str, club: str, half: str) -> dict[str, int]:
    """Player -> QTTR from the club's approved line-up ("vr" or "rr"). The
    site always answers with the current season, whatever the address says."""
    m = re.search(r"/click-tt/([^/]+)/([^/]+)/", url)
    if not m or not club:
        return {}
    page = _ready(f"https://www.mytischtennis.de/click-tt/{m.group(1)}/{m.group(2)}/verein/{club}/x/"
                  f"meldungendetails/Erwachsene/{half}", r'"player_qttr":', tries=3)
    return {_clean(f"{first} {last}"): int(q) for q, last, first in re.findall(
        r'"player_qttr":(\d+)[^{}]*?"player_lastname":"([^"]*)","player_firstname":"([^"]*)"', page)}


def qttr_since(day: date) -> date:
    """From when on the QTTR values of that day are valid."""
    return max(d for y in (day.year - 1, day.year) for d in (date(y, *md) for md in QTTR_DAYS) if d <= day)


def _season(day: date) -> int:
    return day.year if day.month >= 7 else day.year - 1


def qttr_at_match(rep: Report, names: list[str], today: date | None = None) -> dict[str, tuple[int | None, str]]:
    """Per player the QTTR on the day of the match and where it is from.

    EXACT: the value of today is still the one of that day, or it was stored
    when it was valid. LINEUP: from the line-up of the half season, a few
    months older. TODAY: nothing better is public (the history needs a login)."""
    today = today or date.today()
    try:
        day = datetime.strptime(rep.date, "%d.%m.%Y").date()
    except ValueError:
        day = None
    now = qttr_since(today).isoformat()
    then = qttr_since(day).isoformat() if day else ""
    half = "vr" if day and day.month >= 7 else "rr"
    try:
        store = json.loads(QTTR_CACHE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        store = {}

    def player(n: str) -> tuple[int | None, str]:
        if n not in rep.profiles:
            return None, ""
        try:
            return fetch_player(rep.profiles[n])
        except OSError:
            return None, ""
    with ThreadPoolExecutor(max_workers=4) as pool:
        found = dict(zip(names, pool.map(player, names)))
    for n, (q, _) in found.items():
        if q:
            store.setdefault(rep.profiles[n], {})[now] = q
    try:
        QTTR_CACHE.write_text(json.dumps(store, indent=1), encoding="utf-8")
    except OSError:
        pass

    def stored(n: str) -> int | None:
        return store.get(rep.profiles.get(n, ""), {}).get(then)
    lineups: dict[str, dict] = {}
    if day and _season(day) == _season(today):
        for club in {found[n][1] for n in names if not stored(n)} - {""}:
            try:
                lineups[club] = fetch_lineup(rep.url, club, half)
            except OSError:
                pass
    # the line-up of the second half has the values of December 11, valid until February 10
    line_up_kind = EXACT if day and half == "rr" and then.endswith("-12-11") else LINEUP
    out = {}
    for n in names:
        q, club = found[n]
        line_up = lineups.get(club, {}).get(n)
        out[n] = ((stored(n), EXACT) if stored(n) else (line_up, line_up_kind) if line_up else (q, TODAY))
    return out


def video_names(m: MatchResult, qttr: dict[str, int | None], own: str = "") -> tuple[list[str], str]:
    """All players and "Vater (1772) - Paul (1672)"; the side with the player `own` comes last."""
    words = own.casefold().replace(",", " ").split()
    first, second = m.home, m.away
    if words and any(all(w in p.casefold() for w in words) for p in m.home):
        first, second = second, first

    def side(names: list[str]) -> str:
        return "/".join(n.split()[-1] + (f" ({qttr[n]})" if qttr.get(n) else "") for n in names)
    return first + second, f"{side(first)} - {side(second)}"


def youtube_text(rep: Report, m: MatchResult, qttr: dict[str, int | None], own: str = "") -> tuple[str, str]:
    """Title and description of the video, like "TTC Rauental - TV Neuweier Vater (1772) - Paul (1672)"."""
    names, pair = video_names(m, qttr, own)
    title = _clean(f"{rep.home_team} - {rep.away_team} {pair}")
    lines = [n + (f" (QTTR {qttr[n]})" if qttr.get(n) else "") for n in names]
    date = ".".join(str(int(x)) for x in rep.date.split(".")) if rep.date else ""
    return title, "\n".join(x for x in [*lines, rep.season or rep.league, date] if x)


def fetch(url: str, timeout: float = 30) -> Report:
    html = _get(url, timeout)
    rep = parse(html, url)
    if not rep.matches:
        raise ValueError("no matches with set scores found on that page; is it a click-tt Spielbericht?")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("--player", help="only matches of this player")
    ap.add_argument("--youtube", metavar="LABEL", help="title and description for the video of one match, e.g. 3-4")
    args = ap.parse_args()
    try:
        rep = fetch(args.url)
    except Exception as e:  # noqa: BLE001 - CLI: show the reason
        sys.exit(f"cannot read report: {e}")
    if args.youtube:
        m = next((m for m in rep.matches if m.label == args.youtube), None)
        if m is None:
            sys.exit(f"no match {args.youtube}, there are: " + ", ".join(m.label for m in rep.matches))
        found = qttr_at_match(rep, m.home + m.away)
        print("\n\n".join(youtube_text(rep, m, {n: q for n, (q, _) in found.items()}, args.player or "")))
        print("QTTR: " + ", ".join(f"{n}: {kind}" for n, (_, kind) in found.items()), file=sys.stderr)
        return
    print(f"{rep.date} {rep.league}: {rep.home_team} - {rep.away_team}")
    for m in rep.for_player(args.player) if args.player else rep.matches:
        print("  " + m.describe())


if __name__ == "__main__":
    main()
