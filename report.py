#!/usr/bin/env python3
"""Read a click-tt match report (Spielbericht) from mytischtennis.de.

    python report.py <URL>              list all matches with set scores
    python report.py <URL> --player "Andreas Paul"

Only the standard library is used, so the GUI can load reports without
extra packages. Proxies from http(s)_proxy are honoured by urllib.
"""
from __future__ import annotations

import argparse
import re
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from html.parser import HTMLParser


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
    matches: list[MatchResult] = field(default_factory=list)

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


def fetch(url: str, timeout: float = 30) -> Report:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ttcut)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        html = r.read().decode("utf-8", errors="replace")
    rep = parse(html, url)
    if not rep.matches:
        raise ValueError("no matches with set scores found on that page; is it a click-tt Spielbericht?")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("--player", help="only matches of this player")
    args = ap.parse_args()
    try:
        rep = fetch(args.url)
    except Exception as e:  # noqa: BLE001 - CLI: show the reason
        sys.exit(f"cannot read report: {e}")
    print(f"{rep.date} {rep.league}: {rep.home_team} - {rep.away_team}")
    for m in rep.for_player(args.player) if args.player else rep.matches:
        print("  " + m.describe())


if __name__ == "__main__":
    main()
