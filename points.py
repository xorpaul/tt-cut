"""Work out the score of a match without a scoreboard in the picture.

What can be seen, from reliable to vague:
  ends     which players stand on which side of the table (jerseys). They
           change after every set and once in the deciding set, when the first
           side reaches 5 points.
  serve    from which side a rally is served (poses at its start). The rules
           fix the server of every point, so a let serve, a false alarm or a
           missed rally shifts the pattern and can be found.
  winner   who won the rally. The ball tells it best (ball.py), the poses
           after the rally hardly.
  board    a scoreboard in the hall read by board.py in a video with several
           sets: how many points every set had and who won them. Which side
           its left number belongs to is seen from the winners.

`solve_match` looks for the course of the whole match that obeys the rules and
fits all of this best. "near" and "far" are the first and second side of the
zones; player "A" starts the first set on the near side, "B" on the far side.
"""
from __future__ import annotations

import itertools
import json
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

VERSION = 1
MODEL = Path(__file__).resolve().with_name("points.model.json")
W, H = 960, 540                  # size of the pictures looked at
INF = -math.inf
LET, MISSED = 0.03, 0.01         # how often a rally is no point (let, false alarm), a point has no rally
COUNT_DOUBT = 3.0                # log likelihood: another number of points fits nearly as well
REPORT_DOUBT = 7.0               # log likelihood: how much worse a reported result may fit before it is doubted
GOES_ON = 3.0                    # s: a longer pause within a rally is none, what follows is a false alarm
BY_HAND, STAND = 200.0, 1000.0    # log likelihood: a winner / a score given by hand is only ignored if it is impossible
SHOWN = 450.0                    # the same for a score seen on the scoreboard: it counts more than winners given by hand, only a score typed in corrects it
NOT_PAIRED, LATE = 10.0, 30.0    # cost of a rally without a point on the board or the other way round; s an umpire may take to turn it
OTHER_WAY = 6.0                  # log odds: an umpire who changes the numbers after every set (or never) forgets it in one
TOLD, REPORTED = 12.0, 40.0      # log odds: whose number is the left one, by a winner set by hand / by the reported result of the set
SIDE_DOUBT = 10.0                # log odds: less is not enough in the deciding set, there the umpire may do anything
CAMERA_MOVED = 4.0               # log odds from the serves: camera at the other end (one match: 10 to 11), not a missing set (up to 1.8)
POSE_TOO = 0.3                   # weight of the poses for who won a rally in which the ball was not seen
ENDS_GAP = 0.15                  # jerseys: how much more alike the same ends must look than changed ends


@dataclass
class Rally:
    start: float
    end: float
    serve: float = 0.0           # log odds: the far side serves
    winner: float = 0.0          # log odds: the near side wins
    ends: float = 0.0            # log odds: the ends are not those of the start of the match
    fixed: str | None = None     # set by hand: "near", "far" or "none" (no point)
    score: tuple[int, int] | None = None   # set by hand: x:y after this rally
    before: tuple[int, int] | None = None  # set by hand: x:y before this rally, a rally in between may be missing
    after: tuple[int, int] | None = None   # set by hand: x:y at the end of the set, this is its last rally in the video
    begins: tuple[int, int] | None = None  # set by hand: x:y before this rally, the first one of the set in the video
    shown: tuple[int, int] | None = None   # on the scoreboard: x:y after this rally
    led: tuple[int, int] | None = None     # and before it, where points were turned for which no rally was seen
    told: str | None = None      # who won it according to the scoreboard: "near" / "far", None if that was not to be seen
    real: float | None = None    # log odds: a rally begins here at all (None: certain, else it may go on from the one before)


@dataclass
class SetScore:
    x: int = 0                   # points of the player who starts on the near side
    y: int = 0
    loglik: float = INF
    points: list = field(default_factory=list)    # [x, y, rally or None, how sure 0..1]
    nopoint: list = field(default_factory=list)   # rallies without a point
    other: tuple[int, float] = (0, math.inf)      # next best number of points, and how much worse it fits
    reported: bool = False       # follows the known result
    start: tuple[int, int] = (0, 0)               # score when the recording begins
    free: tuple[int, float] = (0, 0.0)            # number of points without the known result, and how much better it fits

    @property
    def corrections(self) -> int:
        return len(self.nopoint) + sum(p[2] is None for p in self.points)


def far_serves(first_far: bool, n: int) -> bool:
    """Does the far side serve point n (0 = first)? The first server and the
    ends both change after every set, so the first serve of every set of a
    match comes from the same side of the table."""
    from scoreboard import server_for
    return (server_for("top", n) == "bottom") ^ first_far


def over(a: int, b: int) -> bool:
    from scoreboard import set_won
    return set_won(a, b) or set_won(b, a)


def ll(odds: float) -> float:
    """log(probability) of log odds."""
    return -math.log1p(math.exp(-odds)) if odds > -30 else odds


def goes_on(r: Rally, let: float = LET) -> bool:
    """Without a point: rather the rest of the rally before (or no rally) than a let."""
    return r.real is not None and r.fixed is None and ll(-r.real) > ll(r.real) + math.log(let)


_solved: dict = {}               # results of solve_set: a correction changes one set, the others are not worked out again


def solve_set(rallies: list[Rally], first_far: bool, decider: bool = False, swapped: bool = False,
              results=None, let: float = LET, missed: float = MISSED) -> dict[str, SetScore]:
    """best_course, remembered."""
    key = (tuple((r.serve, r.winner, r.ends, r.fixed, r.score, r.before, r.after, r.begins, r.shown, r.led, r.real) for r in rallies), first_far, decider, swapped,
           tuple(map(tuple, results or ())), let, missed)
    if key not in _solved:
        if len(_solved) > 1000:
            _solved.clear()
        _solved[key] = best_course(rallies, first_far, decider, swapped, results, let, missed)
    return {w: replace(s, points=[list(p) for p in s.points], nopoint=list(s.nopoint)) for w, s in _solved[key].items()}


def best_course(rallies: list[Rally], first_far: bool, decider: bool = False, swapped: bool = False,
              results=None, let: float = LET, missed: float = MISSED) -> dict[str, SetScore]:
    """The best course of one set for each winner, {"x": ..., "y": ...}.
    swapped: x is player B. results: allowed scores (x, y), default all."""
    n = len(rallies)
    size = (max(max(r) for r in results) if results else max(11, (n + 6) // 2 + 2, *(max(s) + 3 for r in rallies for s in (r.score, r.before, r.after, r.begins, r.shown, r.led) if s))) + 1
    c_let, c_miss, half = math.log(let), math.log(missed), math.log(0.5)
    stand = STAND + 2 * SHOWN * sum(r.shown is not None or r.led is not None for r in rallies)   # corrects the board however often it disagrees

    def steps(i: int, x: int, y: int):
        """(next i, x, y, log probability) from x:y after i rallies."""
        if over(x, y):                           # the set is over: what still comes is no point
            if i < n:
                real = rallies[i].real
                yield i + 1, x, y, 2 * half + (c_let if real is None else max(ll(-real), ll(real) + c_let)) - (
                    BY_HAND if rallies[i].fixed in ("near", "far") else 0.0)
            return
        for a, b in ((x + 1, y), (x, y + 1)):
            if a < size and b < size:
                yield i, a, b, c_miss + half
        if i == n:
            return
        r = rallies[i]
        turned = decider and max(x, y) >= 5
        far = far_serves(first_far, x + y) ^ turned
        side = ll(r.ends if swapped ^ turned else -r.ends)
        s = ll(r.serve if far else -r.serve) + side + (0.0 if r.real is None or r.fixed else ll(r.real))
        for a, b, who in ((x + 1, y, "far" if turned else "near"), (x, y + 1, "near" if turned else "far")):
            if a < size and b < size:
                yield i + 1, a, b, s + (ll(r.winner if who == "near" else -r.winner) if not r.fixed else 0.0 if r.fixed == who else -BY_HAND)
        p = s + (c_let + half if not r.fixed else 0.0 if r.fixed == "none" else -BY_HAND)
        if goes_on(r, let):                      # nobody serves here, so the serve says nothing
            p = max(p, side + ll(-r.real) + 2 * half)
        yield i + 1, x, y, p

    # nodes in topological order: rallies seen, then points played
    order = [(i, t - y, y) for i in range(n + 1) for t in range(2 * size - 1)
             for y in range(max(0, t - size + 1), min(size, t + 1))]
    begin = rallies[0].begins if rallies else None
    first = {(0, *(begin or (0, 0))): 0.0}
    best, total, back = dict(first), dict(first), {}
    edges = []
    for node in order:
        if node not in best:
            continue
        for i, x, y, p in steps(*node):
            to = (i, x, y)
            if i > node[0]:
                r = rallies[node[0]]
                p -= stand * ((r.score not in (None, (x, y))) + (r.before not in (None, node[1:]))) + SHOWN * (
                    (r.shown not in (None, (x, y))) + (r.led not in (None, node[1:])))
            if best[node] + p > best.get(to, INF):
                best[to], back[to] = best[node] + p, node
            a, b = total[node] + p, total.get(to, INF)
            total[to] = max(a, b) + math.log1p(math.exp(min(a, b) - max(a, b))) if b > INF else a
            edges.append((node, to, p))
    out = {}
    final = rallies[-1].after if rallies else None
    fin = {e: total[e] - stand * (final not in (None, e[1:])) for e in best if e[0] == n and over(e[1], e[2])}
    for win in "xy":
        ends = [e for e in fin if (e[1] > e[2]) == (win == "x")
                and (not results or (e[1], e[2]) in results)]
        if not ends:
            out[win] = SetScore()
            continue
        # by the sum of all courses: 11:9 can come about in many more ways than 11:0
        last = max(ends, key=lambda e: fin[e])
        # how sure: the share of all courses (with this winner) that give the rally to the same side
        after = {e: fin[e] - total[e] for e in ends}
        share: dict = {}
        scale = max(fin[e] for e in ends)
        for a, b, p in reversed(edges):
            if b not in after:
                continue
            v, w = after[b] + p, after.get(a, INF)
            after[a] = max(v, w) + math.log1p(math.exp(min(v, w) - max(v, w))) if w > INF else v
            if b[0] > a[0]:
                kind = "x" if b[1] > a[1] else "y" if b[2] > a[2] else "-"
                turned = decider and max(a[1], a[2]) >= 5
                side = kind if kind == "-" else "near" if (kind == "x") ^ turned else "far"
                key = (a[0], side)
                share[key] = share.get(key, 0.0) + math.exp(min(0.0, total[a] + v - scale))
        s = SetScore(last[1], last[2], fin[last])
        rest = [(fin[last] - fin[e], sum(e[1:])) for e in fin if sum(e[1:]) != sum(last[1:])]
        if rest:
            s.other = (min(rest)[1], min(rest)[0])
        node = last
        while node in back:
            prev = back[node]
            if node[0] == prev[0]:
                s.points.append([node[1], node[2], None, 0.0])
            elif node[1:] == prev[1:]:
                s.nopoint.append(prev[0])
            else:
                turned = decider and max(prev[1], prev[2]) >= 5
                side = "near" if (node[1] > prev[1]) ^ turned else "far"
                al = sum(share.get((prev[0], k), 0.0) for k in ("near", "far", "-"))
                s.points.append([node[1], node[2], prev[0], round(share.get((prev[0], side), 0.0) / al, 3) if al else 0.0])
            node = prev
        s.start = node[1:]
        s.points.reverse()
        s.nopoint.reverse()
        out[win] = s
    return out


def solve_match(sets: list[list[Rally]], best_of: int = 5, results=None, a_is_top: bool | None = None,
                first_far: bool | None = None, let: float = LET, missed: float = MISSED, turned=()) -> dict:
    """The best course of the match. results: real set scores (top, bottom) if
    known; a_is_top: whether player A is "top" in them; turned: numbers of the
    sets filmed from the other end of the table than the first one."""
    need, n = best_of // 2 + 1, len(sets)
    full = need <= n <= best_of                  # else sets are missing in the videos
    best = None
    known = results if results and len(results) == n else None
    for ff in ((False, True) if first_far is None else (first_far,)):
        for top in (((True, False) if a_is_top is None else (a_is_top,)) if known else (None,)):
            solved = []
            for k, rallies in enumerate(sets):
                view = k in turned
                swapped, far = (k % 2 == 1) ^ view, ff ^ view    # swapped: B starts on the near side
                res = None
                if known:
                    t, b = known[k]
                    res = [(t, b) if top ^ swapped else (b, t)]
                r = solve_set(rallies, far, k + 1 == best_of, swapped, None, let, missed)
                if res:                          # believed, unless the set clearly says otherwise
                    alone = max(r.values(), key=lambda s: s.loglik)
                    for w, s in solve_set(rallies, far, k + 1 == best_of, swapped, res, let, missed).items():
                        s.free = (alone.x + alone.y, alone.loglik - s.loglik)
                        s.loglik, s.reported = s.loglik + REPORT_DOUBT, True
                        if s.loglik > r[w].loglik:
                            r[w] = s
                solved.append({"A": r["y" if swapped else "x"], "B": r["x" if swapped else "y"]})
            for wins in itertools.product("AB", repeat=n):
                if full and (wins.count(wins[-1]) != need or wins.count("B" if wins[-1] == "A" else "A") >= need):
                    continue
                v = sum(s[w].loglik for s, w in zip(solved, wins))
                if v > INF and (best is None or v > best["loglik"]):
                    best = {"loglik": v, "first_far": ff, "a_is_top": top, "winners": "".join(wins),
                            "sets": [s[w] for s, w in zip(solved, wins)]}
    return best or {"loglik": INF, "sets": []}


# --------------------------------------------------------------------------
# evidence from the stored poses: who serves, who won
# --------------------------------------------------------------------------

FEATURES = ["top", "height", "cx", "torso", "lean", "knee", "elbow", "wrist", "move", "armmove", "hands", "turn", "pres"]
SERVE_AT = range(-2, 7)                          # keyframes around the start of a rally
WINNER_AT = ((-6, -3), (-3, 0), (0, 3), (3, 6), (6, 9), (9, 13))   # keyframes around its end, averaged
WINNER_BY = ["cx", "height", "move", "pres", "hands", "turn", "top"]   # what tells who won: more only fits by chance


def pose_table(frames: list[dict], zones: dict):
    """Times and posture of both players per keyframe, standardised per video."""
    import warnings

    import numpy as np
    from ttcut import L_SH, L_WR, R_SH, R_WR, player_features, side_player
    nan, rows, prev = float("nan"), [], {}
    for fr in frames:
        row = []
        for side, poly in zones["sides"].items():
            pl = side_player(fr["p"], poly, zones)
            f = player_features(pl, prev.get(side), 0.3)
            if pl:
                _, box, kp, _ = pl
                h = max(1e-3, box[3] - box[1])
                f["hands"] = math.hypot(kp[L_WR][0] - kp[R_WR][0], (kp[L_WR][1] - kp[R_WR][1]) * H / W) / h
                f["turn"] = (kp[L_SH][0] - kp[R_SH][0]) / h
            row += [f.get(k, nan) for k in FEATURES]
            prev[side] = pl
        rows.append(row)
    a = np.array(rows, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # columns that are all missing
        a = (a - np.nanmedian(a, 0)) / (np.nanstd(a, 0) + 1e-6)
    return np.array([f["t"] for f in frames]), np.nan_to_num(a).clip(-4, 4)


def serve_input(times, table, start: float):
    import numpy as np
    i = int(np.searchsorted(times, start))
    return np.append(table[[min(len(times) - 1, max(0, i + o)) for o in SERVE_AT]].ravel(), 1.0)


def winner_input(times, table, end: float):
    import numpy as np
    i = int(np.searchsorted(times, end))
    by = [side * len(FEATURES) + FEATURES.index(f) for side in (0, 1) for f in WINNER_BY]
    at = lambda o: table[min(len(times) - 1, max(0, i + o)), by]
    return np.append(np.concatenate([np.mean([at(o) for o in range(a, b)], 0) for a, b in WINNER_AT]), 1.0)


# --------------------------------------------------------------------------
# evidence from the pictures: which players stand on which side
# --------------------------------------------------------------------------

_kept: dict = {}


def keep(what: str, files: list[Path], extra, make):
    """make(), remembered until one of the files changes: the score is worked
    out again after every correction."""
    key = (what, *map(str, files))
    state = ([f.stat().st_mtime_ns if f.exists() else None for f in files], json.dumps(extra, sort_keys=True))
    if key not in _kept or _kept[key][0] != state:
        value = make()
        _kept[key] = (([f.stat().st_mtime_ns if f.exists() else None for f in files], state[1]), value)
    return _kept[key][1]


def winners_path(video: Path) -> Path:
    return video.with_suffix(".ttcut.winners.json")


def read_winners(video: Path) -> dict[float, str]:
    """Winners set by hand on the review page: {time in the rally: "near" / "far" / "none"}."""
    try:
        d = json.loads(winners_path(video).read_text(encoding="utf-8"))
        return {float(t): side for t, side in d["winners"] if side in ("near", "far", "none")}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def read_scores(video: Path, typed: bool | None = None) -> dict[float, tuple[int, int]]:
    """Scores entered by hand on the review page: {time: points of the player
    who starts this set on the near side, points of the other one}. typed:
    only what was typed in (True) or only what was seen to be right before a
    correction (False)."""
    try:
        d = json.loads(winners_path(video).read_text(encoding="utf-8"))
        kinds = [k for k, by_hand in (("seen", False), ("scores", True)) if typed in (None, by_hand)]
        return {float(t): (int(x), int(y)) for k in kinds for t, x, y in d.get(k, [])}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def read_begins(video: Path) -> dict[float, tuple[int, int]]:
    """Scores at which the recording of a set begins, entered by hand: {start of its first rally: (x, y)}."""
    try:
        return {float(t): (int(x), int(y)) for t, x, y in json.loads(winners_path(video).read_text(encoding="utf-8")).get("begins", [])}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def read_breaks(video: Path) -> dict[float, bool]:
    """Set by hand: {time in a rally: a new set begins with it (True) or certainly not (False)}."""
    try:
        return {float(t): bool(on) for t, on in json.loads(winners_path(video).read_text(encoding="utf-8")).get("breaks", [])}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def by_hand(videos) -> dict:
    """Everything entered by hand, and the scoreboards that were read, as guess() wants it."""
    return {name: {(v, t): x for v in videos for t, x in read(v).items()}
            for name, read in (("fixed", read_winners), ("scores", read_scores), ("begins", read_begins), ("breaks", read_breaks))} | {
                "watched": {(v, t) for v in videos for t in read_scores(v, False).keys() - read_scores(v, True).keys()},
                "boards": read_boards(videos)}


def read_boards(videos) -> dict[Path, dict]:
    """The scoreboards read in videos with several sets: {video: board}. One
    with a single set is no evidence but the score itself (points_from_boards)."""
    from review import BOARD_VERSION, board_path
    out = {}
    for v in videos:
        try:
            b = json.loads(board_path(v).read_text(encoding="utf-8"))
            if b.get("version") == BOARD_VERSION and b.get("sets", 1) > 1 and b["points"]:
                out[v] = b
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
    return out


def pair_up(rallies: list[tuple], points: list) -> list[tuple[int, int]]:
    """Which rally (start, end) belongs to which point of the board, both in order:
    [(rally, point)]. The umpire may turn the number long after the rally,
    even during the next one: the usual delay of this video costs nothing."""
    def lag(r, p) -> float:
        return p[0] - r[1] if p[0] > r[1] else min(0.0, p[1] - r[1])

    def best(usual: float) -> list[tuple[int, int]]:
        n, m = len(rallies), len(points)
        cost, how = [[NOT_PAIRED * (i + j) for j in range(m + 1)] for i in range(n + 1)], [[2] * (m + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            how[i][0], r = 1, rallies[i - 1]
            for j in range(1, m + 1):
                a, b = cost[i - 1][j] + NOT_PAIRED, cost[i][j - 1] + NOT_PAIRED
                cost[i][j], how[i][j] = (a, 1) if a < b else (b, 2)
                p = points[j - 1]
                if p[1] >= r[0] + 1 and p[0] - r[1] <= LATE:
                    c = cost[i - 1][j - 1] + min(NOT_PAIRED - 1, abs(lag(r, p) - usual) / 2)
                    if c <= cost[i][j]:
                        cost[i][j], how[i][j] = c, 3
        out, i, j = [], n, m
        while i and j:
            if how[i][j] == 3:
                out.append((i - 1, j - 1))
            i, j = i - (how[i][j] != 2), j - (how[i][j] != 1)
        return out[::-1]

    out = best(0.0)
    for _ in range(2):
        late = sorted(lag(rallies[i], points[j]) for i, j in out)
        if len(late) < 4:
            break
        out = best(max(0.0, late[len(late) // 2]))
    return out


def board_fits(board: dict, rallies: list[tuple]) -> tuple[bool, int, dict[int, int], list[tuple[int, list]]]:
    """Does a scoreboard that was read belong to these rallies (start, end) of
    its video? Returns that, how many rallies and points are left over, which
    point belongs to which rally and the points as (number of the set, point)."""
    from board import split
    points = [(n, p) for n, s in enumerate(split(board["points"])) for j, p in enumerate(s)
              if not j or sum(p[2:4]) != sum(s[j - 1][2:4])]                       # without numbers that changed places
    pairs = pair_up(rallies, [p for _, p in points])
    off = len(rallies) + len(points) - 2 * len(pairs)
    return board["visible"] >= 0.25 and off <= max(3, 0.3 * len(pairs)), off, dict(pairs), points


def order_seen(points: list) -> list[bool]:
    """Was the score after every point of a set to be seen? While a player hides
    the board both numbers may change, and then the order is not known, only
    the score at the end. points: as (point, whether the left number changed)."""
    out = []
    for j in range(len(points)):
        since = {who: max((p[1] for p, w in points[:j + 1] if w == who), default=0.0) for who in {w for _, w in points[:j + 1]}}
        out.append(not any(p[0] < at for p, w in points[j + 1:] for who, at in since.items() if who != w))
    return out


def leads_to(shown: tuple[int, int], result: tuple[int, int]) -> bool:
    """Can a set that ended with this result have had these last numbers on
    the board? The very last points are often not turned any more."""
    return all(a <= b for a, b in zip(shown, result)) and sum(result) - sum(shown) <= 3


def left_numbers(votes: list[float]) -> tuple[list[bool], list[float], float]:
    """Does the left number of the board belong to the player who starts the
    set near? votes: log odds of every set from the winners of its rallies.
    Umpires change the numbers after every set like the players, or never:
    another order only if a set clearly says so. Returns also how sure every
    set is and how well it all fits."""
    n = len(votes)
    orders = [[first ^ (every and k % 2 == 1) for k in range(n)] for first in (True, False) for every in (False, True)]
    fits = {}
    for way in itertools.product((True, False), repeat=n):
        fits[way] = sum(v if left else -v for v, left in zip(votes, way)) - OTHER_WAY * min(sum(a != b for a, b in zip(way, o)) for o in orders)
    best = max(fits, key=fits.get)
    return list(best), [fits[best] - max(f for w, f in fits.items() if w[k] != best[k]) for k in range(n)], fits[best]


def write_by_hand(video: Path, winners: dict[float, str], scores: dict[float, tuple[int, int]],
                  seen: dict[float, tuple[int, int]], begins: dict[float, tuple[int, int]] | None = None, breaks: dict[float, bool] | None = None) -> None:
    from ttcut import write_atomic
    breaks = read_breaks(video) if breaks is None else breaks
    begins = read_begins(video) if begins is None else begins
    write_atomic(winners_path(video), json.dumps({"version": VERSION, "winners": sorted(winners.items()), "breaks": sorted(breaks.items()), **{
        k: [[t, *s] for t, s in sorted(d.items())] for k, d in (("scores", scores), ("seen", seen), ("begins", begins))}}))


def possible(x: int, y: int) -> bool:
    """Can a set stand at x:y?"""
    return 0 <= min(x, y) and (max(x, y) <= 11 or abs(x - y) <= 2) and max(x, y) <= 40


LOOK_EVERY = 3.0                 # s between the pictures looked at
LOOK_BINS = (6, 16, 16)          # Lab


def looks_path(video: Path) -> Path:
    return video.with_suffix(".ttcut.looks.json")


def torsos(frame: dict, zones: dict) -> list[tuple]:
    """(side, y0, y1, x0, x1) of the jersey of everybody in the zones, in a picture of W x H."""
    from ttcut import L_ANKLE, L_HIP, L_SH, R_ANKLE, R_HIP, R_SH, point_in_polygon, unpack_pose
    torso, boxes = (L_SH, R_SH, L_HIP, R_HIP), []
    for v in frame["p"]:
        conf, box, kp, kc = unpack_pose(v)
        if conf < 0.4 or min(kc[i] for i in torso) < 0.4:
            continue
        feet = [kp[i] for i in (L_ANKLE, R_ANKLE) if kc[i] >= 0.4]
        x, y = ((sum(f[0] for f in feet) / len(feet), max(f[1] for f in feet)) if feet
                else ((box[0] + box[2]) / 2, box[3]))
        for side, poly in zones["sides"].items():
            if point_in_polygon(x, y, poly):
                y0, y1 = (kp[L_SH][1] + kp[R_SH][1]) / 2 * H, (kp[L_HIP][1] + kp[R_HIP][1]) / 2 * H
                cx, hw = sum(kp[i][0] for i in torso) / 4 * W, max(4.0, abs(y1 - y0) * 0.22)
                boxes.append((side, int(y0 + 0.1 * (y1 - y0)), int(y1 - 0.1 * (y1 - y0)), max(0, int(cx - hw)), int(cx + hw)))
    return boxes


def crops(video: Path, picks: list[tuple], workers: int = 6) -> list:
    """For each (t, torsos): the picture small, and [(side, pixels BGR)]. None: not readable."""
    import numpy as np

    def grab(pick):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-ss", f"{max(0.0, pick[0] - 0.01):.3f}", "-i", str(video),
                              "-frames:v", "1", "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                             capture_output=True).stdout
        if len(raw) != W * H * 3:
            return None
        img = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
        return img[::8, ::8].copy(), [(b[0], img[b[1]:b[2], b[3]:b[4]].copy()) for b in pick[1]]

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(grab, picks))


def main_color(pixels) -> str | None:
    """The commonest colour of the pixels (n x 3, BGR) as #rrggbb. Coloured
    cloth counts more than grey: shadows, print and black parts are grey."""
    import cv2
    import numpy as np
    if len(pixels) < 200:
        return None
    lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    weight = 1 + np.hypot(lab[:, 1] - 128, lab[:, 2] - 128) / 20
    h, _ = np.histogramdd(lab, bins=(16, 32, 32), range=((0, 256),) * 3, weights=weight)
    h = cv2.GaussianBlur(h.transpose(1, 2, 0), (0, 0), 0.8).transpose(2, 0, 1)
    h = cv2.GaussianBlur(h.reshape(16, -1), (1, 5), 0, sigmaY=1.0).reshape(16, 32, 32)
    peak = (np.array(np.unravel_index(h.argmax(), h.shape)) + 0.5) * (16, 8, 8)
    near = (np.abs(lab[:, 1:] - peak[1:]) <= 14).all(1) & (lab[:, 0] > peak[0] - 16) & (lab[:, 0] < peak[0] + 64)  # not the folds
    b, g, r = np.median(pixels[near], 0).astype(int)
    return f"#{r:02x}{g:02x}{b:02x}"


JERSEY_RALLIES = 8               # looked at in every set


def jersey_colors(guess: dict, p, zones: dict | None) -> dict:
    """{"top": "#rrggbb", "bottom": ...} from the pictures of the rallies in a
    guess(); empty if it does not know which player is on top, and for doubles."""
    import numpy as np
    from ttcut import load_detector, poses_path
    det = load_detector(p.detector)
    zones = det["zones"] if det else zones
    sets = [s for s in guess["sets"] if s["x_top"] is not None]
    if len(sets) == guess.get("best_of") and len(sets) > 1:
        sets = sets[:-1]                         # the decider: the ends change in the middle
    who: dict = {"top": [], "bottom": []}
    tried = seen = 0
    for name in dict.fromkeys(s["video"] for s in sets):
        v = Path(name)
        csv = v.with_suffix(".ttcut.csv")
        frames, picks, tops = None, [], []
        for s in (s for s in sets if s["video"] == name):
            rs = [q for q in s["points"] if q["start"] is not None]
            for q in rs[::max(1, len(rs) // JERSEY_RALLIES)]:
                tried += 1
                frames = frames or json.loads(poses_path(csv).read_text(encoding="utf-8"))["frames"]
                for fr in frames:
                    boxes = torsos(fr, zones) if q["start"] <= fr["t"] <= q["end"] else []
                    if sorted(b[0] for b in boxes) == ["far", "near"]:       # nobody else in the zones
                        picks.append((fr["t"], boxes))
                        tops.append("near" if s["x_top"] else "far")
                        seen += 1
                        break
        got = keep("crops", [poses_path(csv)], picks, lambda: crops(v, picks))
        for g, top in zip(got, tops):
            for side, crop in g[1] if g else ():
                if crop.size:
                    c = crop.reshape(-1, 3)      # every rally counts the same
                    who["top" if side == top else "bottom"].append(c[np.linspace(0, len(c) - 1, 400).astype(int)])
    if seen < max(3, 0.8 * tried):               # doubles: in most rallies there are two on a side
        return {}
    colors = {k: main_color(np.concatenate(c)) if c else None for k, c in who.items()}
    return colors if all(colors.values()) else {}


def read_looks(video: Path, frames: list[dict], zones: dict, workers: int = 6) -> list[dict]:
    """The colours of all jerseys on each side, every few seconds:
    [{"t": s, "near": {bin: share}, "far": {...}}]. Only jumps to these
    pictures instead of decoding the whole video, and is stored."""
    import cv2
    import numpy as np
    from ttcut import write_atomic
    path, key = looks_path(video), {"version": VERSION, "sides": zones["sides"]}
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        if d["key"] == key:
            return d["looks"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    picks, last = [], -LOOK_EVERY
    for fr in frames:
        if fr["t"] - last < LOOK_EVERY - 0.01:
            continue
        boxes = torsos(fr, zones)
        if {b[0] for b in boxes} == set(zones["sides"]):         # somebody on both sides
            picks.append((fr["t"], boxes))
            last = fr["t"]
    got = crops(video, picks, workers)
    small = [g[0] for g in got if g]
    if not small:
        return []
    # white balance differs between recordings: colours relative to the hall
    gain = 128 / np.maximum(1, np.median(np.stack(small), 0).reshape(-1, 3).mean(0))
    looks = []
    for (t, _), g in zip(picks, got):
        row: dict = {}
        for side, crop in (g[1] if g else []):
            if crop.shape[0] * crop.shape[1] < 40:
                continue
            lab = cv2.cvtColor(np.clip(crop * gain, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).reshape(-1, 3)
            h, _ = np.histogramdd(lab, bins=LOOK_BINS, range=((0, 256), (64, 192), (64, 192)))
            h = cv2.GaussianBlur(h.transpose(1, 2, 0), (0, 0), 0.8).transpose(2, 0, 1).ravel()
            row[side] = row.get(side, 0) + h / max(1.0, h.sum())
        if row:
            looks.append({"t": t, **{s: {str(i): round(float(v), 4) for i, v in enumerate(h / h.sum()) if v > 0.0005 * h.sum()}
                                     for s, h in row.items() if h.sum() > 0}})
    write_atomic(path, json.dumps({"key": key, "looks": looks}, separators=(",", ":")))
    return looks


def ends_evidence(rallies: list[tuple[Rally, list[dict]]]) -> float | None:
    """Sets rally.ends from the looks of each rally's video: the rallies fall
    into two groups when the ends change. Returns how clearly they do (None:
    not at all, or not seen: then ends stay 0)."""
    import numpy as np
    size, rows = LOOK_BINS[0] * LOOK_BINS[1] * LOOK_BINS[2], []
    for r, looks in rallies:
        row = {}
        for side in ("near", "far"):
            hs = [l[side] for l in looks if r.start - 1.5 <= l["t"] <= r.end + 0.5 and side in l]
            if hs:
                a = np.zeros(size)
                for h in hs:
                    a[[int(i) for i in h]] += list(h.values())
                row[side] = np.sqrt(a / a.sum())
        rows.append(row)
    n = len(rows)
    m = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            # the same side of the table only: front and back of a jersey look different
            v = [float(rows[i][s] @ rows[j][s]) for s in rows[i] if s in rows[j]]
            if v:
                m[i, j] = sum(v) / len(v)
    if n < 2 or np.isnan(m).all():
        return None
    c = np.nan_to_num(m - np.nanmean(m))
    v = np.linalg.eigh(c)[1][:, -1] * math.sqrt(n)
    if v[:5].sum() < 0:
        v = -v
    g = v > 0
    same = np.equal.outer(g, g)
    if same.all() or not (~same & ~np.isnan(m)).any():
        return None
    gap = float(np.nanmean(m[same]) - np.nanmean(m[~same]))
    if gap < ENDS_GAP:
        return None
    for (r, _), x in zip(rallies, v):
        r.ends = float(np.clip(-8 * x, -4, 4))
    return gap


def load_model() -> dict:
    return json.loads(MODEL.read_text(encoding="utf-8"))


def rallies_with_evidence(spans: list[tuple[float, float]], pose, model: dict) -> list[Rally]:
    import numpy as np
    ws, ww = np.array(model["serve"]), np.array(model["winner"])
    return [Rally(s, e, serve=float(serve_input(*pose, s) @ ws), winner=float(winner_input(*pose, e) @ ww)) for s, e in spans]


# --------------------------------------------------------------------------
# a whole match
# --------------------------------------------------------------------------

SERVE_FIT = 0.62                 # fewer serves from the right side: the rallies are probably counted wrongly


@dataclass
class Part:
    """One set as cut: its video and rallies."""
    video: Path
    spans: list[tuple[float, float]]
    reviewed: bool = False


def runs(flags: list[bool]) -> list[tuple[bool, int, int]]:
    """Stretches of the same ends as (changed, first, last + 1); a single
    odd rally in between is a misreading."""
    f = [flags[i - 1] if 0 < i < len(flags) - 1 and flags[i - 1] == flags[i + 1] else x for i, x in enumerate(flags)]
    out = []
    for i, x in enumerate(f):
        if out and out[-1][0] == x:
            out[-1] = (x, out[-1][1], i + 1)
        else:
            out.append((x, i, i + 1))
    return out


def change_inside(rallies: list[Rally]) -> int | None:
    """Index of the first rally after a change of ends inside a set."""
    if not any(r.ends for r in rallies):
        return None
    r = runs([x.ends > 0 for x in rallies])
    return r[1][1] if len(r) == 2 else None


def regroup(parts: list[Part], sets: list[list[Rally]], best_of: int) -> list[list[int]] | None:
    """Sets from the changes of ends instead of from long pauses. Returns
    [[rally numbers of the match]] when this gives a complete match."""
    flat = [r for s in sets for r in s]
    known = [i for i, r in enumerate(flat) if r.ends]
    videos = [p.video for p, s in zip(parts, sets) for _ in s]
    if not flat or len(known) < 0.9 * len(flat):
        return None
    group = []                                   # no set goes on in the next video, and the camera may have been moved
    for v in dict.fromkeys(videos):
        mine = [i for i in known if videos[i] == v]
        group += [mine[a:b] for _, a, b in runs([flat[i].ends > 0 for i in mine])]
    if {videos[g[0]] for g in group} != set(videos):
        return None
    # nobody was seen on both sides: while changing ends this is no rally, else it belongs to the set around it
    by_hand = [q.reviewed for q, s in zip(parts, sets) for _ in s]
    for i in (i for i, r in enumerate(flat) if not r.ends):
        near = min((g for g in group if videos[g[0]] == videos[i]), key=lambda g: min(abs(j - i) for j in g))
        if by_hand[i] or near[0] < i < near[-1] or not known[0] < i < known[-1]:
            near.append(i)
            near.sort()
    need = best_of // 2 + 1
    if len(group) == best_of + 1 and 5 <= len(group[-2]) <= 11:       # both halves of the deciding set
        group[-2:] = [group[-2] + group[-1]]
    if not need <= len(group) <= best_of or min(map(len, group)) < 9:
        return None
    return group if all(len({videos[i] for i in g}) == 1 for g in group) else None


def score_at_change(s: SetScore, rallies: list[Rally]) -> tuple[int, int] | None:
    """The calculated score when the ends were seen to change inside the set, else None."""
    k = change_inside(rallies)
    if k is None:
        return None
    before = [p for p in s.points if p[2] is not None and p[2] < k]
    return (before[-1][0], before[-1][1]) if before else s.start


def serve_fit(s: SetScore, rallies: list[Rally], first_far: bool, decider: bool) -> float:
    """Share of the points served from the side the rules ask for."""
    good, (x, y) = [], s.start
    for a, b, i, _ in s.points:
        if i is not None:
            good.append((rallies[i].serve > 0) == far_serves(first_far, x + y) ^ (decider and max(x, y) >= 5))
        x, y = a, b
    return sum(good) / len(good) if good else 0.0


def pieces(rows: list[dict], odds, spans, first: float = 0.0, last: float = math.inf) -> list[tuple[float, float, list[float]]]:
    """The play between two times divided at every short pause, as (start,
    end, what tells if a rally begins there). The rallies as cut may hold
    several points when the players go on quickly; spans: these rallies."""
    import numpy as np
    t, play, s = np.array([r["t"] for r in rows]), [], None
    for i, r in enumerate(rows):
        if r["active"] and s is None:
            s = i
        if s is not None and (not r["active"] or i == len(rows) - 1):
            play.append((s, i))
            s = None
    out = []
    for k, (a, b) in enumerate(play):
        if first <= t[a] <= last:
            pause = min(6.0, t[a] - t[play[k - 1][1]]) if k else 6.0
            begins = any(s <= t[a] < e and not any(s <= t[c] < t[a] for c, _ in play[:k]) for s, e in spans)
            out.append((float(t[a]), float(t[b]), [float(max(odds[max(0, a - 2):a + 3])), float(pause) / 3,
                                                   min(4.0, float(t[b] - t[a])) / 2, float(begins), 1.0]))
    return out


def join(rallies: list[Rally], s: SetScore) -> list[tuple[float, float, float | None]]:
    """The rallies of a solved set of pieces: what goes on is put together."""
    out = []
    for i, r in enumerate(rallies):
        if i not in s.nopoint or not goes_on(r):
            out.append([r.start, r.end, r.real])
        elif out and r.start - out[-1][1] <= GOES_ON:
            out[-1][1] = r.end
    return [tuple(o) for o in out]


def guess(parts: list[Part], p, zones: dict | None, best_of: int = 5, results=None, first_server: str | None = None,
          fixed: dict | None = None, one_set_per_video: bool = False, names=("oben", "unten"), log=print, scores: dict | None = None,
          begins: dict | None = None, breaks: dict | None = None, boards: dict | None = None, watched=()) -> dict:
    """Score of a match from its rallies. results: real set scores (top,
    bottom); first_server: "top"/"bottom"; fixed: {(video, start): "near" /
    "far" / "none"} points set by hand; scores: {(video, time): (x, y)} the
    score at this time, set by hand (x: who starts the set near); begins: the
    same for the score at the first rally of a set; breaks: {(video, time):
    whether a set begins there}, parts are already divided so; boards: what a
    scoreboard in the hall showed, see read_boards(); watched: keys of the
    scores that were not typed in, only seen on the page and left as they
    were: they say nothing where a scoreboard is used. Returns the sets with everything a
    scoreboard needs, and what does not add up."""
    from ball import read_ball, winners
    from board import split
    from ttcut import fmt_time, load_detector, poses_path, read_csv, starts_by_hand
    parts = list(parts)
    det = load_detector(p.detector)
    zones = det["zones"] if det else zones
    model, videos = load_model(), list(dict.fromkeys(q.video for q in parts))
    pose, looks = {}, {}
    for v in videos:
        def load(v=v):
            frames = json.loads(poses_path(v.with_suffix(".ttcut.csv")).read_text(encoding="utf-8"))["frames"]
            return pose_table(frames, zones), read_looks(v, frames, zones)
        pose[v], looks[v] = keep("poses", [poses_path(v.with_suffix(".ttcut.csv")), looks_path(v)], zones, load)

    won = {v: winners(v, zones) for v in videos}

    def evidence(v: Path, spans, whole: bool = True) -> list[Rally]:
        """whole: rallies and not pieces of them; only these can have points given by hand"""
        rs = rallies_with_evidence([s[:2] for s in spans], pose[v], model)
        for r, s in zip(rs, spans):
            r.real = s[2] if len(s) > 2 else None
            if won[v]:                               # a rally may go on after a piece of it: nobody has won yet
                seen = won[v](r.start, r.end) if whole else 0.0
                r.winner = POSE_TOO * r.winner if seen is None else seen
        for (fv, t), side in (fixed or {}).items() if whole and rs else ():
            r = min(rs, key=lambda r: max(r.start - t, t - r.end, 0.0))      # t: the middle of a rally as cut
            if fv == v and r.start - 1.5 <= t <= r.end + 1.5:
                r.fixed = side
        return rs

    def stands(sets: list[list[Rally]]) -> None:
        """A score entered by hand belongs to the last rally that began before
        it. If that one ended long before, the rally it was entered for was
        taken out: then it is the score before the next one."""
        for r in (r for s in sets for r in s):
            r.score = r.before = r.after = r.begins = r.shown = r.led = r.told = None
        for (fv, t), xy in sorted((scores or {}).items(), key=lambda o: o[0][1]):
            if fv in shown and (fv, t) in watched:
                continue
            before = [(r, s) for q, s in zip(parts, sets) if q.video == fv for r in s if r.start < t - 0.05]
            if not before:
                continue
            r, s = max(before, key=lambda o: o[0].start)
            if t <= r.end + GOES_ON:
                r.score = tuple(xy)
            elif later := [o for o in s if o.start > r.start]:
                min(later, key=lambda o: o.start).before = tuple(xy)
            else:
                r.after = tuple(xy)
        for (fv, t), xy in (begins or {}).items():
            near = [s[0] for q, s in zip(parts, sets) if q.video == fv and s and abs(s[0].start - t) < 5]
            if near:
                min(near, key=lambda r: abs(r.start - t)).begins = tuple(xy)
        for v in shown:
            compare(v, sets)

    def compare(v: Path, sets: list[list[Rally]]) -> dict:
        """What the scoreboard in this video says about the rallies of its sets."""
        mine = [(k, s) for k, (q, s) in enumerate(zip(parts, sets)) if q.video == v]
        votes, told, off = [], [], 0
        for (k, s), pts in zip(mine, shown[v]):
            x = y = 0                                # as if the left number belonged to the player who starts the set near
            course, turned = [], False               # turned: the umpire changed the numbers in the deciding set
            for p in pts:
                if x + y == p[2] + p[3]:
                    turned = not turned
                else:
                    a, b = (p[3], p[2]) if turned else (p[2], p[3])
                    course.append((p, (a, b), (a > x) ^ (k + 1 == best_of and max(x, y) >= 5)))
                    x, y = a, b
            play = [i for i, r in enumerate(s) if r.fixed != "none"]
            pairs = [(play[i], j) for i, j in pair_up([(s[i].start, s[i].end) for i in play], [c[0] for c in course])]
            off += len(s) + len(course) - 2 * len(pairs)
            odds, vote = {"near": TOLD, "far": -TOLD, "none": 0.0}, 0.0
            for i, j in pairs:
                (a, b), near = course[j][1:]
                vote += (1 if near else -1) * odds.get(s[i].fixed, max(-3.0, min(3.0, s[i].winner)))
                if s[i].score and a != b:            # typed in or seen to be right
                    vote += TOLD * ((s[i].score == (a, b)) - (s[i].score == (b, a)))
            votes.append(vote)
            told.append((s, course, pairs))
        ways = [votes]
        if results and len(results) == len(parts):   # the reported result tells it, but not who began the match near
            ways = []
            for a_top in (True, False):
                ways.append(list(votes))
                for o, ((k, _), (_, course, _)) in enumerate(zip(mine, told)):
                    x_top = a_top ^ (k % 2 == 1) ^ (k in opposite)
                    want, end = tuple(results[k]) if x_top else tuple(results[k])[::-1], course[-1][1] if course else (0, 0)
                    ways[-1][o] += REPORTED * (leads_to(end, want) - leads_to(end, want[::-1]))
        left, sure = max(map(left_numbers, ways), key=lambda w: w[2])[:2]
        if mine[-1][0] + 1 == best_of:               # at 2:2 nothing tells whether the umpire changed the numbers
            sure[-1] = 2 * abs(votes[-1]) if len(ways) == 1 or max(abs(a[-1] - votes[-1]) for a in ways) < 1 else 99.0
        for (s, course, pairs), x_left in zip(told, left):
            at, known = dict(pairs), order_seen([(p, now[0] > was[0]) for (p, now, _), was in zip(course, [(0, 0), *(c[1] for c in course)])])
            for i, j in pairs:
                if known[j]:
                    s[i].shown = course[j][1] if x_left else course[j][1][::-1]
                if j and not known[j - 1]:
                    continue
                if j and (not i or at.get(i - 1, j) < j - 1):
                    s[i].led = course[j - 1][1] if x_left else course[j - 1][1][::-1]
                if known[j]:
                    s[i].told = "near" if course[j][2] == x_left else "far"
        return {"off": off, "pairs": sum(len(q[2]) for q in told), "sure": sure, "sets": [k for k, _ in mine]}

    sets = [evidence(q.video, q.spans) for q in parts]
    shown: dict[Path, list] = {}                     # [points of every set] of the scoreboards that are used
    opposite: set[int] = set()                       # sets filmed from the other end of the table
    stands(sets)

    def see_ends() -> float | None:
        for s in sets:
            for r in s:
                r.ends = 0.0
        return ends_evidence([(r, looks[q.video]) for q, s in zip(parts, sets) for r in s])

    gap = see_ends()
    notes: list[dict] = []
    note = lambda k, text, t=None, bad=True: notes.append({"set": k + 1 if k is not None else None, "text": text, "t": t, "bad": bad})

    flat = [(q, r) for q, s in zip(parts, sets) for r in s]

    def respected(group: list[list[int]]) -> bool:
        """Does this division have the starts of sets that were set by hand?"""
        first = {g[0] for g in group}
        for v in videos:
            mine = [i for i, (q, _) in enumerate(flat) if q.video == v]
            said = starts_by_hand([(flat[i][1].start, flat[i][1].end) for i in mine], {t: on for (fv, t), on in (breaks or {}).items() if fv == v})
            if any((mine[i] in first) != on for i, on in said.items() if i):
                return False
        return True

    if gap and not one_set_per_video and (group := regroup(parts, sets, best_of)) and respected(group):
        if [len(g) for g in group] != [len(s) for s in sets]:
            note(None, f"Sätze nach den Seitenwechseln eingeteilt: {len(group)} statt {len(sets)} nach den Pausen" if len(group) != len(sets)
                 else "Satzgrenzen nach den Seitenwechseln gesetzt, nicht nach den Pausen", bad=False)
            parts = [Part(flat[g[0]][0].video, [(flat[i][1].start, flat[i][1].end) for i in g], flat[g[0]][0].reviewed) for g in group]
            sets = [[flat[i][1] for i in g] for g in group]
            stands(sets)
    said = {}                                        # what became of the scoreboards, for the review page
    for v, b in (boards or {}).items() if not one_set_per_video else ():
        flat = [(q, r) for q, s in zip(parts, sets) for r in s]
        mine = [i for i, (q, _) in enumerate(flat) if q.video == v]
        fits, off, at, points = board_fits(b, [(flat[i][1].start, flat[i][1].end) for i in mine])
        said[str(v)] = {"used": False, "points": len(points), "off": off}
        if not fits:
            continue
        # a rally without a point belongs to the next set if the board had been cleared, or was being cleared
        clear = [p[0] for p in b["points"] if p[2:4] == [0, 0]]
        number, last = [], 0
        for j, i in enumerate(mine):
            to = next((points[at[o]][0] for o in range(j, len(mine)) if o in at), len(clear))
            last = to if j in at else min(to, max(last, sum(t < flat[i][1].start for t in clear)))
            number.append(last)
        other = [i for i, (q, _) in enumerate(flat) if q.video != v]
        cuts = {v: [[i for i, k in zip(mine, number) if k == m] for m in range(len(clear) + 1)]}
        for i in other:
            cuts.setdefault(flat[i][0].video, [])
        first = 0
        for q, s in zip(parts, sets):
            if q.video != v:
                cuts[q.video].append(list(range(first, first + len(s))))
            first += len(s)
        group = [g for w in videos for g in cuts.get(w, [])]
        if not all(group) or not respected(group):
            continue
        shown[v] = split(b["points"])
        said[str(v)]["used"] = True
        if [len(g) for g in group] != [len(s) for s in sets]:
            note(None, f"{v.name}: Sätze nach der Anzeigetafel eingeteilt", bad=False)
        parts = [Part(flat[g[0]][0].video, [(flat[i][1].start, flat[i][1].end) for i in g], flat[g[0]][0].reviewed) for g in group]
        sets = [[flat[i][1] for i in g] for g in group]
        stands(sets)
    n = len(sets)
    if gap and n % 2 and change_inside(sets[-1]) is not None and n >= 3 and n != best_of:
        note(None, f"Seitenwechsel im {n}. Satz: gerechnet wird mit Best of {n} statt {best_of}")
        best_of = n
        stands(sets)
    top_first = None if first_server not in ("top", "bottom") else first_server == "top"

    def solve(with_ends: bool, first_far=None) -> dict:
        kept = [[r.ends for r in s] for s in sets]
        if not with_ends:
            for s in sets:
                for r in s:
                    r.ends = 0.0
        best = None
        for ff in (False, True) if first_far is None else (first_far,):
            top = None if top_first is None else top_first ^ ff
            m = solve_match(sets, best_of, results, top, ff, turned=opposite)
            if m["sets"] and (best is None or m["loglik"] > best["loglik"]):
                best = {**m, "a_is_top": m["a_is_top"] if top is None else top}
        for s, old in zip(sets, kept):
            for r, e in zip(s, old):
                r.ends = e
        return best or {"loglik": INF, "sets": []}

    def seen_ends(rs: list[Rally]) -> float:
        """-1 ... 1: how much the ends at the start of the set are those of the first set, or changed."""
        known = [r.ends > 0 for r in rs[:change_inside(rs)] if r.ends]
        return 2 * sum(known) / len(known) - 1 if known else 0.0

    # In another video the camera may stand at the other end of the table: then every set there looks
    # changed when it should not and the other way round. If a set is missing it looks the same, but
    # then the serves do not fit
    if gap and all(abs(seen_ends(s)) >= 0.7 for s in sets):
        for v in videos[1:]:
            mine = [k for k, q in enumerate(parts) if q.video == v]
            if all((seen_ends(sets[k]) > 0) != (k % 2 == 1) for k in mine):
                fits = []
                for opposite in (opposite, opposite | set(mine)):
                    fits.append((solve(False)["loglik"], sorted(opposite)))
                opposite = set(fits[fits[1][0] > fits[0][0] + CAMERA_MOVED][1])
                if mine[0] in opposite:
                    note(mine[0], "Die Kamera steht hier auf der anderen Seite des Tisches als am Anfang, das ist berücksichtigt", bad=False)

    # 1. from the serves and winners only, so that the ends are an independent check. The play of sets
    #    not corrected by hand is divided at every short pause: the rules say which pieces are rallies
    doubt: dict[int, SetScore] = {}
    rows, odds, divided = {}, {}, []
    before = [len(s) for s in sets]
    for k, q in enumerate(parts):
        v, near = q.video, [o.spans for o in parts[max(0, k - 1):k + 2] if o is not q and o.video == q.video]
        lo = max([q.spans[0][0] - 8, *(o[-1][1] for o in near if o[0][0] < q.spans[0][0])])
        hi = min([q.spans[-1][1] + 8, *(o[0][0] - 0.1 for o in near if o[0][0] > q.spans[0][0])])
        if v not in odds:
            csv = v.with_suffix(".ttcut.csv")
            rows[v] = keep("rows", [csv, poses_path(csv)], p.detector and str(p.detector), lambda: read_csv(csv, det))
            odds[v] = keep("odds", [poses_path(csv), MODEL], zones, lambda: [float(serve_input(*pose[v], t) @ model["start"]) for t in pose[v][0]])
        found = [(s, e, max(-6.0, min(6.0, sum(a * b for a, b in zip(z, model["piece"]))))) for s, e, z in
                 pieces(rows[v], odds[v], q.spans, lo, hi)]
        if q.reviewed:                           # only what is inside the rallies corrected by hand
            found = [f for f in found if any(s <= f[0] < e for s, e in q.spans)]
        divided.append(evidence(v, found or q.spans, whole=False))
    for v in shown:
        compare(v, divided)
    if any(q.reviewed for q in parts):           # these stay as they are, but some may be worth a look
        kept, sets = sets, divided
        m = solve(False)
        for k, (q, s) in enumerate(zip(parts, m["sets"])):
            starts = [r[0] for r in join(divided[k], s)]
            for a, b in q.spans if q.reviewed and len(s.points) > len(q.spans) else ():
                if (several := sum(a <= t < b for t in starts)) > 1:
                    note(k, f"In diesem Block stecken wahrscheinlich {several} Ballwechsel: bitte teilen", a)
        sets = kept
    sets = [s if q.reviewed else d for q, s, d in zip(parts, sets, divided)]
    m = solve(False)
    if not m["sets"]:
        return {"version": VERSION, "ok": False, "sets": [], "notes": [{"set": None, "t": None, "bad": True, "text": "Keine Punktfolge gefunden, die zu den Regeln passt"}]}
    for k, q in enumerate(parts):
        if not q.reviewed:
            doubt[k] = m["sets"][k]
            spans = join(sets[k], m["sets"][k])
            for (fv, t), side in (fixed or {}).items():      # a point given by hand counts in any case
                if fv == q.video and side != "none" and not any(o[0] - 1.5 <= t <= o[1] + 1.5 for o in spans):
                    spans += [(a, b, None) for a, b in q.spans if a <= t <= b]
            parts[k] = Part(q.video, sorted(spans, key=lambda o: o[0]))
            sets[k] = evidence(q.video, parts[k].spans)
            if len(sets[k]) != before[k]:
                note(k, f"Genauer eingeteilt: {len(sets[k])} statt {before[k]} Ballwechsel nach Aufschlägen und Pausen", bad=False)
    if any(not q.reviewed for q in parts):
        stands(sets)
    gap = see_ends()
    alone = solve(False)                         # still without the ends, to compare with them
    m = solve(True)

    def likely_start(v: Path, s: SetScore, rs: list[Rally], j: int) -> tuple[float, bool]:
        """When the rally missing at point j was probably served: in the
        pause before the next rally or in the one after it."""
        seen = [o[2] for o in s.points]
        a = max((i for i in seen[:j] if i is not None), default=-1)
        b = min((i for i in seen[j:] if i is not None), default=len(rs))
        gaps = [(a, b)] if a >= 0 and b < len(rs) else []
        if b + 1 < len(rs):                      # the rally after the pause may be this point, and the one after it is missing
            gaps.append((b, b + 1))
        found = [(o, float(t)) for g, h in gaps for t, o in zip(pose[v][0], odds[v]) if rs[g].end < t < rs[h].start - 2]
        o, t = max(found, default=(INF, 0.0))
        return t, o > 0

    # 2. what still does not add up
    out = {"version": VERSION, "best_of": best_of, "first_far": m["first_far"], "a_is_top": m.get("a_is_top"), "ends_clear": gap, "sets": []}
    for v in shown:
        c = compare(v, sets)
        for k, sure in zip(c["sets"], c["sure"]):
            if sure < (SIDE_DOUBT if k + 1 == best_of else COUNT_DOUBT):
                note(k, "Nicht klar, wem hier die linke Zahl der Anzeigetafel gehört, der Satz kann genau andersherum ausgegangen sein. "
                        "Bitte bei einem Ballwechsel angeben, wer ihn gewonnen hat", sets[k][0].start)
    out["boards"] = said
    if not (results and len(results) == n) and {q.video for q in parts} != set(shown):
        note(None, "Ohne Satzergebnisse ist geraten, wer die Sätze gewonnen hat; die Zahl der Punkte kommt aus den Aufschlägen")
    for v in videos:
        if not won[v] and (d := read_ball(v)):
            note(None, f"{v.name}: Ball nicht zu verwenden, die Gewinner sind nur aus der Haltung geschätzt ({d.get('why') or ('abgebrochen' if d.get('left') else 'der Tisch ist unsicher')})", bad=False)
    if gap is None and n > 1:
        note(None, "Seitenwechsel nicht erkannt (Trikots zu ähnlich?), der Stand ist nur über die Aufschläge geprüft")
    if not best_of // 2 + 1 <= n <= best_of:
        note(None, f"{n} Sätze passen nicht zu Best of {best_of}: fehlt ein Video?")
    if results and len(results) == n and top_first is not None:
        # the first server may have been entered wrongly: then the other player fits much better
        if solve_match(sets, best_of, results, not m["a_is_top"], m["first_far"], turned=opposite)["loglik"] > m["loglik"] + 5:
            note(None, "Zum Spielbericht passt es besser, wenn im ersten Satz der andere Spieler zuerst aufschlägt")
    for k, (s, rs) in enumerate(zip(m["sets"], sets)):
        dec, swapped = k + 1 == best_of, (k % 2 == 1) ^ (k in opposite)
        major = sum(r.ends for r in (rs[:change_inside(rs)] if change_inside(rs) else rs))
        if gap and major and (major > 0) != swapped:
            note(k, "Die Spieler stehen auf derselben Seite wie im Satz davor: fehlt ein Satz, oder steht die Kamera anders?", rs[0].start)
        at, k_change = score_at_change(alone["sets"][k], rs), change_inside(rs)
        if at:
            where, fixed_to = rs[k_change].start, score_at_change(s, rs)
            if not dec:
                note(k, "Seitenwechsel mitten im Satz, obwohl es nicht der Entscheidungssatz ist: zwei Sätze?", where)
            elif not 5 <= sum(at) <= 9:
                note(k, f"Seitenwechsel nach {sum(at)} Punkten gesehen, möglich ist er nur nach 5 bis 9", where)
            elif max(at) == 5:
                note(k, f"Seitenwechsel gesehen bei {max(at)}:{min(at)}, wie ohne ihn berechnet", where, bad=False)
            else:
                note(k, f"Seitenwechsel nach {sum(at)} Punkten gesehen: dort stand es {max(fixed_to)}:{min(fixed_to)}, nicht "
                        f"{max(at)}:{min(at)} wie ohne ihn berechnet; danach korrigiert", where, bad=False)
        elif dec and gap:
            note(k, "Entscheidungssatz, aber kein Seitenwechsel bei 5 Punkten gesehen", rs[0].start)
        if results and len(results) == n and not s.reported:
            note(k, f"Der Spielbericht ({results[k][0]}:{results[k][1]}) passt nicht zu den Ballwechseln, geschätzt ist ohne ihn", rs[0].start)
        fit = serve_fit(s, rs, m["first_far"] ^ (k in opposite), dec)
        if k in doubt:
            s.other = min(s.other, doubt[k].other, key=lambda o: o[1])
            s.free = max(s.free, doubt[k].free, key=lambda o: o[1])
        if not s.reported and s.other[1] < COUNT_DOUBT and s.other[0] != s.x + s.y:
            note(k, f"Zahl der Punkte unsicher: {s.other[0]} statt {s.x + s.y} passen fast genauso gut", rs[0].start)
        if s.reported and s.free[1] > COUNT_DOUBT and s.free[0] != s.x + s.y:
            note(k, f"Im Video sieht es eher nach {s.free[0]} als nach {s.x + s.y} Punkten aus: Satzergebnis richtig eingetragen?", rs[0].start)
        if fit < SERVE_FIT:
            note(k, f"Aufschläge passen nur bei {100 * fit:.0f} % der Punkte zur Reihenfolge", rs[0].start)
        for i in s.nopoint:
            pair = "" if rs[i].fixed else " (oder der Ballwechsel daneben)"
            note(k, "Ballwechsel ohne Punkt: Netzangabe oder Fehlalarm?" + pair, rs[i].start, bad=rs[i].fixed != "none")
        for i, r in enumerate(rs):               # what was entered by hand and cannot be
            wrong = r.after not in (None, (s.x, s.y))
            if r.before:
                j = max((j for j, o in enumerate(s.points) if o[2] is not None and o[2] < i), default=-1)
                until = min((j for j, o in enumerate(s.points) if o[2] is not None and o[2] >= i), default=len(s.points))
                wrong |= r.before not in [tuple(s.points[j][:2]) if j >= 0 else s.start for j in range(j, until)]
            if wrong:
                note(k, "Der eingetragene Stand passt nicht zu den anderen Angaben und wurde nicht verwendet", r.start)
            if not r.score:
                continue
            j = max((j + 1 for j, o in enumerate(s.points) if o[2] is not None and o[2] <= i), default=0)
            stood = [tuple(s.points[j - 1][:2]) if j else s.start]
            while i in s.nopoint and j < len(s.points) and s.points[j][2] is None:
                stood.append(tuple(s.points[j][:2]))
                j += 1
            if r.score not in stood:
                note(k, "Der eingetragene Stand passt nicht zu den anderen Angaben und wurde nicht verwendet", r.start)
        prev = rs[0].start
        for j, (x, y, i, _) in enumerate(s.points):
            if i is None:
                at, sure = likely_start(parts[k].video, s, rs, j)
                note(k, f"Hier fehlt {'wahrscheinlich' if sure else 'irgendwo'} ein Ballwechsel"
                        f"{'' if sure else ', oder zwei sind zusammen in einem Block'} ({x}:{y})", at if sure else prev)
            else:
                prev = rs[i].end
        top = m.get("a_is_top")
        x_top = None if top is None else top ^ swapped
        pts, x0, y0 = [], 0, 0
        while (x0, y0) != tuple(s.start):        # played before the recording began, in any order
            is_x = x0 < s.start[0] and (x0 <= y0 or y0 == s.start[1])
            x0, y0 = x0 + is_x, y0 + (not is_x)
            pts.append({"start": None, "end": None, "side": "near" if is_x else "far", "sure": 1.0, "fixed": False, "given": False,
                        "early": True, "score": [x0, y0] if x_top in (None, True) else [y0, x0],
                        "won": None if x_top is None else "T" if is_x == x_top else "B"})
        for x, y, i, sure in s.points:
            turned = dec and max(x0, y0) >= 5
            side = "near" if (x > x0) ^ turned else "far"
            r = rs[i] if i is not None else None
            if r and parts[k].video in shown and r.fixed in ("near", "far") and r.fixed != side:
                note(k, "Von Hand steht dieser Punkt beim anderen Spieler, " + (
                    "das passt nicht zur Anzeigetafel. Es gilt die Tafel" if r.told == side else
                    "das passt nicht zu den eingetragenen Ständen und der Anzeigetafel"), r.start)
            pts.append({"start": r.start if r else None, "end": r.end if r else None, "side": side, "sure": sure,
                        "fixed": bool(r and r.fixed == side), "given": bool(r and r.score and r.score == (x, y)),
                        "board": bool(r and r.told == side), "score": [x, y] if x_top in (None, True) else [y, x],
                        "won": None if x_top is None else "T" if (x > x0) == x_top else "B"})
            x0, y0 = x, y
        out["sets"].append({"video": str(parts[k].video), "score": pts[-1]["score"], "serve_fit": round(fit, 2), "free": [s.free[0], round(s.free[1], 1)], "other": [s.other[0], round(min(99.0, s.other[1]), 1)], "points": pts, "x_top": x_top, "begins_at": parts[k].spans[0][0], "start": list(s.start if x_top in (None, True) else s.start[::-1]),
                            "nopoint": [[rs[i].start, rs[i].end] for i in s.nopoint], "set_no": k + 1,
                            "seq": "".join(q["won"] or "" for q in pts)})
    out["notes"], out["ok"] = notes, not any(q["bad"] for q in notes)
    who = f"{names[0]}:{names[1]}" if out["a_is_top"] is not None else "Seite, die den Satz vorne beginnt, zuerst"
    log(f"Geschätzter Spielstand ({who}):")
    for q in out["sets"]:
        sure = sum(p["sure"] for p in q["points"]) / len(q["points"])
        log(f"  Satz {q['set_no']}: {q['score'][0]:2d}:{q['score'][1]:<2d}  {len(q['points'])} Punkte, Aufschläge passen zu {100 * q['serve_fit']:.0f} %, "
            f"Gewinner der Ballwechsel im Mittel zu {100 * sure:.0f} % sicher")
    for q in notes:
        log(f"  {'!' if q['bad'] else 'ok'} {'Satz ' + str(q['set']) + ': ' if q['set'] else ''}{q['text']}" + (f", {fmt_time(q['t'])}" if q["t"] is not None else ""))
    return out
