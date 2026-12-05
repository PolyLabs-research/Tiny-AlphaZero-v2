"""A Lichess bot's rating from its own game records (PREREG-lichess_a K1, K2).

    .venv/bin/python scripts/lichess_rating.py --games runs/lichess/a/games --user polylabs \
        --out runs/lichess/a

Reads every PGN lichess-bot wrote into ``--games``, keeps the games of one category
(rated blitz by default), and writes two files:

* ``rating_fit.json`` (K2): the maximum-likelihood rating against each opponent's
  pre-game rating from the record's ``WhiteElo``/``BlackElo`` header, draws as half
  points (``tinyalphazero.gauntlet.anchored_rating``), with a 95% percentile interval
  resampling games; plus the reported tables (colour, opponent-rating band,
  terminations, plies, seconds a move, the rating curve from the records' headers).
* ``rating_lichess.json`` (K1): Lichess's own rating and RD for the category, read
  from the public API (``/api/user/<user>``); skipped with ``--no-fetch``.

Unfinished games (result ``*``) are counted and excluded.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import chess.pgn
import numpy as np

from tinyalphazero.gauntlet import anchored_rating

SCORE = {"1-0": (1.0, 0.0), "0-1": (0.0, 1.0), "1/2-1/2": (0.5, 0.5)}
CURVE_AT = (25, 50, 100, 150, 200)


def _int(value: str | None) -> int | None:
    try:
        return int(value) if value not in (None, "", "?") else None
    except ValueError:
        return None


def read_game(path: Path, user: str) -> dict[str, Any] | None:
    """One record as a row, from ``user``'s side; None if ``user`` did not play it."""
    with open(path, encoding="utf-8") as fh:
        game = chess.pgn.read_game(fh)
    if game is None:
        return None
    h = game.headers
    if h.get("White", "").lower() == user.lower():
        colour, me, opp = "white", "White", "Black"
    elif h.get("Black", "").lower() == user.lower():
        colour, me, opp = "black", "Black", "White"
    else:
        return None
    event = h.get("Event", "").lower().split()
    result = h.get("Result", "*")
    score = SCORE[result][0 if colour == "white" else 1] if result in SCORE else None
    inc = 0
    tc = h.get("TimeControl", "")
    if "+" in tc:
        inc = _int(tc.split("+", 1)[1]) or 0
    # Our seconds a move from the clock comments: previous clock - this clock + increment.
    spent: list[float] = []
    prev = None
    plies = 0
    node = game
    while node.variations:
        node = node.variations[0]
        plies += 1
        if (node.ply() % 2 == 1) == (colour == "white"):
            clk = node.clock()
            if clk is not None and prev is not None:
                spent.append(prev - clk + inc)
            if clk is not None:
                prev = clk
    return {
        "id": h.get("GameId") or path.stem,
        "file": path.name,
        "utc": f"{h.get('UTCDate', '')} {h.get('UTCTime', '')}".strip(),
        "rated": "rated" in event,
        "speed": event[1] if len(event) >= 2 else "",
        "time_control": tc,
        "colour": colour,
        "opponent": h.get(opp, ""),
        "opponent_title": h.get(f"{opp}Title", ""),
        "opponent_rating": _int(h.get(f"{opp}Elo")),
        "own_rating": _int(h.get(f"{me}Elo")),
        "result": result,
        "score": score,
        "termination": h.get("Termination", ""),
        "plies": plies,
        "seconds_a_move": float(np.mean(spent)) if spent else None,
    }


def read_games(folder: Path, user: str) -> list[dict[str, Any]]:
    """Every record in ``folder`` that ``user`` played, oldest first."""
    rows = [r for p in sorted(folder.glob("*.pgn")) if (r := read_game(p, user)) is not None]
    return sorted(rows, key=lambda r: (r["utc"], r["id"]))


def select(rows: list[dict[str, Any]], speed: str, rated: bool) -> tuple[list, list]:
    """(finished games of the category, unfinished ones of the category)."""
    pool = [r for r in rows if r["speed"] == speed and (r["rated"] or not rated)]
    return [r for r in pool if r["score"] is not None], [r for r in pool if r["score"] is None]


def fit(rows: list[dict[str, Any]], resamples: int = 10_000, seed: int = 0) -> dict[str, Any]:
    """K2: the anchored rating over the games, 95% percentile interval resampling games."""
    rows = [r for r in rows if r["opponent_rating"] is not None]
    opp = np.array([r["opponent_rating"] for r in rows], dtype=np.float64)
    s = np.array([r["score"] for r in rows], dtype=np.float64)
    rating, clamped = anchored_rating(opp, s)
    rng = np.random.default_rng(seed)
    boots = np.empty(resamples)
    for i in range(resamples):
        idx = rng.integers(0, len(rows), len(rows))
        boots[i] = anchored_rating(opp[idx], s[idx])[0]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "rating": rating,
        "clamped": clamped,
        "ci95": [float(lo), float(hi)],
        "games": len(rows),
        "score": float(s.mean()),
        "mean_opponent_rating": float(opp.mean()),
        "resamples": resamples,
        "seed": seed,
    }


def tables(rows: list[dict[str, Any]], at: tuple[int, ...] = CURVE_AT) -> dict[str, Any]:
    """The reported, no-decision readings."""

    def wdl(sub: list[dict[str, Any]]) -> dict[str, Any]:
        c = Counter(r["score"] for r in sub)
        return {
            "games": len(sub),
            "w": c[1.0],
            "d": c[0.5],
            "l": c[0.0],
            "score": float(np.mean([r["score"] for r in sub])) if sub else None,
        }

    bands: dict[str, list] = {}
    for r in rows:
        if r["opponent_rating"] is not None:
            b = 100 * (r["opponent_rating"] // 100)
            bands.setdefault(f"{b}-{b + 99}", []).append(r)
    secs = [r["seconds_a_move"] for r in rows if r["seconds_a_move"] is not None]
    # Our rating after game k is the pre-game rating in game k+1's record.
    curve = {str(k): rows[k]["own_rating"] for k in at if k < len(rows)}
    return {
        "all": wdl(rows),
        "by_colour": {c: wdl([r for r in rows if r["colour"] == c]) for c in ("white", "black")},
        "by_opponent_band": {k: wdl(v) for k, v in sorted(bands.items())},
        "terminations": dict(Counter(r["termination"] for r in rows)),
        "plies_mean": float(np.mean([r["plies"] for r in rows])) if rows else None,
        "seconds_a_move_mean": float(np.mean(secs)) if secs else None,
        "seconds_a_move_max_game": float(max(secs)) if secs else None,
        "rating_after_game": curve,
        "opponents": dict(Counter(r["opponent"] for r in rows).most_common()),
    }


def fetch_lichess(user: str, speed: str) -> dict[str, Any]:
    """K1: Lichess's own rating for ``speed``, from the public API."""
    req = urllib.request.Request(
        f"https://lichess.org/api/user/{user}", headers={"Accept": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.load(resp)
    perf = data.get("perfs", {}).get(speed, {})
    return {
        "user": data.get("username", user),
        "title": data.get("title"),
        "speed": speed,
        "rating": perf.get("rating"),
        "rd": perf.get("rd"),
        "games": perf.get("games"),
        "provisional": perf.get("prov", False),
        "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--games", required=True, type=Path, help="Folder of lichess-bot PGN records")
    ap.add_argument("--user", required=True, help="The bot's Lichess username")
    ap.add_argument("--out", required=True, type=Path, help="Folder for the two JSON files")
    ap.add_argument("--speed", default="blitz", help="Lichess category (default blitz)")
    ap.add_argument("--include-casual", action="store_true", help="Keep casual games (smoke only)")
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-fetch", action="store_true", help="Skip K1 (no network)")
    args = ap.parse_args(argv)

    rows = read_games(args.games, args.user)
    done, unfinished = select(rows, args.speed, rated=not args.include_casual)
    if not done:
        print(f"no finished {args.speed} games for {args.user} in {args.games}", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "user": args.user,
        "speed": args.speed,
        "rated_only": not args.include_casual,
        "records_read": len(rows),
        "unfinished_excluded": [r["id"] for r in unfinished],
        "fit": fit(done, args.resamples, args.seed),
        "tables": tables(done),
        "games": done,
    }
    (args.out / "rating_fit.json").write_text(json.dumps(report, indent=1) + "\n")
    f = report["fit"]
    print(
        f"K2: {f['rating']:.0f} [{f['ci95'][0]:.0f}, {f['ci95'][1]:.0f}] over {f['games']} games, "
        f"score {f['score']:.3f} vs mean opponent {f['mean_opponent_rating']:.0f}"
        + (" (CLAMPED)" if f["clamped"] else "")
    )
    if not args.no_fetch:
        k1 = fetch_lichess(args.user, args.speed)
        (args.out / "rating_lichess.json").write_text(json.dumps(k1, indent=1) + "\n")
        print(
            f"K1: Lichess {args.speed} {k1['rating']} RD {k1['rd']} after {k1['games']} games"
            + (" (provisional)" if k1["provisional"] else "")
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
