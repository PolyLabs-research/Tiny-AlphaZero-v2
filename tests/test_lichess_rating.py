"""PREREG-lichess_a's rating tool (scripts/lichess_rating.py) on records small enough to check by hand."""

from __future__ import annotations

import json

import numpy as np
import pytest

from scripts.lichess_rating import fit, main, read_games, select, tables
from tinyalphazero.gauntlet import anchored_rating


def _pgn(
    white: str,
    black: str,
    result: str,
    event: str,
    w_elo: int,
    b_elo: int,
    gid: str,
    utc: str,
    moves: str,
) -> str:
    return (
        f'[Event "{event}"]\n[White "{white}"]\n[Black "{black}"]\n[Result "{result}"]\n'
        f'[GameId "{gid}"]\n[UTCDate "2026.12.05"]\n[UTCTime "{utc}"]\n'
        f'[WhiteElo "{w_elo}"]\n[BlackElo "{b_elo}"]\n[TimeControl "180+2"]\n'
        f'[Termination "Normal"]\n\n{moves} {result}\n'
    )


CLOCKED = (
    "1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } "
    "2. Nf3 { [%clk 0:03:01] } 2... Nc6 { [%clk 0:02:58] } "
    "3. Bb5 { [%clk 0:03:02] } 3... a6 { [%clk 0:02:55] }"
)


@pytest.fixture
def folder(tmp_path):
    games = [
        ("bot", "a", "1-0", "rated blitz game", 1700, 1600, "g1", "10:00:00", CLOCKED),
        ("b", "bot", "1-0", "rated blitz game", 1800, 1680, "g2", "10:10:00", CLOCKED),
        ("bot", "c", "1/2-1/2", "rated blitz game", 1690, 1650, "g3", "10:20:00", CLOCKED),
        ("d", "bot", "0-1", "casual blitz game", 1500, 1700, "g4", "10:30:00", CLOCKED),
        ("bot", "e", "*", "rated blitz game", 1700, 1700, "g5", "10:40:00", "1. e4"),
        ("bot", "f", "1-0", "rated rapid game", 1500, 1500, "g6", "10:50:00", CLOCKED),
        ("x", "y", "1-0", "rated blitz game", 1500, 1500, "g7", "11:00:00", CLOCKED),
    ]
    for g in games:
        (tmp_path / f"{g[6]}.pgn").write_text(_pgn(*g))
    return tmp_path


def test_rows_are_from_the_bots_side(folder):
    rows = read_games(folder, "Bot")  # usernames compare without case
    assert [r["id"] for r in rows] == ["g1", "g2", "g3", "g4", "g5", "g6"]  # g7 is not ours
    g1, g2, g3 = rows[:3]
    assert (g1["colour"], g1["opponent_rating"], g1["own_rating"], g1["score"]) == (
        "white",
        1600,
        1700,
        1.0,
    )
    assert (g2["colour"], g2["opponent_rating"], g2["own_rating"], g2["score"]) == (
        "black",
        1800,
        1680,
        0.0,
    )
    assert g3["score"] == 0.5
    assert g1["plies"] == 6 and g1["rated"] and g1["speed"] == "blitz"


def test_seconds_a_move_from_clocks(folder):
    rows = read_games(folder, "bot")
    # White: 3:00 -> 3:01 -> 3:02 with +2: spent 1 s each.  Black: 3:00 -> 2:58 -> 2:55: 4 s and 5 s.
    assert rows[0]["seconds_a_move"] == pytest.approx(1.0)
    assert rows[1]["seconds_a_move"] == pytest.approx(4.5)


def test_select_keeps_finished_rated_games_of_the_category(folder):
    rows = read_games(folder, "bot")
    done, unfinished = select(rows, "blitz", rated=True)
    assert [r["id"] for r in done] == ["g1", "g2", "g3"]
    assert [r["id"] for r in unfinished] == ["g5"]
    done_c, _ = select(rows, "blitz", rated=False)
    assert [r["id"] for r in done_c] == ["g1", "g2", "g3", "g4"]


def test_fit_is_the_anchored_rating_with_a_seeded_interval(folder):
    done, _ = select(read_games(folder, "bot"), "blitz", rated=True)
    a = fit(done, resamples=500, seed=0)
    b = fit(done, resamples=500, seed=0)
    assert a == b
    expect, clamped = anchored_rating(np.array([1600, 1800, 1650.0]), np.array([1.0, 0.0, 0.5]))
    assert a["rating"] == pytest.approx(expect) and not clamped
    assert a["ci95"][0] <= a["rating"] <= a["ci95"][1]
    assert a["games"] == 3 and a["score"] == pytest.approx(0.5)


def test_tables_curve_reads_the_next_records_pre_game_rating(folder):
    done, _ = select(read_games(folder, "bot"), "blitz", rated=True)
    t = tables(done, at=(1, 2, 5))
    assert t["rating_after_game"] == {"1": 1680, "2": 1690}  # after game 1 = g2's header; no game 6
    assert t["all"] == {"games": 3, "w": 1, "d": 1, "l": 1, "score": 0.5}
    assert t["by_colour"]["black"]["l"] == 1
    assert t["by_opponent_band"]["1600-1699"]["games"] == 2


def test_main_writes_the_fit_without_network(folder, tmp_path):
    out = tmp_path / "out"
    assert (
        main(
            [
                "--games",
                str(folder),
                "--user",
                "bot",
                "--out",
                str(out),
                "--no-fetch",
                "--resamples",
                "200",
            ]
        )
        == 0
    )
    rep = json.loads((out / "rating_fit.json").read_text())
    assert rep["fit"]["games"] == 3 and rep["unfinished_excluded"] == ["g5"]
    assert not (out / "rating_lichess.json").exists()
