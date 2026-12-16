# RUNLOG — lichess_a (E32 as a Lichess BOT, rated blitz against bots): not a strength measurement

**Run:** `runs/lichess/a`: E32 (`runs/p2_ac/e32/size_31892957/best.pt`, sha256 `a48b0b3c…a1ba`, config fingerprint
`036cd665…01da`) as a UCI engine on one CPU thread at 48 simulations a move, played by lichess-bot 2026.11.22.1 as
the BOT account `polylabs`: rated blitz at 3+2 and 5+3, bots only, no book, no tablebase, no resigning, no draw
offers. The engine ran from the detached worktree `~/Documents/dev/chess-lichess-a` at the registration commit.
**Pre-registration:** `PREREG-lichess_a.md` (`d8675c6`). Registered to stop at 200 games or 7 days.

**It played 35 games in 4 h 22 min of two sittings, each ended by this box freezing, and was not restarted after the
second. The seven days ran out on 2026-12-12 with 35 of 200 games. Two of the 35 were lost on time when the box
froze. By the registered rule the round is not a strength measurement, and no rating is published from it.**

Michael saw the verdict in the review of 15 December (`REVIEW-2026-12-15-strength.md`, "The rated run needs a
separate verdict"), which reached the same counts independently. This log is written on 2026-12-16.

---

## 1. Before launch

P1 held: on cpu the engine chose the ladder's move in 1,403 of 1,403 positions (`runs/bench/uci_parity_cpu_e32.json`).
Five casual smoke games (0 of 5 against bots rated 1,837 to 2,954) ended normally. Suite 1,416 passed, 6 skipped.

## 2. What ran

| | UTC | |
|---|---|---|
| Launch | 2026-12-05 19:57:07 | units `taz-lichess-bot`, `taz-lichess-watch` |
| First sitting | 20:00:19 – 23:51 | 31 games: 30 finished, one in progress |
| **Box froze** | 23:51:07 | the journal stops; power-cycled 2026-12-06 08:27. `bPqoT9tV` (Black against uSunfish-l7, 1560) was in progress and was lost on time |
| Relaunch | 2026-12-06 08:32:43 | by hand, the registered commands, the launch time kept |
| Second sitting | 08:33 – 09:01 | 4 games: 3 finished, one in progress |
| **Box froze again** | 09:01:04 | back up 09:04:34. `LvDiK8yT` (White against Chessiverse_Raak, 1689) was in progress, with 317 s on the bot's clock, and was lost on time |
| Not relaunched | | the bot stayed down; nobody looked until the review of 15 December |
| Window closed | 2026-12-12 19:57:07 | 35 rated games, 17.5% of 200 |

Lichess lists 35 rated blitz games for `polylabs` (read with the bot's key on 2026-12-16): the 34 records lichess-bot
wrote plus `LvDiK8yT`, whose record the freeze prevented. Lichess's export of it is `runs/lichess/a/recovered/LvDiK8yT.pgn`;
its export of `bPqoT9tV` was saved into `games/` on 2026-12-06. Every result here equals Lichess's. No game was aborted.

## 3. G — the games are games

- **G1 FAILED.** Two games were lost on time, both at a freeze of this box: 2 of 35, **5.7%**. Neither was the
  engine's doing: in all 35 games the bot's recorded clock never fell below its starting time (lowest margin 0.0 s),
  and it spent 0.93 s a move on average by the clocks, network included.
- **G2:** one restart (of three allowed). The registration's remedy for a reboot, a relaunch by hand, was applied
  after the first freeze and not after the second.
- No engine error, no illegal move. The bot log's only errors are four "opponent has played its 100 bot games today"
  refusals, each followed by another challenge.

## 4. K — the two readings (reported; neither is a rating of E32)

| | |
|---|---|
| Result | **1 win, 1 draw, 33 losses** (score 0.043) against 33 opponents, mean rating 2,065 |
| By colour | White 0 of 18; Black 1 win, 1 draw, 15 losses of 17 |
| The win and the draw | against Chessiverse_Ethan (1,543) and ai-con (1,692), both as Black |
| Against bots rated 1,500–1,699 | 1 win, 1 draw, 4 losses in 6 games |
| K1, Lichess's own figure | **1,696, RD 68**, read 2026-12-16 09:48 UTC (the review read the same on 15 December). The registered reading "right after the last game" was not taken. Lichess counts 34 games in it |
| K2, our fit | **1,316**, interval **[−1,000, 1,485]**: the lower end is the fit's floor, which is to say none |
| K1 against K2 | **disagree**: 1,696 lies outside K2's interval, 380 above its point |
| The curve | 3,000 at the start; 2,279 after six games; 1,811 after 25; 1,709 before the last game: still falling |
| Games | 104 plies on average; 33 ended normally (32 by mate, one draw), 2 on time |

## 5. The predictions

| Prediction | Outcome |
|---|---|
| K1 1,500–1,900, point about 1,700 | Lichess reads 1,696: inside, but not a settled figure (35 games, still falling) |
| RD at the end 45–70 | 68, after 35 games and ten idle days: not the quantity meant |
| K2 agrees with K1 within 100 | **failed**: 380 apart |
| G1 and G2 hold | **G1 failed** |
| Draws under 15% | held: 1 of 35 |
| Below 2,300 within 15 games | held: after six |

## 6. Decision

The registered third row: "G1 fails in more than 2% of games (≥ 5): not a strength measurement until the cause is
found; reported as measured, failed check first." The rate is 5.7%; the count in brackets, 2% of the full 200, was
not reached because the run stopped at 35. **The rate is the reading taken**, the stricter one. Under the other
reading the second row would apply (K1 and K2 disagree: both published, the gap stated), and the same two numbers
would stand in this log with the same warning: 35 games, an interval with no lower end, a rating still falling.
Either way **no rating of E32 is published**, and the README and the site say nothing new.

The cause is found and is not the engine: the box froze twice. Both times another project's Python job had the GPU
busy (74% and 97–99% in the minute before, by the sensor log) and the reset register did not show the thermal
trip of October and November. Why the box freezes under that load is not known.

Readings the table does not cover (unregistered):

1. **E32 at 48 simulations is far below this pool.** The 33 games that were played out gave 1.5 points. The review
   then measured two things on this box that say where the gap is: Stockfish 19 at one thread and 100,000 nodes beat
   the deployed E32 40–0, and E32 at 192 simulations beat E32 at 48 by 174–11 with 15 draws. A bot that ignores its
   clock gives away most of what a 3+2 game allows.
2. **A rated run cannot live on this box as it is.** It needs a host that stays up, units that come back by
   themselves after a reboot with the original deadline, and a standing watch, not one check-in.

A new rated round needs a new registration and a fresh count (the review lists the recovery tests it should pass
first). The account stays as it is: a BOT with 35 rated games.

## 7. Mechanics

- **The freezes.** 2026-12-05 23:51:07 and 2026-12-06 09:01:04; reset reason `0x00200800` after both (no thermal
  bit); before the first: CPU 89 °C, GPU 80 °C and 74% busy, swap full; before the second: GPU 97–99% busy, 9.2 GB
  of VRAM in use by a job that was not this project's.
- **The watch that was missing.** One check-in was scheduled, for 08:30 on 6 December. It found the first freeze,
  reconciled the games and relaunched. Nothing was scheduled after it, the session ended, and the second freeze,
  29 minutes later, went unseen for nine days.
- **An old unit at boot.** `taz-finisher@p2_w` and the four `taz-campaign@p2_w_*` units had stayed enabled since
  November. The finisher started at both boots; once the `gpu` tool's card number was fixed that morning it held the
  GPU on and off from 6 to 8 December re-doing p2_w's checks (no tracked record changed: every repetition was already
  logged and the verdicts are pure functions of them). All five were disabled on 2026-12-16.
- **Cost:** none.

## 8. Artefacts

`runs/lichess/a/`: `games/*.pgn` (34), `recovered/LvDiK8yT.pgn`, `rating_fit.json` (K2 and the tables, over all 35),
`rating_lichess.json` (K1), `config-rated.yml`, `watch.sh`, `launch_epoch`, `bot.log` (checked free of the key).
`runs/bench/uci_parity_cpu_e32.json`. The review's own reconciliation: `runs/review_20261215/reconciled/`.
