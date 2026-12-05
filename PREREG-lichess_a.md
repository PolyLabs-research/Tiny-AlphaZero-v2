# Pre-registration — lichess_a: E32's rating as a Lichess BOT, rated blitz

**Written before launch. Not edited after, except by dated addendum.**

> **STATUS: REGISTERED 2026-12-05** (see Sign-off), at Michael's word ("Go", 2026-12-05), the three open
> choices taken as drafted. Nothing under this file has run. The smoke games named in Sign-off tested the set-up in
> casual games, which carry no rating; they are not part of any measurement here.

**Amendment policy.** As PREREG-p2_h: a rule may be added after launch only for a measurement that has not yet
produced data, by dated addendum; never added, weakened or reworded for one already taken.

---

## The question

p2_x and p2_y put an older network (`p2_w_quarter_down/0010`) on the CCRL scale and could not settle one number:
1,674 against Stockfish's `UCI_Elo`, 1,347 against three classical engines (RUNLOG-p2_x, RUNLOG-p2_y). The standing
network is now E32 (RUNLOG-p2_ac: 0.528 against `stockfish:5`, where `p2_w_quarter_down/0010` scored 0.381), and it
has no outside rating at all. Michael asked for a public benchmark (2026-11-04) and set up the Lichess account
`polylabs` (upgraded to BOT 2026-12-05 at his word).

**What blitz rating does E32 earn on Lichess, playing rated games against other bots at its ladder configuration
(48 simulations a move)?**

This round trains nothing. It plays one checkpoint in one rating pool and reads two numbers.

## Contract

| | |
|---|---|
| Checkpoint | **`runs/p2_ac/e32/size_31892957/best.pt`** (sha256 `a48b0b3c…a1ba`), the standing network (RUNLOG-p2_ac). Config: **`runs/p2_w_quarter_down/config.yaml`** (fingerprint `036cd665…01da`), the config every E32 measurement used (`runs/p2_ac_driver.sh`, `CFG`); E32's folder has no `config.yaml` of its own |
| The network as an engine | `scripts/uci_engine.py --device cpu --threads 1`: the evaluation profile, **48 simulations a move whatever the clock** (clock fields are ignored), fp32 on one CPU thread, about **0.54 s a move** on this box. Wrapper `~/Documents/dev/lichess-bot/engines/e32` |
| Parity with the ladder (P1) | `scripts/uci_parity.py` on E32, cpu, 10 openings × 2 colours against `stockfish:5` at 10,000 nodes → `runs/bench/uci_parity_cpu_e32.json`. Measured at draft (2026-12-05): **1,403 / 1,403 moves identical**, 0.527 s a move over UCI. The gate is every move identical, as p2_x's cpu figure (1,108 / 1,108) |
| Platform | lichess-bot **2026.11.22.1** (commit `a31b965`, cloned to `~/Documents/dev/lichess-bot`, its own venv), config `config-rated.yml` (sha256 `2dd71189…4954`; copy committed as `runs/lichess/a/config-rated.yml`). The key is read from `~/.config/lichess-bot/token` at start and is in no config, log or commit |
| Nothing but the network | Polyglot book, online books (chessdb, Lichess explorer, cloud analysis), online and local tablebases: **all off**. **No resigning, no draw offers or acceptance**: every game ends by the rules, by flag, or by the opponent resigning or abandoning. Pondering off. No takebacks |
| Account | `polylabs`, BOT, created 2026-11-19, no rated game before this round (Lichess started its ratings at 3000, RD 500) |
| Rating pool | **Rated blitz only**, standard chess. Lichess rates each category separately; this round reads the blitz rating |
| Time controls | **3+2 and 5+3** (matchmaking picks base 180 or 300 s and increment 2 or 3 s at random). The engine cannot be short of time at these: in the smoke games its clock never fell below its starting time |
| Opponents | **Bots only.** lichess-bot's matchmaking challenges online bots whose blitz rating is within **± 300 of our current rating**, one game at a time. Incoming challenges are accepted only from bots, rated, blitz, base 180–300 s, increment 2–3 s; every other challenge is declined. The first games, while the rating falls from 3000, are against strong bots; they stay in the data |
| Stop | After **200 rated blitz games** have finished (aborted games excluded), or **7 days** from launch, whichever first; the game in progress at the stop finishes. Lichess allows a bot 100 games a day against bots, so 200 games take at least two days |
| Code | lichess-bot starts a **fresh engine process for every game**, so the engine runs from a separate git worktree of this repo checked out at the registration commit (`~/Documents/dev/chess-lichess-a`, detached), with its own `.venv` link; edits on `main` during the round cannot reach it. The wrapper `engines/e32` points there |
| Where | this box: `systemd-run --user --unit taz-lichess-bot` (`Restart=on-failure`; `KillSignal=SIGINT` with `quit_after_all_games_finish`, so a stop lets the running game finish), and the watcher unit `taz-lichess-watch` (`runs/lichess/a/watch.sh`), which counts finished rated blitz records in `runs/lichess/a/games/` every minute and at 200, or 7 days after `runs/lichess/a/launch_epoch`, runs `systemctl --user stop` (a stop, not a signal, so the restart rule cannot bring the bot back). One CPU core, only while the engine thinks; no GPU. A reboot of the box ends both transient units; they are relaunched by hand with the same commands and the restart is listed under G2 |
| Cost | $0. No pod |

## Registered expectations

### P1 — the engine is the ladder's network
Measured at draft (Contract). On cpu the two paths compute in fp32; any disagreeing move is a fault in the wrapper
and blocks registration.

### G — the games are games
- **G1:** the network loses no game on time, by disconnection, or by an engine error or illegal move. Any such game
  stays in the data as Lichess scored it and is listed.
- **G2:** the bot process restarts at most 3 times; each restart is listed with its cause.
- Aborted games (Lichess aborts a game with no first move) are not games: counted, listed, excluded.

### K1 (primary) — Lichess's own number
**Lichess's blitz rating and rating deviation (RD) for `polylabs` after the last game**, read from the public API
(`/api/user/polylabs`) and saved to `runs/lichess/a/rating_lichess.json`. This is the public headline: **"Lichess
BOT blitz R (± 2·RD), N rated games, 48 simulations a move"**. Lichess's Glicko-2 weighs recent games more and
started from 3000; the RD says how settled it is.

### K2 — our own fit from the same games
The maximum-likelihood rating over every rated game, against each opponent's **pre-game** blitz rating from the
game record, draws as half points (`tinyalphazero.gauntlet.anchored_rating`), with a 95% percentile interval
resampling games (10,000 resamples, seed 0) → `runs/lichess/a/rating_fit.json`. K1 and K2 **agree** if K1's point
lies inside K2's interval.

### Reported, no decision
Wins, draws and losses by colour and by opponent-rating band (100-point bands); terminations; plies; the
network's seconds a move; the rating after games 25, 50, 100, 150, 200 (the curve from 3000); opponents' names and
counts. Beside K1: E32's ladder reading (0.528 at `stockfish:5`) and the p2_x/p2_y CCRL readings of the older
network, as context only.

## Predictions (written before launch)

- **K1: 1,500–1,900, point about 1,700.** Reasoning, not a measurement: the older network sat at 1,347–1,674 on the
  CCRL scale; E32 scores 0.528 where it scored 0.381 against `stockfish:5`, roughly +100 Elo; Lichess's pool and
  CCRL's are different scales with no fixed offset. The smoke games: 0 / 4 against bots rated 1,837–2,954.
- K1's RD at the end 45–70.
- **K2 agrees with K1**, within 100 points.
- G1 and G2 hold. Draws under 15% of games (no draw offers; bot games draw by repetition or material).
- The rating falls below 2,300 within the first 15 games.

## Decision rules

| K1 vs K2 | G | Decision |
|---|---|---|
| agree | hold | **Published as measured**: "Lichess BOT blitz R ± 2·RD (N games)" in RUNLOG-lichess_a, the README and the site, with the game records and both JSON files committed. Whether the bot stays online afterwards is Michael's call |
| disagree | hold | **Both published**, Lichess's figure first because it is the one anyone can check, with K2 beside it and the gap stated; the RUNLOG says which way the gap points (the 3000 start pulls Glicko's figure up only while RD is large) |
| any | **G1 fails in more than 2% of games (≥ 5)** | **Not a strength measurement** until the cause is found; reported as measured, failed check first. Replay needs an addendum and a fresh count |

## Measurement protocol

```bash
# 1. The locked code: a detached worktree at the registration commit (the commit that adds this file's Sign-off).
git worktree add --detach ~/Documents/dev/chess-lichess-a <registration sha>
#    engines/e32-a runs ~/Documents/dev/chess-lichess-a/scripts/uci_engine.py with PYTHONPATH=<worktree>/src, which
#    goes ahead of the editable install (that points at main's src); checked once before launch:
#    PYTHONPATH=<worktree>/src .venv/bin/python -c 'import tinyalphazero; print(tinyalphazero.__file__)'
# 2. Launch (the epoch first; the watcher reads it):
date +%s > runs/lichess/a/launch_epoch
systemd-run --user --unit=taz-lichess-bot -p KillSignal=SIGINT -p TimeoutStopSec=1200 -p Restart=on-failure \
    -p WorkingDirectory=$HOME/Documents/dev/lichess-bot \
    $HOME/Documents/dev/lichess-bot/run-bot.sh config-rated.yml $HOME/Documents/dev/chess/runs/lichess/a/bot.log
systemd-run --user --unit=taz-lichess-watch $HOME/Documents/dev/chess/runs/lichess/a/watch.sh 200 604800
# 3. After the stop (K1 read once, right after the last game):
.venv/bin/python scripts/lichess_rating.py --games runs/lichess/a/games --user polylabs --out runs/lichess/a
# Committed at close: runs/lichess/a/{games/*.pgn, rating_fit.json, rating_lichess.json, config-rated.yml,
# watch.sh, launch_epoch, bot.log (checked key-free)}, runs/bench/uci_parity_cpu_e32.json, RUNLOG-lichess_a.md
```

`scripts/lichess_rating.py` (tests: `tests/test_lichess_rating.py`): reads every PGN in the folder, keeps finished
rated blitz games, takes each opponent's pre-game rating from the opponent side's `WhiteElo`/`BlackElo` header,
fits K2, fetches K1, and writes both files and the reported tables.

## What would make lichess_a uninterpretable

**A bot pool, not a human one.** Lichess's bots play mostly each other; their ratings are not on the human scale
and need not match it. The headline says "BOT blitz" for that reason.

**Opponents are not fixed.** Each bot's strength depends on its owner's engine, settings and hardware, and can
change during the round; their ratings are what Lichess says at game time. K2 takes them as given.

**The 3000 start.** Glicko-2 handles it through a large RD, and the first games are against strong bots that the
network loses to. K2 is barely moved by those games; K1 has forgotten them once RD is small.

**One configuration.** 48 simulations a move whatever the clock, as every ladder number. A blitz rating says how
strong this configuration is, not how strong the network would be with the time its opponents use.

## Choices settled at sign-off

Michael took all three as drafted: blitz only at 3+2 and 5+3; bots only; stop at 200 games or 7 days.

## Sign-off

**Registered 2026-12-05** at Michael's word ("Go"), the three choices as drafted. The registration commit is the one
that adds this paragraph; the engine runs from the detached worktree `~/Documents/dev/chess-lichess-a` at it.

Checked on this box before the commit: `make lint` passes; the full suite passes (1,416 passed, 6 skipped), with
`tests/test_lichess_rating.py` and the `runs/lichess/a` rows of `MUST_REACH`. P1 on cpu 1,403 / 1,403
(`runs/bench/uci_parity_cpu_e32.json`). lichess-bot 2026.11.22.1 (`a31b965`); `config-rated.yml` sha256
`2dd71189ab86fcb7879fce3aa788a0eebed30db6798d1a7586d022120a7c4954`.

Smoke, 2026-12-05 (casual, carries no rating, not part of this round): 5 blitz games against bots rated 2,804,
2,787, 2,954, 1,837 and 1,979; all five lost, all ended normally (no flag, no error), and the engine's clock never
fell below its starting time. Records: `runs/lichess/smoke/games/`.
