# RUNLOG — p2_ae (fresh self-play from E32: 8,845,607 positions, labelled and added to S17's data)

**Run:** `runs/p2_ae`. E32 (`runs/p2_ac/e32/size_31892957/best.pt`, sha256 `a48b0b3c…a1ba`) played itself under the start's
config (fingerprint `036cd665…01da`), `scripts/selfplay_generate.py`, seed 5, chunks 0–179 of 512 games: **92,160 games,
10,289,016 positions**, on six secure RTX 4090 pods (pod k chunks 30k … 30k+29, 40 actor processes). Pool 4: 8,845,607 of
the 9,827,822 distinct positions not in D1, the held-out ring or pools 1–3. Labelled by Stockfish 16 at 100,000 nodes,
multipv 5, on RTX 4090 pods (six slices of pool 4; several relaunched, §7); the ring built here. Arms by
`scripts/distill_curve.py` from `p2_w_quarter_down/0010`, lr 2e-5, batch 1,024, patience 4, seed 4: **F26** = S17's
16,845,607 rows + the fresh 8,845,607 (25,691,214); **F17** = E8's 8,000,000 + the fresh 8,845,607 (S17's size and draws).
Then 24 skill-5 reps each of F26, F17 and S17 in interleaved blocks of 12, both arms' suite rows, five verdicts. Run
2026-11-20 11:30 to 2026-11-22 22:53 UTC, driven by `runs/p2_ae_driver.sh` as the transient user unit `taz-p2ae` (three
versions and five starts: §7). **Pre-registration:** `PREREG-p2_ae.md` (draft `02d8a61`, registered `dc0d08f`). Every
verdict below was registered before it was measured, except where marked.

**Verdict: the registered second row, "no measurable gain from 8.85M more self-play at 25.7M rows". K1: F26 − S17 at
skill 5, −0.0127 [−0.0294, +0.0041] (F26 0.5068, S17 0.5195, 24 interleaved reps each): the interval includes zero. K2
passes: F26 solves 196 of 200 mate-in-2 positions (the most yet), F17 192 (floor 183). L holds. K3, reported under this
row: F17 − S17 −0.0392 [−0.0554, −0.0226], entirely below zero: in place of the older self-play, E32's positions trained
a weaker network. Reported: F26 − F17 +0.0265 [+0.0109, +0.0413]; F26 − E32 −0.0212 [−0.0378, −0.0047] (E32's reps on
file, not interleaved); S17's drift since p2_ad +0.0039 [−0.0101, +0.0178]. E32 stays the standing network. p2_af is a
training-side change, Michael's choice: the selection rule (patience on the self-play held-out ring, or a fixed sample
budget) or the 2e-6 step-down. Both fresh-data arms stopped well short of S17's training length (§3). Pods cost about
$50.9 against $74.76 at worst; about $15 of it was lost when labels went unpulled during an 11.7 h stall of this session
with the driver stopped (§7).**

---

## 1. Before launch

Michael chose the data after p2_ad ("fresh E32 self-play", 2026-11-19). The tooling is `911edcf`: `tinyalphazero.generate`
(chunk `c` = `wave_specs(chunk_seed(seed, c), 512, …)`, the network against itself, rows tagged with their chunk,
resumable through `state.json`) and `scripts/selfplay_generate.py`; tests show resuming, splitting chunks between
machines and the number of actor processes store byte-identical rows. A 16-game local smoke of E32 played 110.1 plies a
game. Pooling from only the boards, outcomes and tags is byte-identical to pooling from the full ring (checked on the
smoke ring), so each generation pod returned about 190 MB. The draft is `02d8a61`; Michael's "ok given, go" came on
2026-11-19 but the session dropped before the registration commit, which is `dc0d08f` (2026-11-20, nothing had run or
been spent). Before it, a test of the L1 check's hash found 2 collisions among 2,000,000 distinct positions (a linear
polynomial hash); it was replaced by a splitmix64-mixed hash with every hit confirmed byte for byte (4,000,000 distinct
positions, 4,000,000 hashes; planted repeats found).

## 2. L — the data

**Generation** (`runs/p2_ae/gen{0..5}/state.json`, `provenance.json`, `generate.jsonl`, `job.log`): each pod played its 30
chunks with E32 under the registered config and seed.

| pod | chunks | positions | play time | simulations a second | plies a game |
|---|---|---|---|---|---|
| gen0 | 0–29 | 1,716,241 | 3.44 h | 8,265 | 111.7 |
| gen1 | 30–59 | 1,715,675 | 2.56 h | 8,948 | 111.7 |
| gen2 | 60–89 | 1,716,081 | 2.52 h | 9,093 | 111.7 |
| gen3 | 90–119 | 1,716,467 | 2.50 h | 9,171 | 111.7 |
| gen4 | 120–149 | 1,714,137 | 2.37 h | 9,632 | 111.6 |
| gen5 | 150–179 | 1,710,415 | 2.71 h | 8,604 | 111.4 |

92,160 games: 55,912 checkmates, 15,586 resignations, 15,002 at the 160-ply cap, 3,972 draw claims, 1,688 other draws.
With 40 actor processes the pods ran about twice the simulations a second of the 20-process training pods (4,300).

**L1 holds** (`runs/p2_ae/pool_l1_check.txt`, by `runs/p2_ae_l1_check.py`, run by the driver after pool 4 and before any
label was bought): every generation ring's state and provenance as registered; pool 4 holds 8,845,607 rows, 8,845,607
distinct positions (keys `tokens[:70]`), tags 0–179; none shared with D1 (475,696), the held-out ring (5,000), pool 1
(3,524,304), pool 2 (4,000,000) or pool 3 (23,892,957), each checked by hash with no hits. `pool.json`: 9,827,822
available of 10,289,016 (per ring about 11,400 repeats within a game, 52,000 book/start/suite or excluded positions, and
5,000–19,000 duplicates of earlier rings). The check file lacks its last line, "L1 CHECK PASSED", which the script
printed after writing the file (the driver's console log has it, line 1113); every line in the file is a pass.

**Labels:** every one of the 8,845,607 rows labelled exactly once across the shards (checked before the build: no row
missing, none twice). **L2 holds** (`runs/p2_ae/teacher/teacher.json`): 8,845,607 rows; D1's outcome model (a 303.35,
s 367.36, `fitted_here` false); Stockfish 16, 100,000 nodes, multipv 5, temperature 50 cp; `legals_from_boards` true;
the build labelled nothing itself (17 s of labelling time, the scan). F26's `result.json` 25,691,214 rows, F17's
16,845,607.

## 3. C — the teacher measure (reported)

| | best held-out CE | samples at best | stopped at | top-1 | value MSE | probe CE |
|---|---|---|---|---|---|---|
| **F26** | 2.1821 | 33.0M | 34.0M (patience) | 0.3908 | 0.0275 | 2.1770 |
| **F17** | 2.1994 | 19.5M | 20.5M (patience) | 0.3826 | 0.0297 | 2.1928 |
| S17 (p2_ad) | 2.1770 | 44.0M | 45.0M | 0.3884 | 0.0275 | 2.1721 |

At matched samples (unregistered; F17 draws S17's slots):

| samples | S17 | F17 | F26 |
|---|---|---|---|
| 4M | 2.2304 | 2.2296 | 2.2302 |
| 8M | 2.2190 | 2.2200 | 2.2188 |
| 12M | 2.2122 | 2.2111 | 2.2120 |
| 16M | 2.2050 | 2.2052 | 2.2035 |
| 20M | 2.2012 | 2.2002 | 2.1993 |
| 24M | 2.1962 | — | 2.1933 |
| 32M | 2.1872 | — | 2.1843 |

**On the held-out ring the fresh data was never behind:** F17 tracked S17 to within 0.001 and F26 ran below it from 16M
samples. They stopped earlier because they stopped improving on that ring sooner: F17's last six measurements
2.2012–2.1994, F26's 2.1821–2.1832, while S17 kept setting new bests to 44M. Neither arm reached its cap.

## 4. K — skill 5

The instrument as registered: `eval_reps.py run --anchor stockfish:5 --config runs/p2_w_quarter_down/config.yaml`, the
100-opening book, 200 games a rep, 48 simulations a move; verdicts by per-opening rep-means with a paired bootstrap over
the 100 openings (10,000 resamples, seed 0). Blocks of 12 in the order F26, F17, S17, F26, F17, S17.

### K1 (primary) — F26 against S17, 24 reps each
**−0.0127 [−0.0294, +0.0041]**, se 0.0086 (`p2ae_verdict_f26_vs_s17.json`): F26 0.5068 against S17 0.5195. **Includes
zero.** Re-run to a scratch file, byte-identical. All 24 rep files of each arm are on that arm's `best.pt` against
`stockfish_s5`, 4,800 games an arm.

### K2 — mate-in-2
**F26 196 of 200, F17 192** (`f26_ladder.jsonl`, `f17_ladder.jsonl`): **K2 passes** for both. F26 fails only `mate2_124
126 129 196`; F17 fails `091 124 126 127 128 129 138 196`. Mate-in-3: F26 171, F17 170 (S17 169, E32 171).

### K3 — F17 against S17, 24 reps each
**−0.0392 [−0.0554, −0.0226]**, se 0.0084 (`p2ae_verdict_f17_vs_s17.json`): F17 0.4803. **Entirely below zero.**
Byte-identical on re-run. Under K1's second row it decides nothing; it is reported.

### Reported, no decision
| comparison | difference | interval | |
|---|---|---|---|
| F26 − F17 | +0.0265 | [+0.0109, +0.0413] | above zero |
| F26 − E32 | −0.0212 | [−0.0378, −0.0047] | below zero (E32's reps from p2_ac, not interleaved) |
| S17 now − S17 in p2_ad | +0.0039 | [−0.0101, +0.0178] | includes zero: the instrument held over four days |

Blocks (unregistered): F26 0.5023 then 0.5112, F17 0.4821 then 0.4785, S17 0.5200 then 0.5190.

## 5. The predictions

| prediction (written before launch) | result | |
|---|---|---|
| L holds | holds | held |
| Generation 3–5.5 h a pod, 100–115 positions a game | 2.4–3.4 h of play, 111.6 | **missed** (faster); positions held |
| Six rings offer at least 8,845,607 after the exclusions (about 10M raw) | 9,827,822 of 10,289,016 | held |
| C: F26's held-out CE 2.165–2.178 | 2.1821 | **missed** (higher) |
| C: F17's 2.170–2.185 | 2.1994 | **missed** (higher) |
| C: both stop on patience before the cap | 34.0M and 20.5M samples | held |
| K1 point +0.01 to +0.05 | −0.0127 | **missed** |
| K1's interval excludes zero, about 60% | includes zero | **missed** |
| K2 passes for both (188–196) | 196, 192 | held |
| K3 point −0.01 to +0.03; includes zero more likely than not | −0.0392, below zero | **missed** |
| F26 − E32 +0.01 to +0.06 | −0.0212 | **missed** |
| S17's drift within ±0.02 | +0.0039 | held |

## 6. Decision

Per the table's second row (L holds; K1 includes zero; K2 passes for both): **no measurable gain from 8.85M more self-play
at 25.7M rows. E32 stays the standing network. Before more data, a training-side change, Michael's choice: the selection
rule (patience on the self-play held-out ring, or a fixed sample budget) or the 2e-6 step-down after the protocol.**

Readings the table does not cover (all unregistered):

1. **The selection rule now looks like the binding constraint.** Three times an arm with data unlike S17's stopped far
   earlier than S17 (H17 20.75M, F17 20.5M, F26 34.0M against S17's 45.0M) and played worse. In this round the stop did
   not follow a worse held-out curve: the fresh-data arms were level with S17, or better, at every matched point, and
   then made no new best for four measurements (1M samples) while S17 kept improving slowly. Patience of four
   250,000-sample measurements is short beside the held-out ring's noise. The skill comparisons are between checkpoints
   trained 20–34M samples and one trained 44M. A fixed sample budget, or a longer patience, would separate source from
   training length; that is p2_af's candidate change, one round's single change.
2. **Held-out cross-entropy does not rank sources by strength.** At 20M samples H17, F17 and S17 fitted the ring within
   0.002 of each other, and their checkpoints played 0.0301 and 0.0392 apart. The ring ranks training progress within a
   source, not between sources.
3. **Fresh self-play is not worthless:** F26 beats F17 by +0.0265 with the older self-play added back, and solves the
   most mate-in-2 positions of any network. Whether it adds anything over S17 needs the training-length question
   answered first.

The open list, carried forward: p2_af (the selection rule, or the 2e-6 step-down; Michael's choice); a gauntlet of the
standing network (p2_z) or a Lichess bot account (setup waiting on Michael: the account, its token, his OK to install the
client); per-source loss weights; the calibration sample; the runner logging an engine's exception.

## 7. Mechanics

- **Generation pods** (secure RTX 4090, $0.89/h, 64 vCPU each, capacity scarce throughout):

  | pod | launched | job | pulled |
  |---|---|---|---|
  | gen3 `8ylyqj7sztwdqu` | 11-20 11:43 | 11:44 | 14:22 |
  | gen2 `wut4je6li2wi43` | 13:33 | 13:35 | 16:15 |
  | gen4 `2sb3o5llxn7oaw` | 13:59 | 14:09 | 16:46 |
  | gen0 `o61v213v7n5zlz` | 14:46 | 14:58 | 18:28 |
  | gen5 `5v6uf46s5qhbtp` | 15:06 | 15:14 | 18:08 |
  | gen1 `s7cl2zx2zd9f83` | 18:29 | 18:31 | 21:09 |

  Before these, staging failed on three pods (gen5 `2tdzjkgzalh0ua`, gen4 `p6mdd7trvf4i92`, gen0 `zih95twgjk1jug`): RunPod's
  API now and then answers a live pod with no SSH endpoint, and the first driver neither retried staging nor relaunched a
  slice, and started pulling only once every launch had resolved. It was stopped at 13:03 (gen3 kept playing) and
  restarted at 13:06 as version 2 (`runs/p2_ae_driver.v1.sh` kept): staging retried three times, up to three pods a slice,
  monitoring at once, and PULLED written only when the pulled files' sha256 match the pod's. Every later pod staged.
- **Labelling, first wave** (11-20 21:21–23:27): parts 0, 1, 3, 4, 5 launched; part 2 found no capacity. Parts 0 and 4 landed
  on one host (load average about 195, `AMD EPYC 7702`) and fell to about 20 rows a second each; parts 1 and 3 ran
  180–200. At 23:50 the driver was stopped to relaunch parts 0 and 4. **The session then stalled for 11.7 hours with the
  driver stopped**: nothing pulled the running pods after about 23:40, and every first-wave pod ran to its 5-hour deadline
  and deleted itself. Kept: 2,525,831 labelled rows (part 0 786,267, part 1 1,022,985, part 3 589,265, part 4 113,359,
  part 5 13,955); the rest of the first wave's work was lost. Labels are deterministic (one thread, fixed nodes), so the
  relabelled rows are the rows that would have been pulled.
- **Labelling, second wave** (driver version 3 from 11-21 11:37, `runs/p2_ae_driver.v2.sh` kept): a relaunched slice stages
  its labelled shards (the labeller skips every row a shard holds and appends the rest), and a lost pod is relaunched
  automatically, three times a slice. Part 0 `jcxxkej70nqcow` 12:38–13:57 (labelled its remaining 688,001 at about 200 a
  second; the slice then held each of its 1,474,268 rows once); part 1 `7y6lk2fh2ix1k0` 15:42–16:59; part 4 `gj41t9n46x7amz`
  15:51–18:01; part 3 `gdkno37ocfddin` 16:00–18:31; part 5 `gf2loea27yadtp` failed staging and was replaced by
  `ydkalcvsgzkif3` 16:37–20:12. Part 2 found no capacity in 72 tries and gave up at 17:40; the driver exited at 20:22 with
  nothing else pending. A restart at 17:50 failed silently (a `systemctl stop` of the already exited unit broke the
  command chain) and was only seen at 23:26, after another session gap; restarted alone at 23:27, part 2 `3580g16xg0dcv9`
  23:27–02:09 on 11-22.
- **Here:** the ring built 02:19–02:35; F26 trained 02:35–08:51, F17 08:51–12:09; reps 12:09–22:50; suite rows and verdicts
  by 22:53:47 ("p2_ae complete"). Each step under `gpu hold --by tinyalphazero`. No commit went to `main` while a unit ran.
- **Cost:** the balance read $14.16 at registration and $13.25 at the end, with one automatic top-up (inferred as $50 from
  the jump $12.83 → $59.19 between 12:58 and 15:01 on 11-20): **about $50.9**, against about $35–45 expected and $74.76
  worst. By pod-hours at $0.89: generation about 17.8 h ($15.8, of which $0.2 the three failed stagings), the first
  labelling wave 25 h ($22.3), the second wave about 14.1 h ($12.6). Without the stall the labels would have cost about
  $20.
- **Lessons:** never stop a driver whose pods wait on its pulls unless it restarts in the same command; restart with a
  standalone `systemd-run`, not chained after a stop; wall time between this session's steps can be hours.
- **The box** stayed up throughout.

## 8. Artefacts

| file | what |
|---|---|
| `runs/p2_ae/gen{0..5}/state.json`, `provenance.json`, `generate.jsonl`, `job.log`, `replay/meta.json` | each generation pod's chunks, rows, inputs and per-chunk statistics |
| `runs/p2_ae/pool/pool.json`, `pool/meta.json`, `pool_l1_check.txt` | pool 4's sources, counts and fields; L1 checked independently |
| `runs/p2_ae/teacher/teacher.json`, `teacher/meta.json` | the ring's settings, outcome model and provenance (L2) |
| `runs/p2_ae/{f26,f17}/size_*/result.json`, `log.jsonl` | each arm's best measurement and every measurement (C) |
| `runs/p2_ae/{f26,f17,s17}_sf5_{a,b}/reps_best_r{1..12}.jsonl` | the reps, in blocks (K1, K3) |
| `runs/p2_ae/{f26,f17}_ladder.jsonl` | each arm's suite row (K2) |
| `runs/p2_ae/p2ae_verdict_{f26_vs_s17,f17_vs_s17,f26_vs_f17,f26_vs_e32,s17_drift}.json` | K1, K3 and the reported comparisons |
| `runs/p2_ae/gen*/replay/*.dat`, `pool/*.dat`, `teacher/*.dat`, `teacher_labels/`, `pool_stage/`, `pods/`, `*/best.pt` | the rings, the pool, the labels, staging copies, pod markers, checkpoints (ignored) |
| `runs/p2_ae_driver.sh` (+ `.v1.sh`, `.v2.sh`), `runs/p2_ae_l1_check.py`, `runs/p2_ae_driver.console.log` | the unit's scripts and console (untracked) |
