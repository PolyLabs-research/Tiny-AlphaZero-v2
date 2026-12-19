# Pre-registration — p2_ah: how far a longer budget goes (264M and 396M samples), on pods

**Written before launch. Not edited after, except by dated addendum.**

> **STATUS: REGISTERED 2026-12-19** (see Sign-off), at Michael's word. Nothing under this file has run.
> Michael asked for this round after seeing p2_ag's verdict ("Seen, go with your recommendation on both",
> 2026-12-19; the recommendation was "both seeds from the saved 132M states to 264M and 396M, about $19–20, with a
> stronger Stockfish rung registered first").

**Amendment policy.** As PREREG-p2_h: a rule may be added after launch only for a measurement that has not yet
produced data, by dated addendum; never added, weakened or reworded for one already taken.

---

## The question

p2_ag ran p2_af's recipe to 132,000,768 samples and kept the state at 44M, 88M and 132M. Every step was shown for
both seeds: twice the budget beat p2_af's by +0.079 and +0.059, and three times beat twice by +0.029 and +0.040.
B3 (seed 3 at 132M) is the standing network at 0.649 against Stockfish skill 5, and the registered reading was
"still climbing at three times" (RUNLOG-p2_ag). Held-out cross-entropy was at its minimum when the budget ended
(2.1214 and 2.1235) and stood within 0.005 of the cross-entropy on training rows, as it had at 44M and 88M: after
4.14 passes nothing says the network is memorising its rows.

**Does six times p2_af's budget (264,000,512 samples) make a stronger network than three times, and does nine times
(396,000,256) make a stronger one than six, by play, for both seeds?**

The one change is the budget. Start, data, learning rate, batch, sampler and the keep-the-final-state rule are
p2_ag's. 264M is 8.3 passes over the 31,892,957 rows and 396M is 12.4, so the answer can be "no" at either step:
earlier rounds found that teacher rows repeated too often cost skill (p2_v; the DIAG's smallest ring).

## Contract

| | |
|---|---|
| Recipe | p2_ag's exactly: `runs/p2_w_quarter_down/ckpt_iter0010.pt`, AdamW at 2e-5, batch 1,024, the four teacher rings in E32's order (31,892,957 rows), held-out ring `runs/p2_u_fresh/teacher_holdout` read every 250,000 samples for the record only |
| How it continues | **Each seed goes on from p2_ag's own state at 132,000,768 samples** (`runs/p2_ag/s{3,5}/size_31892957/final.pt`: the weights, AdamW's state and the sampler's state of one moment), by `scripts/distill_curve.py --extend` (new with this round). The first 132M samples are not trained again. On cpu a run extended this way ends with the same weights, bit for bit, as one never stopped (`tests/test_distill.py`) |
| Budget | **396,000,256 samples** (386,719 batches), `--select final`, with the state also kept at **264,000,512** (`--keep-at`, 257,813 batches) |
| Seeds | **3** and **5**, p2_ag's sampler streams, carried on |
| **B6, B9** | seed 3 at 264,000,512 and at 396,000,256 |
| **C6, C9** | seed 5 at 264,000,512 and at 396,000,256 |
| **B3, C3** | p2_ag's networks on file, seed 3 and seed 5 at 132,000,768 (B3 is the standing network, sha256 `bdb75d5f…`), measured afresh here |
| Where it trains | RunPod, secure RTX 4090, one pod a seed (`--vcpu 16 --ram 60 --disk 100`, 11 h cap), p2_af's image, the repo from a git bundle of `main` at the registration commit; the rings from p2_af's tarball, checked on the pod against p2_af's sha256 list; each seed's 132M state pushed and checked by sha256. **Nothing trains or plays on this box** |
| Strength | `scripts/eval_reps.py run --anchor stockfish:5` (Stockfish 16 `16-1build1`, Skill Level 5, 10,000 nodes; 200 games on the 100 four-ply openings, both colours; 48 simulations a move): **48 repetitions for each of B3, C3, B6, C6, B9, C9** |
| The ladder reading | B3 and B9 against `stockfish:6`, `stockfish:7` and `stockfish:8`, the same games otherwise, **8 repetitions for each network at each skill**. Reported; it decides nothing in this round (see "The next rung") |
| Where it is measured | two secure RTX 4090 pods (`--vcpu 32`, 6 h cap), each playing 24 skill-5 repetitions of every network (`cloud/pod_reps.sh`, four blocks of six, the networks interleaved) and then four repetitions of B3 and of B9 at each of skills 6, 7 and 8. Every contrast is between networks measured on the same pods; no score is compared with one from another round or from this box, except the instrument reading below |
| Verdicts | `scripts/eval_reps.py verdict` (per-opening means, paired over the 100 openings, 10,000 resamples, seed 0), 48 against 48 |
| Guard | the mate-in-2 suite row at 128 simulations: at least 183 / 200 for a network to become standing |
| Minimum worthwhile gain | +0.015. p2_ag's standard errors at 48 a side were 0.0051–0.0069 |
| Cost | expected **$19–24, about $21.5** (training 7.8–9.8 h a pod at the paces seen, 7,800–9,400 samples a second, plus staging: $7.1–9.0 a pod; measurement 2.6–3.8 h a pod: $2.3–3.4 a pod); worst case **$30.26** (2 × $9.79 + 2 × $5.34, every pod to its cap). Balance $47.27 at the draft. The proposal Michael approved said "about $19–20": that figure left out the ladder reading (about $0.8) and took the faster training pace for both pods |
| Time | training 8–10 h, measurement 3–4 h: a result within about 14 hours of launch, capacity allowing |

## Registered expectations

### L — the arms are what they say
- **L0 (a gate):** before any update, each arm measures the state it loaded on the held-out ring; it must read
  within 0.003 of the reading p2_ag logged for it (2.1214 for seed 3, 2.1235 for seed 5). Outside it the run stops
  itself (`extend_check.json`).
- **L1:** the state each arm extends is p2_ag's `final.pt` of that seed by sha256, and the log each arm carries
  to 132,000,768 is p2_ag's log of that seed, row for row.
- **L2:** each arm ends at exactly 396,000,256 samples with 386,719 updates applied by AdamW's own count less any
  skipped; the kept point at 257,813. A skipped update is reported.

### K — six contrasts, each 48 repetitions against 48

| | seed 3 | seed 5 |
|---|---|---|
| 6× against 3× | **K1: B6 − B3** | **K2: C6 − C3** |
| 9× against 3× | **K3: B9 − B3** | **K4: C9 − C3** |
| 9× against 6× | **K5: B9 − B6** | **K6: C9 − C6** |

A step is **shown** when both seeds' intervals are above zero: 6× over 3× by K1 and K2, 9× over 3× by K3 and K4, 9×
over 6× by K5 and K6.

### Reported, no decision
- Pooled over both seeds (96 against 96): 6× − 3×, and 9× − 6×.
- Seed to seed at each budget: C3 − B3, C6 − B6, C9 − B9.
- **The instrument, pods to pods:** B3's 48 repetitions here against its 48 in p2_ag (0.6493), and C3's against
  its 48 (0.6521).
- **The ladder reading:** B3's and B9's scores at skills 6, 7 and 8, and B9 − B3 at each (8 against 8).
- **C:** each seed's held-out cross-entropy and its training-row (probe) cross-entropy at 3×, 6× and 9×; the
  minimum and where it fell; top-1 agreement and value MSE at the end.
- The suite rows of B6, B9, C6, C9; pace; what each pod cost.

## Predictions (written before launch)

- **K1 and K2: +0.025 to +0.060 each, point about +0.042; both above zero.** Carrying the last step on at the same
  gain per doubling would give +0.058. I predict less: each 0.01 of cross-entropy bought about 17 Elo from 44M to
  88M and about 12 from 88M to 132M, and the score scale tightens above 0.65.
- **K5 and K6: +0.005 to +0.030, point about +0.017; each above zero more likely than not, both above zero about
  even.** The same carrying-on would give +0.034.
- **K3 and K4: +0.040 to +0.085, point about +0.060; above zero.**
- B9 reads 0.69 to 0.74 against skill 5, under 0.75.
- L0 holds, each gap under 0.0005 (on this box's cpu the seed-3 state read 2.121402 against 2.121403 logged). L1
  and L2 hold; no update is skipped.
- C: held-out cross-entropy 2.070–2.095 at 6× and 2.045–2.080 at 9×, the minimum within 5M samples of the end.
  Held-out minus training-row cross-entropy, which was −0.005 for seed 3 and +0.002 for seed 5 at every budget so
  far, moves by less than 0.010 (more would be memorising).
- The instrument: B3 within ±0.012 of 0.6493 and C3 within ±0.012 of 0.6521, the intervals including zero.
- The guard holds for every network (mate-in-2 between 190 and 197).
- Seed to seed includes zero at every budget.
- The ladder: B3 reads 0.47–0.62 at skill 6, 0.33–0.52 at skill 7 and 0.18–0.42 at skill 8; B9 reads above B3 at
  every skill, by +0.03 to +0.10, and under 0.50 at skill 8.
- Pace: 7,000–10,000 samples a second; a skill-5 repetition about 16 minutes.

My strength predictions were too low in both of the last two rounds (RUNLOG-p2_af, RUNLOG-p2_ag).

## Decision rules

As p2_ag, one step on. The standing network moves to a longer budget only where both seeds show the gain. Between
two budgets that both qualify, the longer is taken only if it is shown better than the shorter. The network named is
seed 3's, the standing network's own sampler stream:

| 6× over 3× (K1, K2) | 9× over 3× (K3, K4) | 9× over 6× (K5, K6) | Decision |
|---|---|---|---|
| shown | any | shown | **B9 is standing; the budget is 396M.** Still climbing at nine times. Going on by the same ratio would cost about three times this round's training; whether to is Michael's choice, read against the gain per doubling |
| shown | any | not shown | **B6 is standing; the budget is 264M.** The gain is in by six times, or 9× is not yet told apart from it; if K5 and K6 are both below zero, 9× is past the peak and said so |
| not shown | shown | any | **B9 is standing; the budget is 396M**, reported with the caution that the half-way step did not show |
| not shown | not shown | any | **B3 stays; the budget stays 132M.** If every interval ends below +0.015, a longer budget on this data is closed as worth less than the minimum gain; otherwise it is "not resolved at this power", said so, and left |

A step where both seeds' intervals are below zero is reported as a cost of over-training at that step. A network
whose guard fails cannot become standing: if B9's fails, the rows are read as if neither step to 9× had been shown; if
B6's fails as well, B3 stays. A promotion here is against Stockfish 16 at skill 5 on the old 100-opening book and
claims no more.

### The next rung

PREREG-p2_l's rung clause moves a round to the next rung once the standing network reads above 0.75 at the current
one, and its list (1, 2, 3, 5, 8) names skill 8 after skill 5 without a reading of where skill 8 stands. This round
takes that reading before it is needed, and registers the rule that will use it:

- If the network that becomes standing here reads **0.75 or less** at skill 5, skill 5 stays the rung and the ladder
  reading is on file.
- If it reads **above 0.75**, the next round is judged at **the skill among 6, 7 and 8 at which B9's reading here is
  nearest 0.50** (the lower skill on a tie), its reference measured afresh on that round's pods. B9's readings stand
  in for B6's if B6 is the one that becomes standing.

A four-game dry run of `cloud/pod_reps.sh` at skill 8 was played on this box's cpu while the script was changed: B3
lost all four. Four games are not a reading; they were seen before this was written and are said here for that reason.

## Measurement protocol

```bash
# runs/p2_ah_driver.sh, as: systemd-run --user --unit=taz-p2ah runs/p2_ah_driver.sh
# from main at the registration commit. No commit goes to main while it runs. Every phase resumes.
# T. two pods in parallel (tags p2ah-s3, p2ah-s5), after the rings and the 132M state are checked and the rings read
#    into memory:
python3 scripts/distill_curve.py --start runs/p2_w_quarter_down/ckpt_iter0010.pt \
    --d1 runs/p2_u_fresh/teacher --new runs/diag_cod/teacher --new runs/p2_ab/teacher --new runs/p2_ac/teacher \
    --holdout runs/p2_u_fresh/teacher_holdout --sizes 31892957 --max-samples 396000256 --select final \
    --keep-at 264000512 --extend runs/p2_ag/<s3|s5>/size_31892957/final.pt --seed <3|5> \
    --out runs/p2_ah/<s3|s5> --device cuda
#    Log pulled every 5 minutes, the resumable last.pt every 15; a lost pod is replaced (three an arm at most) and
#    resumes. The upload route to each pod is timed first and a slow one is logged.
# C. here: L0, L1, L2 and the curve -> runs/p2_ah/checks.json
# R. two pods in parallel (tags p2ah-m1, p2ah-m2), each:
bash cloud/pod_reps.sh runs/p2_ah/reps m<k> runs/p2_w_quarter_down/config.yaml 4 6 \
    b3=runs/p2_ag/s3/size_31892957/final.pt c3=runs/p2_ag/s5/size_31892957/final.pt \
    b6=runs/p2_ah/s3/size_31892957/at_264000512.pt c6=runs/p2_ah/s5/size_31892957/at_264000512.pt \
    b9=runs/p2_ah/s3/size_31892957/final.pt c9=runs/p2_ah/s5/size_31892957/final.pt
#    (m1 also: SUITES="b6 b9 c6 c9".) 144 repetitions a pod, 48 a network in all. Then, for N in 6 7 8:
ANCHOR=stockfish:N bash cloud/pod_reps.sh runs/p2_ah/reps_sN m<k> runs/p2_w_quarter_down/config.yaml 4 1 \
    b3=runs/p2_ag/s3/size_31892957/final.pt b9=runs/p2_ah/s3/size_31892957/final.pt
#    24 ladder repetitions a pod, 8 for each network at each skill in all.
# V. here: every row checked for its opponent, 200 games and 48 simulations, then the verdicts
#    -> runs/p2_ah/p2ah_verdict_*.json
```

## What would make p2_ah uninterpretable

**The continuation is a restart.** The 132M states were written on p2_ag's pods and go on here on others. `--extend`
is tested to carry a run on exactly on cpu; on these GPUs the same draws on another pod wandered by up to 0.0009 nats
of held-out cross-entropy over 44M samples (p2_ag's L1) and one retraining moved the score by +0.005 [−0.008, +0.018]
(p2_af). B6 and B9 are "the 132M state carried on", to within that. L0 is the check that the right state was loaded.

**The instrument moves between machines.** Every contrast here is within this round's two pods. B3's and C3's
readings here against theirs in p2_ag say whether pods still agree with pods.

**The yardstick tightens.** Near 0.70 a point of score is worth more Elo than near 0.55, and a network near 0.75 has
little room left on this rung. The contrasts are in score, as registered since p2_af; the ladder reading is there so
the next rung is chosen before this one runs out.

**Twelve passes.** Memorising would show as held-out cross-entropy rising while the training-row reading falls. Both
are logged every 250,000 samples and reported at 3×, 6× and 9×.

**The old book and one opponent**, as p2_af and p2_ag: the round ranks these networks on that instrument and no
further. The ladder reading is the same opponent made stronger, not a second style of play.

**Six intervals.** Each step needs both seeds; the pooled contrasts are reported beside them and decide nothing.

## Sign-off

**Registered 2026-12-19** at Michael's word ("Seen, go with your recommendation on both"), given on the proposal
quoted at the top. He has not read this file. The design is that proposal made exact, and where it adds to what he
was told, he is told at launch: the expected cost is about $21.5 against the "$19–20" of the proposal, the worst
case is $30.26, and the "stronger rung" is taken as a ladder reading at skills 6, 7 and 8 with the rule in "The next
rung". The registration commit is the one that adds this paragraph; the run is `runs/p2_ah_driver.sh` as the
transient user unit `taz-p2ah`, from `main` at that commit.

Read at sign-off (2026-12-19 15:07 UTC): secure RTX 4090 listed at $0.89/h, stock High; balance $47.27; no pod of
ours running. Both launches dry-run against the limits ($9.79 and $5.34 worst case a pod). p2_af's tarball of the
rings is on disk (sha256 `eeff507c…`), with B3 (`bdb75d5f…`) and C3 (`7cf2a51b…`).

Checked on this box before the commit: `make lint` passes; the full suite passes (1,454 passed, 6 skipped).

- **New code:** `scripts/distill_curve.py --extend` and `ANCHOR` in `cloud/pod_reps.sh` (commit `dd6ca37`).
  `tests/test_distill.py` holds that an extended run ends bit for bit where an uninterrupted one does on cpu,
  resumes after a crash, and is refused for other settings, a spent cap, a state that is not a run's final one, a
  missing or short log, or a state that does not read as its log says.
- **On the real state:** `--extend` was run here on seed 3's 132M state on one cpu core, as far as the gate: the
  settings were accepted, 529 log rows were carried, and the state read 2.121402 against 2.121403 logged. It was
  then stopped before any result of training was kept.
- **The measurement script** was dry-run here at skill 8 and at skill 5 (four games each, on cpu): the rows are
  named `stockfish_s8` and `stockfish_s5`.
- **The driver** is p2_ag's with `--extend`, the gate, the new budget and the ladder calls. Its checks and verdict
  sections were run on stand-ins made from p2_ag's files (16 verdict files written; a row against the wrong
  opponent stops it).

Not exercised before launch: `--extend` on a GPU, the ladder calls on a pod, and the driver's pull of
`extend_check.json`.
