# Pre-registration — p2_ag: how far a longer budget goes (88M and 132M samples), on pods

**Written before launch. Not edited after, except by dated addendum.**

> **STATUS: REGISTERED 2026-12-16** (see Sign-off), at Michael's word ("Go"). Nothing under this file has run.
> Michael asked for the longer-budget round after seeing p2_af's verdict ("Seen, go ahead and draft the
> longer-budget round", 2026-12-16).

**Amendment policy.** As PREREG-p2_h: a rule may be added after launch only for a measurement that has not yet
produced data, by dated addendum; never added, weakened or reworded for one already taken.

---

## The question

p2_af trained E32's data to a fixed 44,000,256 samples and kept the final state. Both seeds beat E32 at skill 5 by
about 3.5 points, and E32B is the standing network (RUNLOG-p2_af). Neither curve had finished: held-out
cross-entropy was at its minimum when the budget ended and was still falling by about 0.010 per 10M samples, and the
cross-entropy on training rows was level with it (E32B 2.1759 against 2.1706 held out; E32C 2.1713 against 2.1732),
so nothing yet says the network is memorising. At 44M the sampler had drawn 75% of the rows at least once, 1.38
passes.

**Does twice the budget (88,000,512 samples) make a stronger network than 44M, and does three times (132,000,768)
make a stronger one than twice, by play, for both seeds?**

The one change is the budget. Start, data, learning rate, batch, sampler and the keep-the-final-state rule are
p2_af's. Earlier rounds found that teacher rows repeated too often cost skill (p2_v; the DIAG's smallest ring), so
the answer can be "no" at either step: 88M is 2.76 passes and 132M is 4.14.

## Contract

| | |
|---|---|
| Recipe | p2_af's exactly: `runs/p2_w_quarter_down/ckpt_iter0010.pt`, fresh AdamW at 2e-5, batch 1,024, the four teacher rings in E32's order (31,892,957 rows), held-out ring `runs/p2_u_fresh/teacher_holdout` read every 250,000 samples for the record only |
| Budget | **132,000,768 samples** (128,907 batches), `--select final`, with the state also kept at **44,000,256** and **88,000,512** (`--keep-at`), so one run a seed gives the networks at one, two and three times p2_af's budget on one trajectory |
| Seeds | **3** and **5**, p2_af's: each sampler stream retraces its p2_af run to 44M and goes on |
| **B2, B3** | seed 3 at 88,000,512 and at 132,000,768 |
| **C2, C3** | seed 5 at 88,000,512 and at 132,000,768 |
| **E32B, E32C** | p2_af's networks on file, seed 3 and seed 5 at 44,000,256 (`runs/p2_af/e32{b,c}/size_31892957/final.pt`; E32B is the standing network, sha256 `dd865998…`), measured afresh here. The states this round keeps at 44M are not measured unless L1 fails (below) |
| Where it trains | RunPod, secure RTX 4090, one pod a seed (`--vcpu 16 --ram 60 --disk 100`, 8 h cap), p2_af's image, the repo from a git bundle of `main` at the registration commit; the rings from p2_af's tarball, checked on the pod against p2_af's sha256 list. **Nothing trains or plays on this box** |
| Strength | `scripts/eval_reps.py run --anchor stockfish:5` (Stockfish 16 `16-1build1`, Skill Level 5, 10,000 nodes; 200 games on the 100 four-ply openings, both colours; 48 simulations a move): **48 repetitions for each of E32B, E32C, B2, B3, C2, C3** |
| Where it is measured | two secure RTX 4090 pods (`--vcpu 32`, 6 h cap), each playing 24 repetitions of every network (`cloud/pod_reps.sh`, four blocks of six, the networks interleaved). Every contrast is between networks measured on the same pods; no score is compared with one from another round or from this box, except the instrument reading below |
| Verdicts | `scripts/eval_reps.py verdict` (per-opening means, paired over the 100 openings, 10,000 resamples, seed 0), 48 against 48 |
| Guard | the mate-in-2 suite row at 128 simulations: at least 183 / 200 for a network to become standing |
| Minimum worthwhile gain | +0.015. p2_af's standard errors at 48 a side were 0.0063–0.0072: 80% power for a true gain of about 1.9 points |
| Cost | expected **$13–15** (training about 4–5 h a pod at p2_af's pace of 7,500–9,500 samples a second; measurement about 3 h a pod); worst case **$24.92** (2 × $7.12 + 2 × $5.34, every pod to its cap). Balance $10.22 at the draft: the account has to top itself up during the round, as it did in November |
| Time | training 4–6 h, measurement about 3 h: a result within about half a day of launch, capacity allowing |

## Registered expectations

### L — the arms are what they say
- **L0 (a gate):** each arm's start reads within 0.003 of E32's logged start (2.3673); outside it the pod is stopped.
- **L1 (reported, with a prediction):** at every reading up to 44,000,256 samples, seed 3's held-out cross-entropy is
  within 0.002 of E32B's log and seed 5's within 0.002 of E32C's: the same draws on the same kind of GPU. If L1
  fails for a seed, the network on file is not this trajectory's 44M point; that seed's contrasts against it are
  then between two trajectories, are said to be, and the state kept here at 44M is measured beside them by addendum
  before any verdict is read.
- **L2:** each arm ends at exactly 132,000,768 samples with 128,907 updates applied by AdamW's own count less any
  skipped; the kept points at 42,969 and 85,938. A skipped update is reported.

### K — six contrasts, each 48 repetitions against 48

| | seed 3 | seed 5 |
|---|---|---|
| 2× against 1× | **K1: B2 − E32B** | **K2: C2 − E32C** |
| 3× against 1× | **K3: B3 − E32B** | **K4: C3 − E32C** |
| 3× against 2× | **K5: B3 − B2** | **K6: C3 − C2** |

A step is **shown** when both seeds' intervals are above zero: 2× over 1× by K1 and K2, 3× over 1× by K3 and K4, 3×
over 2× by K5 and K6.

### Reported, no decision
- Pooled over both seeds (96 against 96): 2× − 1×, and 3× − 2×.
- Seed to seed at each budget: E32C − E32B, C2 − B2, C3 − B3.
- **The instrument, pods to pods:** E32B's 48 repetitions here against its 48 in p2_af (0.5458).
- **C:** each seed's held-out cross-entropy and its training-row (probe) cross-entropy at 1×, 2× and 3×; the
  minimum and where it fell; top-1 agreement and value MSE at the end.
- The suite rows of B2, B3, C2, C3; pace; what each pod cost.

## Predictions (written before launch)

- **K1 and K2: +0.005 to +0.030 each, point about +0.015; both above zero, more likely than not.** The curve was still
  falling at 44M with no gap to the training rows, and 19M more samples were worth 3 points in p2_af; the same again
  from 44M more would be surprising, half of it would not.
- **K5 and K6: −0.005 to +0.020, point about +0.008; the intervals include zero** (3× over 2× not shown).
- **K3 and K4: +0.010 to +0.045, above zero.**
- L1 holds for both seeds, the largest gap under 0.0015; L0 and L2 hold; no update is skipped.
- C: held-out cross-entropy 2.135–2.155 at 2× and 2.115–2.145 at 3×, the minimum within 5M samples of the end;
  held-out minus training-row cross-entropy stays under +0.02 at 3× (a larger gap would be memorising).
- The instrument: E32B within ±0.012 of 0.5458, the interval including zero.
- The guard holds for every network (mate-in-2 between 190 and 197).
- Seed to seed includes zero at every budget.
- Pace: 7,000–10,000 samples a second; a repetition about 16 minutes.

## Decision rules

The standing network moves to a longer budget only where both seeds show the gain. Between two budgets that both
qualify, the longer is taken only if it is shown better than the shorter. The network named is seed 3's, the standing
network's own sampler stream:

| 2× over 1× (K1, K2) | 3× over 1× (K3, K4) | 3× over 2× (K5, K6) | Decision |
|---|---|---|---|
| shown | any | shown | **B3 is standing; the budget is 132M.** Still climbing at three times: the next round goes further, Michael's choice of how far |
| shown | any | not shown | **B2 is standing; the budget is 88M.** The gain is in by twice the budget, or 3× is not yet told apart from it; if K5 and K6 are both below zero, 3× is past the peak and said so |
| not shown | shown | any | **B3 is standing; the budget is 132M**, reported with the caution that the half-way step did not show |
| not shown | not shown | any | **E32B stays; the budget stays 44M.** If every interval ends below +0.015, a longer budget on this data is closed as worth less than the minimum gain; otherwise it is "not resolved at this power", said so, and left |

A step where both seeds' intervals are below zero is reported as a cost of over-training at that step. A network
whose guard fails cannot become standing: if B3's fails, the rows are read as if neither step to 3× had been shown; if
B2's fails as well, E32B stays. As p2_af, a promotion here is against Stockfish 16 at skill 5 on the old 100-opening
book and claims no more.

## Measurement protocol

```bash
# runs/p2_ag_driver.sh, as: systemd-run --user --unit=taz-p2ag runs/p2_ag_driver.sh
# from main at the registration commit. No commit goes to main while it runs. Every phase resumes.
# T. two pods in parallel (tags p2ag-s3, p2ag-s5), after the rings are checked and read into memory:
python3 scripts/distill_curve.py --start runs/p2_w_quarter_down/ckpt_iter0010.pt \
    --d1 runs/p2_u_fresh/teacher --new runs/diag_cod/teacher --new runs/p2_ab/teacher --new runs/p2_ac/teacher \
    --holdout runs/p2_u_fresh/teacher_holdout --sizes 31892957 --max-samples 132000768 --select final \
    --keep-at 44000256 --keep-at 88000512 --seed <3|5> --out runs/p2_ag/<s3|s5> --device cuda
#    Log pulled every 5 minutes, the resumable last.pt every 15; a lost pod is replaced (three an arm at most) and
#    resumes. The upload route to each pod is timed first and a slow one is logged.
# C. here: L1, L2 and the curve -> runs/p2_ag/checks.json
# R. two pods in parallel (tags p2ag-m1, p2ag-m2), each:
bash cloud/pod_reps.sh runs/p2_ag/reps m<k> runs/p2_w_quarter_down/config.yaml 4 6 \
    e32b=runs/p2_af/e32b/size_31892957/final.pt e32c=runs/p2_af/e32c/size_31892957/final.pt \
    b2=runs/p2_ag/s3/size_31892957/at_88000512.pt b3=runs/p2_ag/s3/size_31892957/final.pt \
    c2=runs/p2_ag/s5/size_31892957/at_88000512.pt c3=runs/p2_ag/s5/size_31892957/final.pt
#    (m1 also: SUITES="b2 b3 c2 c3".) 144 repetitions a pod, 48 a network in all.
# V. here: the verdicts -> runs/p2_ag/p2ag_verdict_*.json
```

## What would make p2_ag uninterpretable

**The reference is another run's network.** E32B and E32C were trained in p2_af on other pods; B2 and C2 continue the
same sampler streams on new ones. L1 is the check that they are the same trajectories; p2_af measured that one
retraining moves the score by +0.005 [−0.008, +0.018].

**The instrument moves between machines.** The pods read E32 0.0185 lower than this box did (RUNLOG-p2_af). Every
contrast here is within this round's two pods. E32B's reading here against its reading in p2_af says whether pods
agree with pods.

**The old book and one opponent**, as p2_af: the round ranks these networks on that instrument and no further.

**Six intervals.** Each step needs both seeds, which is the guard against one lucky interval; the pooled contrasts
are reported beside them and decide nothing.

## Sign-off

**Registered 2026-12-16** at Michael's word ("Go"), after he was shown the design, the expected cost ($13–15), the
worst case ($24.92) and that the balance is below the round's cost. The registration commit is the one that adds this
paragraph; the run is `runs/p2_ag_driver.sh` as the transient user unit `taz-p2ag`, from `main` at that commit.

Read at sign-off (2026-12-16 17:50 UTC): secure RTX 4090 listed at $0.89/h, stock Low; balance $10.15; no pod of ours
running. Both launches dry-run against the limits ($7.12 and $5.34 worst case a pod). p2_af's tarball of the rings is
on disk (sha256 `eeff507c…`, the file both of p2_af's training pods checked), with E32B and E32C.

Checked on this box before the commit: `make lint` passes; the full suite passes (1,443 passed, 6 skipped).
`runs/p2_ag_driver.sh` is p2_af's driver with the budget, the kept points, six networks, a timed upload route and the
C-order comparison; its checks block was run here on p2_af's files as stand-ins. No new code under `src/` or
`scripts/`. Not exercised before launch: the timed route (20 MB sent to the pod before the tarball) and the launch of
a round whose cost exceeds the balance; a launch refused for budget, not capacity, is reported to Michael.
