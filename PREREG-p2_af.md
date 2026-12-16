# Pre-registration — p2_af: E32's data, trained to a fixed budget, on pods

**Written before launch. Not edited after, except by dated addendum.**

> **STATUS: REGISTERED 2026-12-16** (see Sign-off), at Michael's word ("ok given, go with both seeds"). Nothing
> under this file has run. It replaces the unsigned four-arm draft of 5 December (never committed), after the review
> of 15 December (`REVIEW-2026-12-15-strength.md`) advised holding that campaign and running its smaller first half.
> Michael asked for training on pods, not on this box (2026-12-16).

**Amendment policy.** As PREREG-p2_h: a rule may be added after launch only for a measurement that has not yet
produced data, by dated addendum; never added, weakened or reworded for one already taken.

---

## The question

Every distillation arm so far was stopped by patience on the held-out ring (four readings of 250,000 samples with
no new best cross-entropy) and kept at its best cross-entropy. E32, the standing network, was kept at 24,750,080
samples: 0.78 passes over its 31,892,957 rows, of which the sampler had drawn 54% at least once (the review's
reconstruction). S17 ran to 44,000,256 on half the rows and played about as well (RUNLOG-p2_ad). Cross-entropy does
not rank networks by strength (RUNLOG-p2_ae §6), so the stop may have cut E32 short.

**Trained to the same 44,000,256 samples and kept at the end, does E32's own data make a stronger network than E32,
by play?**

The one change is the selection rule: a fixed budget and the final checkpoint in place of held-out patience and the
best cross-entropy. Start, data, learning rate, batch and sampler are E32's. The earlier draft's second question
(fresh self-play at equal length, F26B against S17) is not asked here and stays open.

## Contract

| | |
|---|---|
| Budget | **B = 44,000,256 samples** (42,969 batches of 1,024), S17's kept point. No early stop; the state at B is the arm's network (`scripts/distill_curve.py --select final`) |
| Start, optimizer | `runs/p2_w_quarter_down/ckpt_iter0010.pt` and the `config.yaml` beside it; fresh AdamW, lr 2e-5, batch 1,024: as E32 |
| Data | E32's, in E32's order: `--d1 runs/p2_u_fresh/teacher --new runs/diag_cod/teacher --new runs/p2_ab/teacher --new runs/p2_ac/teacher --sizes 31892957`; held-out ring `runs/p2_u_fresh/teacher_holdout`, read every 250,000 samples for the record only |
| **E32B** | seed **3**, E32's seed: the sampler draws E32's batches to 24,750,080 and goes on to B (1.38 passes; 74.8% of rows drawn at least once) |
| **E32C** | seed **5**: the same recipe on an independent sampler stream. The replication |
| **E32R** | E32B's own state at **24,750,080** samples (`--keep-at 24750080`): E32's kept point, reproduced on the pod. A control, not a candidate |
| **E32** | `runs/p2_ac/e32/size_31892957/best.pt` (sha256 `a48b0b3c…a1ba`), the standing network, measured afresh here |
| Where it trains | **RunPod, secure RTX 4090, one pod an arm** (`--vcpu 16 --ram 60 --disk 100`, 11 h cap), image `runpod/pytorch:1.4.1-cu1281-torch2121-ubuntu2404`, the repo from a git bundle of `main` at the registration commit. The five rings go up as one zstd tarball (33 GB packed to about 2.3 GB) and are checked file by file against a sha256 list made here. The rings are read into memory before training (the sampler does 82,000 samples/s from memory and 900 from this box's disk, measured 2026-12-16). **Nothing trains on this box** |
| Strength | `scripts/eval_reps.py run --anchor stockfish:5` (Stockfish 16 `16-1build1` at Skill Level 5, 10,000 nodes; 200 games on the 100 four-ply openings, both colours; 48 simulations a move): **48 repetitions for each of E32, E32R, E32B, E32C** |
| Where it is measured | **Two secure RTX 4090 pods** (`--vcpu 32`, 6 h cap), each playing 24 repetitions of every network (`cloud/pod_reps.sh`: four blocks of six, the networks interleaved, tasks side by side), so every contrast is between networks measured on the same pods. Stockfish is the image's apt build, the one that labelled the teacher rings. Fixed nodes and fixed simulations make the moves independent of pod load |
| Verdicts | `scripts/eval_reps.py verdict` (per-opening means of the repetitions, paired over the 100 openings, 10,000 resamples, seed 0), 48 against 48 |
| Guard | the mate-in-2 suite row (`eval_ladder.py --anchors random --games 20`, 128 simulations): **at least 183 / 200** for a network to become standing |
| Minimum worthwhile gain | **+0.015** (1.5 points of score). On file, the standard error of a difference is 0.0123 at 12 repetitions a side and 0.0083–0.0092 at 24; it scales as 1/√n, so about **0.006 at 48**: 80% power for a true gain of about 1.7 points, about 70% for 1.5 |
| Cost | expected **$12–20** (training about 3 h a pod if the 4090 is the limit; measurement about 2–3 h a pod); worst case **$30.26** (2 × $9.79 + 2 × $5.34, every pod run to its cap). Balance $16.62 at the draft; the account tops itself up |
| Time | staging and training 4–8 h, measurement 2–3 h: a result within a day |

## Registered expectations

### L — the arms are what they say
- **L0 (a gate, checked by the driver on the first reading):** each arm's start reads within **0.003** of E32's logged
  start (2.3673): the same weights on the same held-out rows. Outside it the pod is stopped: wrong network or data.
- **L1 (reported, with a prediction):** at every reading up to 24,750,080 samples, E32B's held-out cross-entropy is
  within **0.002** of E32's logged value. The sampler's draws are identical (same seed, CPU generator); the arithmetic
  is a different GPU (an RTX 4090 against this box's Radeon), so the trajectories need not agree to the last digit.
  L1 does not gate K1: E32 on file is the standing network whatever L1 says, and E32R is the control for what the
  pod's trajectory was worth at E32's stopping point.
- **L2:** each arm's network is at exactly 44,000,256 samples with 42,969 updates applied (AdamW's own count on the
  trunk) and none skipped; E32R at 24,750,080 and 24,170. A skipped update is reported and the count stated.

### K1 (primary) — E32B − E32
Skill-5 score, 48 fresh repetitions each.

### K2 (replication) — E32C − E32
The same contrast for the second seed.

### Reported, no decision
- **E32B − E32R:** more training on one trajectory, on one machine: the cleanest reading of length alone.
- **E32R − E32:** the pod's reproduction of E32 against E32 itself: how much one retraining moves the score.
- **E32C − E32B:** seed to seed at the budget.
- **E32B and E32C pooled − E32** (96 repetitions against 48).
- **The instrument:** E32's 48 repetitions on the pods against its 24 on file from this box (0.5280).
- **C:** each arm's held-out curve to B: its minimum, where it fell, its value at B; top-1 agreement and value MSE.
- The suite rows of E32R, E32B and E32C; pace (samples a second, seconds a repetition); what each pod cost.

## Predictions (written before launch)

- **K1: +0.010 to +0.035, point about +0.020, the interval above zero.** S17 kept improving to 44M on half the rows;
  E32 stopped with 46% of its rows never drawn.
- **K2:** the same range; **E32C − E32B includes zero**.
- **E32B − E32R above zero**, within 0.01 of K1. **E32R − E32 includes zero**, its point inside ±0.012.
- **L1 holds**, the largest gap under 0.0015. L0 and L2 hold; no update is skipped.
- The instrument: the pods' E32 within ±0.012 of 0.5280, the interval including zero.
- C: E32B's held-out cross-entropy at B between 2.176 and 2.186, its minimum within 2M samples of B.
- The guard holds for every network (mate-in-2 between 186 and 197).
- Pace: 4,000–9,000 samples a second on the pods (this box: about 1,750); a repetition takes 8–14 minutes.

## Decision rules

| K1 (E32B − E32) | K2 (E32C − E32) | Decision |
|---|---|---|
| above zero | above zero | **E32B becomes the standing network** (if its guard holds), and the fixed budget with the final checkpoint replaces held-out patience as the selection rule. The next lever is Michael's choice; the review's candidate is the pairwise pilot (teach the difference between two moves) |
| above zero | includes zero, or below | **Not replicated. E32 stays.** E32B is reported as a candidate and a third seed decides, by a new registration |
| includes zero, or below | above zero | **Not replicated. E32 stays**, as the row above with the roles exchanged |
| includes zero | includes zero | **E32 stays.** If both intervals end below +0.015, longer training on E32's data is closed as worth less than the minimum gain, and patience stays the selection rule. If either reaches +0.015, it is "not resolved at this power", said so, and left |
| below zero | below zero | **E32 stays.** Training past the held-out best costs strength on this data; patience stays |

A network whose guard fails cannot become standing whatever its row. A promotion here is against Stockfish 16 at skill 5
on the old book; the review's wider bar (an unseen book, a second style of opponent, a clock) is a later round and is
not claimed by this one.

## Measurement protocol

```bash
# runs/p2_af_driver.sh, as: systemd-run --user --unit=taz-p2af runs/p2_af_driver.sh
# from main at the registration commit. No commit goes to main while it runs (each pod clones main from a bundle).
# Every phase is skipped once its output exists; a rerun resumes.
#
# S. here, once: runs/p2_af/stage/rings.tar.zst and rings.sha256 (the five rings)
# T. two pods in parallel (tags p2af-e32b, p2af-e32c). On each, after the rings are checked and read into memory:
python3 scripts/distill_curve.py --start runs/p2_w_quarter_down/ckpt_iter0010.pt \
    --d1 runs/p2_u_fresh/teacher --new runs/diag_cod/teacher --new runs/p2_ab/teacher --new runs/p2_ac/teacher \
    --holdout runs/p2_u_fresh/teacher_holdout --sizes 31892957 --max-samples 44000256 --select final \
    --keep-at 24750080 --seed <3|5> --out runs/p2_af/<e32b|e32c> --device cuda
#    The log is pulled every 5 minutes and the resumable last.pt every 15. A pod lost before its results are pulled
#    is replaced (three pods an arm at most) and resumes from the last.pt pulled; that is listed in the run log.
#    Results are marked pulled only when their sha256 here equal the pod's.
# C. here: L1 and L2 from the logs and result.json -> runs/p2_af/checks.json
# R. two pods in parallel (tags p2af-m1, p2af-m2), each:
bash cloud/pod_reps.sh runs/p2_af/reps m<k> runs/p2_w_quarter_down/config.yaml 4 6 \
    e32=runs/p2_ac/e32/size_31892957/best.pt e32r=runs/p2_af/e32b/size_31892957/at_24750080.pt \
    e32b=runs/p2_af/e32b/size_31892957/final.pt e32c=runs/p2_af/e32c/size_31892957/final.pt
#    (m1 also: SUITES="e32r e32b e32c", the three suite rows.) 96 repetitions a pod, 48 a network in all.
# V. here: the verdicts -> runs/p2_af/p2af_verdict_*.json
```

## What would make p2_af uninterpretable

**Another GPU trained it.** E32 was trained on this box's Radeon, E32B and E32C on RTX 4090s. E32R is the control:
it is what the pod's trajectory was at E32's own stopping point, measured beside the rest.

**Another GPU measures it.** Every number since p2_k was measured on this box. Here all four networks are measured
on the same two pods, so the contrasts are like for like; E32's pod reading against its reading on file says how far
the instrument moved, and is reported beside every figure.

**The old book and one opponent.** The 100 four-ply openings have been consulted for months, and Stockfish at skill 5
weakens itself in its own way. The round ranks these networks against E32 on that instrument and no further.

**Passes differ at equal samples.** B is 1.38 passes here and was 2.61 for S17. The round holds length, not repetition.

**One budget.** 44M is where S17 stopped improving on its own ring. A network that needs longer is measured here only.

## Sign-off

**Registered 2026-12-16** at Michael's word ("ok given, go with both seeds"), after he was shown the design, the
expected cost ($12–20) and the worst case ($30.26). The registration commit is the one that adds this paragraph; the
run is `runs/p2_af_driver.sh` as the transient user unit `taz-p2af`, from `main` at that commit.

Read at sign-off (2026-12-16 10:30 UTC): secure RTX 4090 listed at $0.89/h, stock Low; balance $16.62; no pod of ours
running. Both launches dry-run against the limits ($9.79 and $5.34 worst case a pod).

Checked on this box before the commit: `make lint` passes; the full suite passes (1,435 passed, 6 skipped), with the
tests for `--keep-at`, the update counts and this round's `MUST_REACH` rows. `cloud/pod_reps.sh` was dry-run on the
CPU at four games a repetition: tasks side by side; a rerun plays only the missing repetitions; a missing Stockfish
stops it with an error; Stockfish off the `PATH` is still found, because the script names `/usr/games/stockfish`.
That last case was found here, before launch: an opponent that is not found is skipped without an error, and the pod
job's `PATH` need not hold `/usr/games`, so a pod could have ended cleanly with nothing played. The script now also
fails a task that does not leave its rows.

Tooling on `main` before registration: `1eb74bf` (`distill_curve.py --keep-at`, the update counts, `cloud/pod_reps.sh`,
zstd on the pod image). Not measured anywhere before launch: the pods' training pace and seconds a repetition
(Predictions), and this box's upload speed for the 2.3 GB of rings.
