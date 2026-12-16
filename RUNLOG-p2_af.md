# RUNLOG — p2_af (E32's data, trained to a fixed 44M-sample budget, two seeds, on pods): both beat E32

**Run:** `runs/p2_af`: E32's recipe and data (`runs/p2_w_quarter_down/ckpt_iter0010.pt`, fresh AdamW at 2e-5, batch
1,024, the four teacher rings in E32's order, 31,892,957 rows) run to **44,000,256 samples** and kept at the end
(`scripts/distill_curve.py --select final --keep-at 24750080`), twice: **E32B** (seed 3, E32's own sampler stream) and
**E32C** (seed 5). Each trained on one secure RTX 4090 pod; then E32, E32R (E32B's state at E32's stopping point),
E32B and E32C played **48 repetitions each** of 200 games against Stockfish 16 at skill 5 and 10,000 nodes, 24 on each
of two more pods. 2026-12-16 10:40 to 15:45 UTC, as the transient user unit `taz-p2af` (`runs/p2_af_driver.sh`), code
`f68fb97`. Nothing trained or played on this box. **Pre-registration:** `PREREG-p2_af.md` (`f68fb97`). Every verdict
below was registered before it was measured, except where marked.

**Both seeds beat E32 at skill 5: E32B by +0.0363 [+0.0231, +0.0490] and E32C by +0.0332 [+0.0199, +0.0463]. By the
registered first row E32B is the standing network, and a fixed budget with the final checkpoint replaces held-out
patience as the selection rule.**

Michael saw the verdict on 2026-12-16 ("Seen, go ahead and draft the longer-budget round").

---

## 1. L — the arms are what they say

| | E32B (seed 3) | E32C (seed 5) |
|---|---|---|
| L0, the start reading (E32's log: 2.3673003) | 2.3673001 | 2.3673001 |
| L2, samples at the kept state | 44,000,256 | 44,000,256 |
| L2, updates attempted / skipped / AdamW's own count | 42,969 / 0 / 42,969 | 42,969 / 0 / 42,969 |
| The kept point at 24,750,080 | 24,170 updates, none skipped | 24,170 updates, none skipped |
| L1, largest gap from E32's log over its 100 readings to 24,750,080 | **0.0008** (at 19,000,320) | 0.0039 (another seed: not L1) |

**L0, L1 and L2 hold.** An RTX 4090 retraced the Radeon's trajectory to within 0.0008 nats of held-out cross-entropy
for 24 million samples; the bound was 0.002. AdamW's count for the promotion head reads 41,128 at the end (23,145 at
the kept point): that head receives no gradient on a batch without a promotion, as the review of 15 December said.

## 2. K — the verdicts

Scores on the pods, 48 repetitions (9,600 games) each, 24 a pod:

| Network | Score | Wins / draws / losses |
|---|---|---|
| E32 (on file, the standing network) | 0.5095 | 3,576 / 2,631 / 3,393 |
| E32R (E32B at 24,750,080) | 0.5147 | 3,674 / 2,534 / 3,392 |
| **E32B** (seed 3 at 44,000,256) | **0.5458** | 3,920 / 2,639 / 3,041 |
| E32C (seed 5 at 44,000,256) | 0.5427 | 3,830 / 2,760 / 3,010 |

| Contrast | Difference | 95% interval | SE | |
|---|---|---|---|---|
| **K1: E32B − E32** | **+0.0363** | **[+0.0231, +0.0490]** | 0.0066 | above zero |
| **K2: E32C − E32** | **+0.0332** | **[+0.0199, +0.0463]** | 0.0067 | above zero |
| E32B − E32R (length, one trajectory) | +0.0311 | [+0.0186, +0.0432] | 0.0063 | above zero |
| E32R − E32 (the reproduction) | +0.0052 | [−0.0080, +0.0178] | 0.0065 | includes zero |
| E32C − E32B (seed to seed) | −0.0031 | [−0.0172, +0.0112] | 0.0072 | includes zero |
| E32B and E32C pooled − E32 | +0.0347 | [+0.0235, +0.0455] | 0.0056 | above zero |
| The instrument: E32 on the pods − E32 on this box | **−0.0185** | **[−0.0327, −0.0040]** | 0.0074 | **below zero** |

K1, K2 and the two controls were recomputed apart from `eval_reps.py` (per-opening means, the same resampling) and
agree to the last digit. All 192 rows name the right checkpoint, `stockfish_s5`, 200 games, 48 simulations and code
`f68fb97`. E32B is ahead of E32 on 66 of the 100 openings and behind on 33; each pod alone shows both gains
(pod m1: +0.034 and +0.037; pod m2: +0.038 and +0.030).

**The guard holds** (128 simulations): mate-in-2 E32B 193, E32C 194, E32R 192 of 200 (the bar is 183); mate-in-3 177,
171, 171.

## 3. C — the held-out curves (reported)

| | E32B | E32C | E32 (on file) |
|---|---|---|---|
| Held-out cross-entropy at 24,750,080 | 2.1895 | 2.1926 | 2.1892 (its best, kept) |
| At 44,000,256 | **2.1706** | **2.1732** | |
| Its minimum | at the budget | at the budget | |
| Top-1 agreement / value MSE at the kept state | 0.3974 / 0.0265 | 0.3928 / 0.0267 | 0.3912 / 0.0280 |

Both curves were still falling when the budget ended. E32's patience stop at 25.75M cut off a curve that had another
0.019 nats in it.

## 4. The predictions

| Prediction | Outcome |
|---|---|
| K1 +0.010 to +0.035, point about +0.020, above zero | +0.0363: above zero; the point is just over the range |
| K2 in the same range; E32C − E32B includes zero | held: +0.0332; −0.0031 [−0.0172, +0.0112] |
| E32B − E32R above zero, within 0.01 of K1 | held: +0.0311, 0.0052 from K1 |
| E32R − E32 includes zero, point inside ±0.012 | held: +0.0052 |
| L1 holds, largest gap under 0.0015; L0, L2 hold; no skip | held: 0.0008 |
| **The instrument: the pods' E32 within ±0.012 of 0.5280, including zero** | **failed: 0.5095, −0.0185, the interval below zero** |
| C: E32B at the budget between 2.176 and 2.186, minimum within 2M of the end | the minimum is at the end; **2.1706 is below the range** |
| The guard holds, mate-in-2 between 186 and 197 | held: 192, 193, 194 |
| Pace 4,000–9,000 samples a second; a repetition 8–14 minutes | about 9,500 and 7,500 samples a second (one just over); **a repetition took 15.7 minutes** |

## 5. Decision

The registered first row (K1 above zero, K2 above zero, the guard holds): **E32B becomes the standing network**
(`runs/p2_af/e32b/size_31892957/final.pt`, sha256 `dd865998…`), **and the fixed budget with the final checkpoint
replaces held-out patience as the selection rule.** The next lever is Michael's choice; he asked for the longer budget
(2026-12-16), which is p2_ag.

As registered, this is a promotion against Stockfish 16 at skill 5 on the old 100-opening book. An unseen book, a
second style of opponent and a clock are not claimed.

Readings the table does not cover (unregistered):

1. **Length did it.** E32B beats its own state at E32's stopping point by +0.031, and that state is level with E32.
   Nineteen million more samples on the same rows, 54% of them drawn at least once before and 75% after, were worth
   three points of score.
2. **The gain was not finished.** Both curves were at their minimum when the budget ended. Where it flattens is the
   next question.
3. **The pods read lower than this box.** E32 scored 0.5095 on the pods and 0.5280 here in November, with the same
   share of draws (27.4%) and the same game length (155.5 and 153.4 plies): wins became losses, on 62 of the 100
   openings lower and 37 higher. The contrasts above are within the pods and are not touched by it. The cause is not
   known; the pods compute the network in bf16 on an RTX 4090 and this box on a Radeon under ROCm. **A score from a pod
   is not comparable with one from this box**: the reference is measured again on the same pods, every round.
4. **One retraining moves the score little.** E32R − E32 is +0.005 [−0.008, +0.018], across two GPUs.

## 6. Mechanics

- **Pods** (secure RTX 4090, $0.89/h, image `runpod/pytorch:1.4.1-cu1281-torch2121-ubuntu2404`, torch 2.12.1+cu129,
  Stockfish `16-1build1`):

  | pod | role | launched | job | results confirmed |
  |---|---|---|---|---|
  | `8g09p1vzpzgsz2` (16 vCPU, 61 GB) | E32B | 10:42:45 | 10:48:41 – 12:05:43 | 12:10:48 |
  | `4mf5ys5ewgnhzb` (21 vCPU, 167 GB) | E32C | 10:53:48, after 2 refusals | 11:20:51 – 12:57:52 | 13:00:19 |
  | `eca7b1qqrekb7a` (32 vCPU, 125 GB) | m2 | 13:01:22 | 13:06:48 – 14:45:35 | 14:48:35 |
  | `zdjfwl2x533f3x` (36 vCPU, 143 GB) | m1 | 13:55:38, after 11 refusals | 13:58:31 – 15:44:39 | 15:45:22 |

  Every refusal was "no instances available with the requested specifications"; the driver retried every 5 minutes.
- **The rings** packed from 33 GB to 2.1 GB in under two minutes (75 files) and were checked on each pod with
  `sha256sum -c`.
- **A slow route, and a copy from pod to pod.** This box sent the tarball to the first pod (Romania) at about 10 MB/s
  and to the second (Iceland) at about 0.5 MB/s. After 20 minutes, with 328 MB of 2,218 MB across, the tarball was
  copied from the first pod to the second (`scp -p`, about 15 MB/s, with a throwaway key made on the second pod,
  authorised on the first and removed from both afterwards); its sha256, size and time equalled the file here; the
  driver's upload was stopped and its retry accepted the file; the pod's own check of every extracted file passed.
  The transport differed from the protocol; the check that admits the data did not.
- **Training pace:** about 9,500 samples a second on the first pod and 7,500 on the second, readings included, against
  about 1,750 on this box, where the sampler reads from disk (917 samples a second cold) and not from memory (82,000).
- **Measurement pace:** 16 tasks side by side, about 940 s a repetition (510 s on this box, one at a time): each
  process spent about a quarter of its time waiting for the shared GPU; no pod was throttled.
- **A driver bug, found at m2's end.** The driver confirms a pod's rows by comparing a sorted list of their sha256
  with the pod's. The pod sorts in `C.UTF-8` and this box in `en_US.UTF-8`, which order `e32/` and `e32b/` differently,
  so two lists of the same 96 checksums never compared equal. At 14:47 the unit was stopped, both sorts were pinned to
  the C order (`LC_ALL=C sort`), and it was restarted with the same command; it resumed at the measurement, confirmed
  m2 at 14:48:35 and m1 at 15:45:22. The check was made stricter in nothing and looser in nothing; no row was played
  again. The fix was committed with this log, after the run, because each pod clones `main`.
- **Found before launch:** `cloud/pod_reps.sh` names `/usr/games/stockfish` (PREREG Sign-off).
- **Cost:** the balance read $16.62 at registration and $10.22 at the end: **$6.40** (training $3.16, measurement
  $3.24), against $12–20 expected and $30.26 worst.
- **The watch:** an hourly scheduled check into the session from launch to the end, beside the live log watch.
- **The box** stayed up throughout and did no GPU work.

## 7. Artefacts

`runs/p2_af/`: `stage/rings.sha256`; `e32b/` and `e32c/` `size_31892957/{result.json, log.jsonl}`; `checks.json` (L1,
L2, C); `reps/<network>/m<pod>_b<block>/reps_*_r*.jsonl` (192 rows); `reps/{e32r,e32b,e32c}/ladder.jsonl` (the suite
rows); `p2af_verdict_*.json` (seven). `runs/p2_af_driver.sh`. Not tracked: the checkpoints (`final.pt`,
`at_24750080.pt`), the tarball, the pods' job logs.
