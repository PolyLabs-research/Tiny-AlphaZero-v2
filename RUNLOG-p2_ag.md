# RUNLOG — p2_ag (a longer budget on E32's data: 88M and 132M samples, two seeds, on pods): every step shown

**Run:** `runs/p2_ag`: p2_af's recipe (`runs/p2_w_quarter_down/ckpt_iter0010.pt`, fresh AdamW at 2e-5, batch 1,024, the
four teacher rings in E32's order, 31,892,957 rows) run to **132,000,768 samples** and kept at the end, with the state
also kept at 44,000,256 and 88,000,512 (`scripts/distill_curve.py --select final --keep-at 44000256 --keep-at
88000512`), for seed 3 and seed 5. Each trained on one secure RTX 4090 pod. Then six networks played **48 repetitions
each** of 200 games against Stockfish 16 at skill 5 and 10,000 nodes, 24 on each of two more pods: p2_af's **E32B** and
**E32C** (seeds 3 and 5 at 44M, on file), **B2** and **B3** (seed 3 at 88M and 132M), **C2** and **C3** (seed 5 at 88M
and 132M). 2026-12-16 17:59 to 2026-12-17 02:51 UTC, as the transient user unit `taz-p2ag`
(`runs/p2_ag_driver.sh`), code `b72120f`. Nothing trained or played on this box. **Pre-registration:**
`PREREG-p2_ag.md` (`b72120f`). Every verdict below was registered before it was measured, except where marked.

**All six contrasts are above zero. Twice the budget beats p2_af's by +0.079 and +0.059 for the two seeds, and three
times beats twice by +0.029 and +0.040. By the registered first row B3 is the standing network and the budget is
132M samples; the registered reading is "still climbing at three times".**

Michael saw the verdict on 2026-12-19 ("Seen").

---

## 1. L — the arms are what they say

| | seed 3 | seed 5 |
|---|---|---|
| L0, the start reading (E32's log: 2.3673003) | 2.3673001 | 2.3673001 |
| L1, largest gap from p2_af's log of the same seed, 177 readings to 44,000,256 | **0.0008** (against E32B's) | **0.0009** (against E32C's) |
| L2, samples at the kept state | 132,000,768 | 132,000,768 |
| L2, updates attempted / skipped / AdamW's own count | 128,907 / 0 / 128,907 | 128,907 / 0 / 128,907 |
| Kept points | 44,000,256 and 88,000,512 | 44,000,256 and 88,000,512 |

**L0, L1 and L2 hold for both seeds.** Each run retraced its p2_af run, on another pod, to within 0.0009 nats for 44
million samples, so E32B and E32C on file are these trajectories' own 44M points and the states kept here at 44M were
not measured.

## 2. K — the verdicts

Scores on this round's pods, 48 repetitions (9,600 games) each, 24 a pod:

| Budget | Seed 3 | Wins / draws / losses | Seed 5 | Wins / draws / losses |
|---|---|---|---|---|
| 44,000,256 (p2_af's networks) | E32B 0.5418 | 3,884 / 2,635 / 3,081 | E32C 0.5532 | 3,916 / 2,789 / 2,895 |
| 88,000,512 | B2 0.6206 | 4,641 / 2,633 / 2,326 | C2 0.6119 | 4,578 / 2,593 / 2,429 |
| 132,000,768 | **B3 0.6493** | 5,055 / 2,356 / 2,189 | C3 0.6521 | 5,030 / 2,460 / 2,110 |

| Contrast | Difference | 95% interval | SE | |
|---|---|---|---|---|
| **K1: B2 − E32B** (seed 3, 2× against 1×) | **+0.0788** | [+0.0679, +0.0893] | 0.0055 | above zero |
| **K2: C2 − E32C** (seed 5, 2× against 1×) | **+0.0587** | [+0.0457, +0.0711] | 0.0065 | above zero |
| **K3: B3 − E32B** (seed 3, 3× against 1×) | **+0.1074** | [+0.0954, +0.1197] | 0.0062 | above zero |
| **K4: C3 − E32C** (seed 5, 3× against 1×) | **+0.0989** | [+0.0873, +0.1105] | 0.0059 | above zero |
| **K5: B3 − B2** (seed 3, 3× against 2×) | **+0.0287** | [+0.0188, +0.0388] | 0.0051 | above zero |
| **K6: C3 − C2** (seed 5, 3× against 2×) | **+0.0402** | [+0.0269, +0.0536] | 0.0069 | above zero |
| Pooled over seeds, 2× − 1× | +0.0688 | [+0.0601, +0.0773] | 0.0044 | above zero |
| Pooled over seeds, 3× − 2× | +0.0344 | [+0.0265, +0.0424] | 0.0041 | above zero |
| Seed to seed at 1×: E32C − E32B | +0.0114 | [+0.0005, +0.0222] | 0.0055 | above zero, just |
| Seed to seed at 2×: C2 − B2 | −0.0086 | [−0.0207, +0.0027] | 0.0060 | includes zero |
| Seed to seed at 3×: C3 − B3 | +0.0028 | [−0.0089, +0.0146] | 0.0060 | includes zero |
| The instrument, pods to pods: E32B here − E32B in p2_af (0.5458) | −0.0040 | [−0.0151, +0.0079] | 0.0059 | includes zero |

All three steps are **shown**: both seeds' intervals are above zero for 2× over 1×, 3× over 1× and 3× over 2×. K1 to
K6 were recomputed apart from `eval_reps.py` (per-opening means, the same resampling) and agree to the last digit.
All 288 rows name the right checkpoint, `stockfish_s5`, 200 games, 48 simulations and code `b72120f`. Each pod alone
shows each of the six gains. B3 is ahead of E32B on 96 of the 100 openings and behind on 2; B3 is ahead of B2 on 65
and behind on 31.

**The guard holds** (128 simulations): mate-in-2 B2 195, B3 195, C2 193, C3 193 of 200 (the bar is 183); mate-in-3 171,
170, 168, 167.

## 3. C — the held-out curves (reported)

| | seed 3 | seed 5 |
|---|---|---|
| Held-out cross-entropy at 1× / 2× / 3× | 2.1709 / 2.1426 / **2.1214** | 2.1736 / 2.1458 / **2.1235** |
| Training-row (probe) cross-entropy at 1× / 2× / 3× | 2.1764 / 2.1480 / 2.1261 | 2.1715 / 2.1431 / 2.1211 |
| Its minimum | at the end | 2.1228 at 131,500,032 |
| Top-1 agreement / value MSE at the end | 0.4112 / 0.0256 | 0.4172 / 0.0253 |

Held-out and training-row cross-entropy stay within 0.005 of each other to the end: after 4.14 passes nothing says
the network is memorising its rows. The second 44M samples took 0.028 nats off, the third 0.021.

## 4. The predictions

| Prediction | Outcome |
|---|---|
| K1 and K2 +0.005 to +0.030, point about +0.015, both above zero more likely than not | above zero; **+0.0788 and +0.0587, two to five times the top of the range** |
| K5 and K6 −0.005 to +0.020, the intervals include zero | **failed: +0.0287 and +0.0402, both above zero** |
| K3 and K4 +0.010 to +0.045, above zero | above zero; **+0.1074 and +0.0989, more than twice the top of the range** |
| L1 holds for both seeds, largest gap under 0.0015; L0, L2 hold; no skip | held: 0.0008 and 0.0009 |
| C: held-out 2.135–2.155 at 2×, 2.115–2.145 at 3×; minimum within 5M of the end; gap to training rows under +0.02 | held on every count |
| The instrument: E32B within ±0.012 of 0.5458, including zero | held: −0.0040 |
| The guard holds, mate-in-2 between 190 and 197 | held: 193 to 195 |
| Seed to seed includes zero at every budget | at 2× and 3× yes; **at 1× no, by 0.0005** (+0.0114 [+0.0005, +0.0222]; p2_af read −0.0031 for the same pair) |
| Pace 7,000–10,000 samples a second; a repetition about 16 minutes | held: about 9,400 and 7,800; 15 to 17 minutes |

The cross-entropy predictions held and the strength predictions were far too low: the forecast took p2_af's gain
(+0.031 for 19M more samples) and halved it for the next step, and the next step gave more than twice it.

## 5. Decision

The registered first row (2× over 1× shown; 3× over 2× shown): **B3 is the standing network**
(`runs/p2_ag/s3/size_31892957/final.pt`, sha256 `bdb75d5f…`), **and the budget is 132,000,768 samples. Still climbing
at three times: the next round goes further, Michael's choice of how far.**

As registered, this is a promotion against Stockfish 16 at skill 5 on the old 100-opening book and claims no more.

Readings the table does not cover (unregistered):

1. **The gain per step is falling but is not near zero.** Pooled, the first 44M past p2_af's budget were worth
   +0.069 and the second +0.034. From E32B's 0.542 to B3's 0.649 is about 78 Elo against this opponent by the logistic
   formula, which is not a rating.
2. **Short forced mates did not move.** Mate-in-3 reads 170 for B3 against 177 for E32B in p2_af's suite row; mate-in-2
   193–195 against 193. The gain is in general play.
3. **Pods agree with pods.** E32B read 0.5418 here and 0.5458 in p2_af, on four different pods. Scores from pod rounds
   can be set beside each other; scores from this box cannot be set beside either (RUNLOG-p2_af).
4. **The yardstick has room, not much.** At 0.65 against skill 5 a further +0.10 would start to compress; a stronger
   rung should be registered before it is needed, as skill 3 and skill 5 were.
5. **One retraining of the 44M point differs by a point.** E32C − E32B is +0.011 here and −0.003 in p2_af: the same
   two files, two sets of pods. That is the size of difference a single 48-against-48 contrast can throw up, and it is
   why each step was asked of both seeds.

## 6. Mechanics

- **Pods** (secure RTX 4090, $0.89/h, p2_af's image and stack):

  | pod | role | launched | job | results confirmed |
  |---|---|---|---|---|
  | `i3r6y3xmb4dgnq` (16 vCPU, 61 GB) | seed 5 | 18:00:17 | 18:06:06 – 21:54:34 | 21:59:52 |
  | `iuxkkpy77ejjj8` (16 vCPU, 62 GB) | seed 3 | 18:04:19, after 1 refusal | 18:12:19 – 22:50:41 | 22:54:37 |
  | `ekoc9nmr2ju1ka` (64 vCPU, 125 GB) | m1 | 22:54:40 | 22:58:19 – 01:01:33 | 01:06:07 |
  | `9sltfpghcm73w3` (32 vCPU, 125 GB) | m2 | 23:35:52, after 8 refusals | 23:40:32 – 02:47:31 | 02:51:45 |

  Every refusal was for capacity. No pod was lost and nothing was resumed.
- **The timed route** worked: about 6.1 and 5.1 MB/s to the two training pods (the probe counts the SSH set-up, so it
  reads low); no slow route this round. p2_af's tarball was reused and checked on each pod against p2_af's sha256 list.
- **Training pace:** about 9,400 and 7,800 samples a second, readings included.
- **Measurement pace:** m1 ran all 24 tasks at once on 64 vCPUs (17.4 GB of the GPU's 24 GB), about 1,030 s a
  repetition; m2 ran 16 at a time, about 920 s. The pulled-row confirmation, sorted in the C order since p2_af,
  passed first time on both pods.
- **Cost:** the balance read $10.15 at registration, the account topped itself up by $50 during training, and it read
  $47.29 at the end: **$12.85** (training about $7.9, measurement about $4.9), against $13–15 expected and $24.92
  worst.
- **The watch:** an hourly scheduled check into the session from launch to the end, beside the live log watch.
- **The box** stayed up throughout and did no GPU work.

## 7. Artefacts

`runs/p2_ag/`: `s3/` and `s5/` `size_31892957/{result.json, log.jsonl}`; `checks.json` (L1, L2, C);
`reps/<network>/m<pod>_b<block>/reps_*_r*.jsonl` (288 rows); `reps/{b2,b3,c2,c3}/ladder.jsonl` (the suite rows);
`p2ag_verdict_*.json` (twelve). `runs/p2_ag_driver.sh`. Not tracked: the checkpoints (`final.pt`, `at_44000256.pt`,
`at_88000512.pt`) and the pods' job logs.
