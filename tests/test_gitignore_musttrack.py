"""The .gitignore must never swallow a record the project depends on.

Four separate incidents across two sessions, each caught by hand after the fact:

  BLOCKED.md              ignored outright, contradicting AGENTS.md's own rule
  bare `data/`            ignored runs/data/ as a directory, so git could not
                          descend to reach the meta.json negations
  benchmarks/results.jsonl ignored, making a dated SHA-stamped record unversioned
  runs/**                 swallowed runs/ANCHORS.sha256 on the commit that added it

Whack-a-mole was losing, so this closes the class: the must-track list below is
the contract, and `git check-ignore` is the judge. Add to MUST_TRACK whenever a
new kind of record starts mattering.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# Paths (or glob patterns) that must never be ignored. Patterns are expanded
# against the working tree; a pattern matching nothing is itself a failure,
# because a record that has vanished is as bad as one that is ignored.
MUST_TRACK: list[str] = [
    "BLOCKED-*.md",
    "benchmarks/results.jsonl",
    "runs/ANCHORS.sha256",
    "runs/data/*/meta.json",
    "runs/*/metrics.jsonl",
    "runs/*/ladder.jsonl",  # the anchor ladder IS the M3 verdict
    "runs/p2_b/annotations.jsonl",  # why a timing row is anomalous
    "runs/*/config.yaml",  # the resolved config a run's rows are read against
    "tests/suites/*.epd",
    "TRAINING_STRATEGY.md",
    "PROGRESS.md",
    # The mate-in-2 tuning suite the eval-profile sweep was selected on (E10).
    "runs/data/*/mate_in_*.epd",
    # p2_c/p2_d record kinds (REVIEW-2026-10-21 P7): the Track 1 convertibility
    # scores, the registered-statistic replications and their verdict, and the
    # pair-score replay that found the skill-0 nondeterminism.
    "runs/p2_*/track1_ckpt_iter*.json",
    "runs/p2_d/p2_verdict_reps.json",
    "runs/p2_*/reps_iter*.jsonl",
    "runs/p2_c/ladder_pairscores.jsonl",
    # p2_j's K3 and L2 records (RUNLOG-p2_j).
    "runs/p2_*/p2_m4_iter*.json",
    "runs/p2_*/book_rows.json",
]

# Records that do not exist yet but must be reachable when they do. MUST_TRACK
# needs a file on disk, which cannot cover a rule written *before* the run that
# produces it — and "we'll remember to add the negation later" is how three of the
# four incidents above happened. `git check-ignore -q` answers for a hypothetical
# path, so the rule can be tested the day it is written.
MUST_REACH: list[str] = [
    "runs/p2_a/iterations.jsonl",  # a Phase 2 campaign's only durable narrative
    "runs/p2_a/provenance.json",  # the SHA and fingerprint that make it readable
    "runs/p2_b/ladder.jsonl",  # p2_b's passes, before p2_b has run
    "runs/p2_b/config.yaml",
    "runs/p2_a/ladder_diagnostic.jsonl",  # diagnostic passes, excluded from a verdict
    "runs/p2_a/triage_mate2_iter0050.json",  # the decomposition RUNLOG-p2_a cites
    "runs/p2_a/s4_flip_iter0050.json",
    # The next campaign's copies of the p2_c/p2_d record kinds, and a fresh
    # tuning suite harvested under a new name.
    "runs/p2_e/track1_ckpt_iter0020.json",
    "runs/p2_e/p2_verdict_reps.json",
    "runs/p2_e/reps_iter0020_r1.jsonl",
    "runs/p2_e/ladder_pairscores.jsonl",
    "runs/data/mate2_tune_fresh/mate_in_2.epd",
    # p2_e's bridge: p2_d/0020 re-measured on the fixed code (PREREG-p2_e Step 0).
    "runs/p2_e_bridge/ladder.jsonl",
    "runs/p2_e_bridge/reps_iter0020_r1.jsonl",
    "runs/p2_e_bridge/p2_verdict_reps.json",
    # A second diagnostic replay beside the first (the ladder skips a matchup
    # already in a file, so replays cannot share one).
    "runs/p2_e_bridge/ladder_diagnostic_r2.jsonl",
    # p2_e Addendum 3's control: p2_d's mid-run checkpoints, one verdict each.
    "runs/p2_d_midrun/reps_iter0005_r1.jsonl",
    "runs/p2_d_midrun/p2_verdict_reps_iter0005.json",
    # p2_f (PREREG-p2_f): Step 0's p2_e trajectory, and the judged trajectory.
    "runs/p2_e_midrun/reps_iter0005_r1.jsonl",
    "runs/p2_e_midrun/p2_verdict_reps_iter0005.json",
    "runs/p2_f/reps_iter0005_r1.jsonl",
    "runs/p2_f/p2_verdict_reps_iter0005.json",
    "runs/p2_f/p2_verdict_reps.json",
    "runs/p2_f/annotations.jsonl",
    # p2_g (PREREG-p2_g): Step 0a/0b, the shakedown, and the locally measured run.
    "runs/p2_f/startpos/reps_iter0020_r1.jsonl",
    "runs/p2_g_bridge/bridge_local.json",
    "runs/p2_g_bridge/bridge_pod.json",
    "runs/p2_g_shake/iterations.jsonl",
    "runs/p2_g/iterations.jsonl",
    "runs/p2_g/ladder.jsonl",
    "runs/p2_g/reps_iter0010_r1.jsonl",
    "runs/p2_g/p2_verdict_reps_iter0010.json",
    "runs/p2_g/p2_verdict_reps.json",
    "runs/p2_g/startpos/p2_verdict_reps.json",
    # p2_k (PREREG-p2_k): the arm-against-arm K1, and each arm's M4 and L2.
    "runs/p2_k_lr/p2k_verdict_lr_vs_cont.json",
    "runs/p2_k_cont/p2_m4_iter0020.json",
    "runs/p2_k_lr/book_rows.json",
    # p2_l (PREREG-p2_l): Step 0's climb and start reference at the rung, and the round's readings at it.
    "runs/p2_k_lr/climb_s1/reps_iter0020_r1.jsonl",
    "runs/p2_k_lr/sf3/reps_iter0020_r1.jsonl",
    "runs/p2_l/sf3/reps_iter0040_r6.jsonl",
    "runs/p2_l/sf3/p2_verdict_reps_iter0010.json",
    "runs/p2_l/sf3/p2_verdict_reps.json",
    # p2_m (PREREG-p2_m): the restart-against-resume verdicts and each arm's readings at skill 3.
    "runs/p2_m_init/sf3/p2m_verdict_init_vs_resume.json",
    "runs/p2_m_init/sf3/p2m_verdict_init_vs_resume_iter10.json",
    "runs/p2_m_resume/sf3/reps_iter0060_r6.jsonl",
    "runs/p2_m_resume/iterations.jsonl",
    # p2_n (PREREG-p2_n): the six-rep early step and the climb after it, at skill 3.
    "runs/p2_n/sf3/p2_verdict_reps_iter0010_six.json",
    "runs/p2_n/sf3/p2_verdict_reps_0040_vs_0010.json",
    "runs/p2_n/sf3/reps_iter0010_r6.jsonl",
    # p2_o (PREREG-p2_o): the second step-down's arm-against-arm K1 and each arm's skill-3 readings.
    "runs/p2_o_lr/sf3/p2o_verdict_lr_vs_cont.json",
    "runs/p2_o_cont/sf3/reps_iter0020_r6.jsonl",
    "runs/p2_o_lr/p2_m4_iter0020.json",
    # p2_p (PREREG-p2_p): the replication's K1 and the two seeds pooled.
    "runs/p2_p_lr/sf3/p2p_verdict_lr_vs_cont.json",
    "runs/p2_p_lr/sf3/p2p_verdict_pooled_o_and_p.json",
    "runs/p2_p_cont/sf3/reps_iter0020_r6.jsonl",
    # p2_q (PREREG-p2_q): Step 0's climb from skill 5, the start reference at the rung, and the round at it.
    "runs/p2_p_lr/climb_s5/reps_iter0020_r1.jsonl",
    "runs/p2_p_lr/sf5/reps_iter0020_r6.jsonl",
    "runs/p2_q/sf5/p2_verdict_reps.json",
    "runs/p2_q/sf5/p2_verdict_reps_0040_vs_0010.json",
    "runs/p2_q/sf3/reps_iter0040_r3.jsonl",
    # p2_r (PREREG-p2_r): self-play search 128 against 48, K1 at skill 5 and each arm's readings.
    "runs/p2_r_sims/sf5/p2r_verdict_sims_vs_cont.json",
    "runs/p2_r_cont/sf5/reps_iter0020_r6.jsonl",
    "runs/p2_r_sims/sf3/reps_iter0020_r3.jsonl",
    # p2_s (PREREG-p2_s): the two lines' endpoints at skill 5, and K1.
    "runs/p2_s_down/sf5/p2s_verdict_down_vs_cont.json",
    "runs/p2_s_cont/sf5/reps_iter0030_r6.jsonl",
    "runs/p2_s_sims/sf5/reps_iter0020_r3.jsonl",
    # DIAG-2026-11-07-where-points-go: the games and the report.
    "runs/diag_points/p2_s_cont_0030/games_r1.jsonl",
    "runs/diag_points/p2_s_cont_0030/where_points_go.json",
    # p2_t (PREREG-p2_t): the teacher ring's description, the agreement readings, K1.
    "runs/p2_t_teach/teacher/teacher.json",
    "runs/p2_t_teach/teacher/meta.json",
    "runs/p2_t_teach_down/teacher_agreement_iter0010.json",
    "runs/p2_t_teach_down/sf5/p2t_verdict_teach_vs_ctl.json",
    # p2_u (PREREG-p2_u): the fresh teacher ring's description, the agreement readings, K1.
    "runs/p2_u_fresh/teacher/teacher.json",
    "runs/p2_u_fresh_down/teacher_agreement_iter0010.json",
    "runs/p2_u_fresh_down/sf5/p2u_verdict_fresh_vs_stale.json",
    # p2_v (PREREG-p2_v): the agreement readings (held-out and training ring), K1.
    "runs/p2_v_half_down/teacher_agreement_iter0010.json",
    "runs/p2_v_half_down/teacher_agreement_train_iter0010.json",
    "runs/p2_v_half_down/sf5/p2v_verdict_half_vs_quarter.json",
    # p2_w (PREREG-p2_w): the agreement readings (held-out and training ring), K1, K1b, K0 and K0b.
    "runs/p2_w_wide_down/teacher_agreement_iter0010.json",
    "runs/p2_w_wide_down/teacher_agreement_train_iter0010.json",
    "runs/p2_w_wide_down/sf5/p2w_verdict_wide_vs_quarter.json",
    "runs/p2_w_wide_down/sf5/p2w_verdict_wide_vs_half.json",
    "runs/p2_w_quarter_down/teacher_agreement_iter0010.json",
    "runs/p2_w_quarter_down/teacher_agreement_train_iter0010.json",
    "runs/p2_w_quarter_down/sf5/p2w_verdict_quarter_replicate.json",
    "runs/p2_w_quarter_down/sf5/p2w_verdict_quarter_vs_p2v_half.json",
    # p2_x (PREREG-p2_x): the gauntlet's games, PGN and rating (K1-K3), and P1's parity reports.
    "runs/bench/p2_x/games.jsonl",
    "runs/bench/p2_x/games.pgn",
    "runs/bench/p2_x/rating.json",
    "runs/bench/p2_x/k2.json",  # Addendum A: K2's two families' fits
    "runs/bench/uci_parity_cpu.json",
    "runs/bench/uci_parity_cuda.json",
    # p2_y (PREREG-p2_y): the new games, and every fit on the analysis set (K1-K3, the eight-opponent rate).
    "runs/bench/p2_y/games.jsonl",
    "runs/bench/p2_y/games.pgn",
    "runs/bench/p2_y_all/rating.json",
    "runs/bench/p2_y_all/k3.json",
    "runs/bench/p2_y_all/k2_hoichess.json",
    "runs/bench/p2_y_all/k2_micromax.json",
    "runs/bench/p2_y_all/k2_shallowblue.json",
    "runs/bench/p2_y_sens/rating.json",  # U: the sensitivity refit
    "runs/lichess/a/games/x vs y - abcd1234.pgn",  # lichess_a: one rated game record
    "runs/lichess/a/recovered/LvDiK8yT.pgn",  # the game the second freeze cut off, from Lichess
    "runs/lichess/a/rating_fit.json",  # lichess_a K2
    "runs/lichess/a/rating_lichess.json",  # lichess_a K1
    "runs/lichess/a/config-rated.yml",
    "runs/lichess/a/watch.sh",
    "runs/lichess/a/launch_epoch",
    "runs/lichess/a/bot.log",
    "runs/lichess/smoke/games/x vs y - abcd1234.pgn",
    "runs/bench/uci_parity_cpu_e32.json",  # lichess_a P1
    "runs/p2_af_driver.sh",  # p2_af: the driver itself
    "runs/p2_af/stage/rings.sha256",
    "runs/p2_af/e32b/size_31892957/result.json",
    "runs/p2_af/e32c/size_31892957/log.jsonl",
    "runs/p2_af/checks.json",
    "runs/p2_af/reps/e32b/m1_b1/reps_final_r1.jsonl",
    "runs/p2_af/reps/e32r/m2_b4/reps_at_24750080_r6.jsonl",
    "runs/p2_af/reps/e32/m1_b2/reps_best_r3.jsonl",
    "runs/p2_af/reps/e32c/ladder.jsonl",  # the suite row (the guard)
    "runs/p2_af/p2af_verdict_e32b_vs_e32.json",  # K1
    "runs/p2_ag_driver.sh",  # p2_ag: the driver itself
    "runs/p2_ag/s3/size_31892957/result.json",
    "runs/p2_ag/s5/size_31892957/log.jsonl",
    "runs/p2_ag/checks.json",
    "runs/p2_ag/reps/b3/m1_b1/reps_final_r1.jsonl",
    "runs/p2_ag/reps/c2/m2_b4/reps_at_88000512_r6.jsonl",
    "runs/p2_ag/reps/b2/ladder.jsonl",  # the suite row (the guard)
    "runs/p2_ag/p2ag_verdict_b2_vs_e32b.json",  # K1
    "runs/p2_ah_driver.sh",  # p2_ah: the driver itself
    "runs/p2_ah/s3/size_31892957/result.json",
    "runs/p2_ah/s5/size_31892957/log.jsonl",
    "runs/p2_ah/s3/size_31892957/extend_check.json",  # the loaded state's reading (the gate)
    "runs/p2_ah/checks.json",
    "runs/p2_ah/reps/b9/m1_b1/reps_final_r1.jsonl",
    "runs/p2_ah/reps/c6/m2_b4/reps_at_264000512_r6.jsonl",
    "runs/p2_ah/reps_s8/b9/m2_b3/reps_final_r1.jsonl",  # the ladder reading
    "runs/p2_ah/reps/b6/ladder.jsonl",  # the suite row (the guard)
    "runs/p2_ah/p2ah_verdict_b6_vs_b3.json",  # K1
    "runs/bench/p2_y_sens/k3.json",
    "runs/bench/p2_y_sens/k2_micromax.json",
    # DIAG-2026-11-13 capacity-or-data: the pool's record, the curve and the strength aside.
    "runs/diag_cod/pool/pool.json",
    "runs/diag_cod/teacher/teacher.json",
    "runs/diag_cod/curve/summary.json",
    "runs/diag_cod/curve/size_4000000/result.json",
    "runs/diag_cod/curve/size_4000000/log.jsonl",
    "runs/diag_cod/curve/size_4000000/sf5/diag_verdict_vs_start.json",
    "runs/diag_cod/curve/size_4000000/sf5/reps_best_r1.jsonl",  # a best.pt's reps (the DIAG's, p2_aa's)
    # p2_aa (PREREG-p2_aa): R's curve records, the reps, the suite row and the verdicts.
    "runs/p2_aa/r/size_4000000/result.json",
    "runs/p2_aa/r/size_4000000/log.jsonl",
    "runs/p2_aa/r_sf5/reps_best_r12.jsonl",
    "runs/p2_aa/d4_sf5_more/reps_best_r6.jsonl",
    "runs/p2_aa/start_sf5_more/reps_iter0010_r6.jsonl",
    "runs/p2_aa/r_ladder.jsonl",
    "runs/p2_aa/p2aa_verdict_r_vs_start.json",
    "runs/p2_aa/p2aa_verdict_d4_vs_start.json",
    "runs/p2_aa/p2aa_verdict_r_vs_d4.json",
    # p2_ab (PREREG-p2_ab): pool 2's record, its ring's record, E8's curve, reps, suite row and verdicts.
    "runs/p2_ab/pool/pool.json",
    "runs/p2_ab/pool/meta.json",
    "runs/p2_ab/teacher/teacher.json",
    "runs/p2_ab/teacher/meta.json",
    "runs/p2_ab/e8/size_8000000/result.json",
    "runs/p2_ab/e8/size_8000000/log.jsonl",
    "runs/p2_ab/e8_sf5/reps_best_r12.jsonl",
    "runs/p2_ab/e8_ladder.jsonl",
    "runs/p2_ab/p2ab_verdict_e8_vs_4m.json",
    "runs/p2_ab/p2ab_verdict_e8_vs_start.json",
    # p2_ac (PREREG-p2_ac): pool 3's records and checks, the Lichess record, the ring's record, E32's curve, reps,
    # suite row and verdicts.
    "runs/p2_ac/pool/pool.json",
    "runs/p2_ac/pool/meta.json",
    "runs/p2_ac/pool_sources.txt",
    "runs/p2_ac/pool_build.log",
    "runs/p2_ac/pool_l1_check.txt",
    "runs/p2_ac/legals_check.txt",
    "runs/p2_ac/lichess.json",
    "runs/p2_ac/launch_watch.log",
    "runs/p2_ac/teacher/teacher.json",
    "runs/p2_ac/teacher/meta.json",
    "runs/p2_ac/e32/size_31892957/result.json",
    "runs/p2_ac/e32/size_31892957/log.jsonl",
    "runs/p2_ac/e32_sf5/reps_best_r24.jsonl",
    "runs/p2_ac/e8_sf5_more/reps_best_r12.jsonl",
    "runs/p2_ac/e32_ladder.jsonl",
    "runs/p2_ac/p2ac_verdict_e32_vs_e8.json",
    "runs/p2_ac/p2ac_verdict_e32_vs_4m.json",
    "runs/p2_ac/p2ac_verdict_e32_vs_start.json",
    # p2_ad (PREREG-p2_ad): the rings' records and check, each arm's curve, reps, suite rows and verdicts.
    "runs/p2_ad/ring_selfplay/subset.json",
    "runs/p2_ad/ring_selfplay/meta.json",
    "runs/p2_ad/ring_selfplay/teacher.json",
    "runs/p2_ad/ring_lichess/subset.json",
    "runs/p2_ad/ring_lichess/meta.json",
    "runs/p2_ad/ring_lichess/teacher.json",
    "runs/p2_ad/rings_build.log",
    "runs/p2_ad/rings_l1_check.txt",
    "runs/p2_ad/s17/size_16845607/result.json",
    "runs/p2_ad/s17/size_16845607/log.jsonl",
    "runs/p2_ad/h17/size_16845607/result.json",
    "runs/p2_ad/h17/size_16845607/log.jsonl",
    "runs/p2_ad/s17_sf5_a/reps_best_r12.jsonl",
    "runs/p2_ad/s17_sf5_b/reps_best_r12.jsonl",
    "runs/p2_ad/h17_sf5_a/reps_best_r12.jsonl",
    "runs/p2_ad/h17_sf5_b/reps_best_r12.jsonl",
    "runs/p2_ad/s17_ladder.jsonl",
    "runs/p2_ad/h17_ladder.jsonl",
    "runs/p2_ad/p2ad_verdict_h17_vs_s17.json",
    "runs/p2_ad/p2ad_verdict_s17_vs_e8.json",
    "runs/p2_ad/p2ad_verdict_h17_vs_e8.json",
    "runs/p2_ad/p2ad_verdict_e32_vs_s17.json",
    "runs/p2_ad/p2ad_verdict_e32_vs_h17.json",
    # p2_ae (PREREG-p2_ae): generation records, pool 4's record and check, the ring's record, each arm's curve, reps,
    # suite rows and verdicts.
    "runs/p2_ae/gen0/state.json",
    "runs/p2_ae/gen0/provenance.json",
    "runs/p2_ae/gen0/generate.jsonl",
    "runs/p2_ae/gen0/job.log",
    "runs/p2_ae/gen5/state.json",
    "runs/p2_ae/gen0/replay/meta.json",
    "runs/p2_ae/pool/pool.json",
    "runs/p2_ae/pool/meta.json",
    "runs/p2_ae/pool_l1_check.txt",
    "runs/p2_ae/teacher/teacher.json",
    "runs/p2_ae/teacher/meta.json",
    "runs/p2_ae/f26/size_25691214/result.json",
    "runs/p2_ae/f26/size_25691214/log.jsonl",
    "runs/p2_ae/f17/size_16845607/result.json",
    "runs/p2_ae/f17/size_16845607/log.jsonl",
    "runs/p2_ae/f26_sf5_b/reps_best_r12.jsonl",
    "runs/p2_ae/f17_sf5_b/reps_best_r12.jsonl",
    "runs/p2_ae/s17_sf5_b/reps_best_r12.jsonl",
    "runs/p2_ae/f26_ladder.jsonl",
    "runs/p2_ae/f17_ladder.jsonl",
    "runs/p2_ae/p2ae_verdict_f26_vs_s17.json",
    "runs/p2_ae/p2ae_verdict_f17_vs_s17.json",
    "runs/p2_ae/p2ae_verdict_f26_vs_f17.json",
    "runs/p2_ae/p2ae_verdict_f26_vs_e32.json",
    "runs/p2_ae/p2ae_verdict_s17_drift.json",
]

# The counterpart: things that must STAY ignored. A well-meant negation that
# accidentally starts tracking 75 MB checkpoints is the opposite failure.
MUST_IGNORE: list[str] = [
    "runs/phase1_anchor.pt",
    # p2_x: opponent binaries extracted from their packages, and tooling smoke games (not data).
    "runs/bench/engines/hoichess/usr/games/hoichess",
    "runs/bench/smoke/games.jsonl",
    # p2_y: the analysis set is a concatenation of two tracked files, regenerable; engine sources and builds.
    "runs/bench/p2_y_all/games.jsonl",
    "runs/bench/p2_y_sens/games.jsonl",
    "runs/diag_cod/pool/boards.dat",  # the pool and its labels are regenerable, gigabytes
    "runs/diag_cod/teacher_labels/shard_000.jsonl",
    "runs/diag_cod/curve/size_4000000/best.pt",
    "runs/p2_aa/r/size_4000000/best.pt",
    "runs/p2_ab/pool/boards.dat",
    "runs/p2_ab/teacher_labels/shard_000.jsonl",
    "runs/p2_ab/e8/size_8000000/best.pt",
    "runs/p2_ac/pool/boards.dat",
    "runs/p2_ac/pool/legals.dat",
    "runs/p2_ac/teacher/boards.dat",
    "runs/p2_ac/teacher_labels/shard_p0_000.jsonl",
    "runs/p2_ac/e32/size_31892957/best.pt",
    "runs/p2_ac/e32/size_31892957/ce_rows.npy",
    "runs/p2_ac/pods/pod_0",
    "runs/p2_ac/pool_stage/part0/meta.json",
    "runs/p2_ad/ring_selfplay/boards.dat",
    "runs/p2_ad/ring_lichess/legals.dat",
    "runs/p2_ad/s17/size_16845607/best.pt",
    "runs/p2_ad/h17/size_16845607/ce_rows.npy",
    "runs/p2_ad/s17/summary.json",
    "runs/p2_ae/gen0/replay/boards.dat",
    "runs/p2_ae/pool/boards.dat",
    "runs/p2_ae/teacher/legals.dat",
    "runs/p2_ae/teacher_labels/shard_p0_000.jsonl",
    "runs/p2_ae/f26/size_25691214/best.pt",
    "runs/p2_ae/pods/gen_0",
    "runs/p2_ae/pool_stage/part0/meta.json",
    # Views and staging copies: a meta.json there is a copy, never a record.
    "runs/_ringview/p2_q/meta.json",
    "runs/diag_cod/pool_stage/meta.json",
    "runs/p2_ab/pool_stage/meta.json",
    "runs/p2_aa/r/size_4000000/ce_rows.npy",
    "runs/diag_cod/curve/size_4000000/ce_rows.npy",
    "runs/bench/engines/micromax-src/umax4_8w.c",
    "runs/bench/engines/shallowblue-src/shallow-blue/shallowblue",
    "runs/bench/smoke_p2_y/games.jsonl",
    "runs/phase1_c/final.pt",
    "runs/data/mate2_tune_500/keymoves.dat",  # the .epd negation must not widen to data
    "runs/p2_t_teach/teacher/boards.dat",  # the teacher ring's arrays (about 0.5 GB)
    "runs/p2_t_teach/teacher_labels/shard_000.jsonl",  # the raw engine readings (about 0.1 GB)
    "runs/diag_points/p2_s_cont_0030/annot_r1.jsonl",  # regenerable from the games
    ".venv/bin/python",
]


def _is_git_repo() -> bool:
    return (REPO / ".git").exists()


def _check_ignored(path: str) -> bool:
    """True if git ignores ``path``. Uses check-ignore's exit status (0 = ignored)."""
    result = subprocess.run(
        ["git", "-C", str(REPO), "check-ignore", "-q", path],
        capture_output=True,
        check=False,
    )
    return result.returncode == 0


pytestmark = pytest.mark.skipif(
    not _is_git_repo(), reason="not a git repository — nothing to check"
)


@pytest.mark.parametrize("pattern", MUST_TRACK)
def test_must_track_paths_are_not_ignored(pattern: str) -> None:
    matches = sorted(REPO.glob(pattern))
    assert matches, f"{pattern!r} matched no file — the record it names is missing"

    ignored = [
        str(p.relative_to(REPO)) for p in matches if _check_ignored(str(p.relative_to(REPO)))
    ]
    assert not ignored, (
        f"{pattern!r} is gitignored: {ignored}\n"
        "These are project records, not build output. Add a negation to .gitignore."
    )


@pytest.mark.parametrize("path", MUST_REACH)
def test_future_records_are_already_reachable(path: str) -> None:
    """The negation must be in place before the run that produces the record."""
    assert not _check_ignored(path), (
        f"{path!r} would be gitignored. A run that writes it would produce a record "
        "git silently drops — add a negation to .gitignore."
    )


@pytest.mark.parametrize("path", MUST_IGNORE)
def test_must_ignore_paths_stay_ignored(path: str) -> None:
    """Guard the other direction: negations must not start tracking large blobs."""
    if not (REPO / path).exists():
        pytest.skip(f"{path} not present in this working tree")
    assert _check_ignored(path), (
        f"{path!r} is NOT ignored — a .gitignore negation has gone too wide. "
        "Checkpoints and the venv must never enter the repository."
    )
