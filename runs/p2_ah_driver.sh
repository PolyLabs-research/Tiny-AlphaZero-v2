#!/usr/bin/env bash
# p2_ah (PREREG-p2_ah), end to end, as the transient user unit taz-p2ah. Nothing trains or plays on this box:
# it launches pods, stages them, pulls their results and scores them. Phases, each skipped once its output exists:
#   S. here, once: the five teacher rings as one zstd tarball and their sha256 list (p2_af's, reused: the same rings)
#   T. two training pods in parallel, seed 3 and seed 5: scripts/distill_curve.py --extend, from p2_ag's state at
#      132,000,768 samples (weights, AdamW state and sampler state of one moment) to 396,000,256, --select final,
#      --keep-at 264,000,512; log pulled every 5 min, the resumable last.pt every 15 min; a pod lost before its
#      results are pulled is relaunched (three pods an arm at most) and resumes
#   C. here: the carried log against p2_ag's, the loaded state's reading (extend_check), L2 (counts), the curve
#   R. two measurement pods in parallel, each: cloud/pod_reps.sh, four blocks of six skill-5 reps for each of
#      B3, C3 (p2_ag's, at 132M) and B6, C6, B9, C9 (24 reps a network a pod, 48 in all), then the ladder reading:
#      B3 and B9 at skills 6, 7 and 8, four reps each a pod (8 in all for each network at each skill); pod m1 also
#      plays the four suite rows
#   V. here: the verdicts
# Every pod launch is a secure RTX 4090 under cloud/limits; nothing else is spent. As runs/p2_ag_driver.sh.
set -uo pipefail
cd /home/michael/Documents/dev/chess
LOG=runs/p2_ah_driver.console.log
RP=(.venv/bin/python scripts/runpod_pod.py)
PY=.venv/bin/python
D=runs/p2_ah
STAGE=runs/p2_af/stage   # the tarball and sha256 list p2_af made: the rings have not changed
START=runs/p2_w_quarter_down/ckpt_iter0010.pt
CFG=runs/p2_w_quarter_down/config.yaml
RINGS="runs/p2_u_fresh/teacher runs/diag_cod/teacher runs/p2_ab/teacher runs/p2_ac/teacher runs/p2_u_fresh/teacher_holdout"
ROWS=31892957
B=396000256         # the budget: 386,719 batches of 1,024, nine times p2_af's
K3X=132000768       # p2_ag's budget, where each seed's saved state stands: 128,907 batches
K6X=264000512       # the kept point: 257,813 batches
P=runs/p2_ag
B3=$P/s3/size_$ROWS/final.pt                 # the standing network: seed 3 at 132M
C3=$P/s5/size_$ROWS/final.pt                 # seed 5 at 132M
B6=$D/s3/size_$ROWS/at_$K6X.pt
B9=$D/s3/size_$ROWS/final.pt
C6=$D/s5/size_$ROWS/at_$K6X.pt
C9=$D/s5/size_$ROWS/final.pt
TRAIN_HOURS=11      # $9.79 a pod at $0.89/h; 264M more samples take 7.8 to 9.8 h at the paces seen
REPS_HOURS=6
log() { echo "$(date -u +%FT%T+00:00) $*" >> "$LOG"; }
retry() {  # TRIES PAUSE CMD...
  local n=$1 pause=$2 i; shift 2
  for i in $(seq 1 "$n"); do "$@" && return 0; [ "$i" -lt "$n" ] && sleep "$pause"; done
  return 1
}
alive() {  # three tries 20 s apart; output captured before grep (RUNLOG-p2_ab, RUNLOG-p2_ac)
  local s
  for _ in 1 2 3; do s=$("${RP[@]}" status 2> /dev/null) && grep -q "^$1 " <<< "$s" && return 0; sleep 20; done
  return 1
}
rsh() { retry 3 20 "${RP[@]}" ssh "$@"; }  # POD -- COMMAND
launch() {  # TAG HOURS VCPU RAM DISK -> echoes the pod id or nothing
  local out POD=""
  for try in $(seq 1 72); do  # 6 h of 5-minute retries
    out=$("${RP[@]}" launch --gpu "RTX 4090" --cloud SECURE --hours "$2" --tag "$1" --vcpu "$3" --ram "$4" --disk "$5" --yes 2>&1)
    echo "$out" >> "$LOG"
    POD=$(echo "$out" | grep -oP '^launched \K\S+' || true)
    [ -n "$POD" ] && break
    log "$1: launch try $try refused; retrying in 5 min"
    sleep 300
  done
  echo "$POD"
}
same_sums() {  # POD FILE...: the files' sha256 on the pod equal those here
  local POD=$1 remote here; shift
  remote=$(rsh "$POD" -- "cd /root/chess && sha256sum $*" 2>> "$LOG" | sort)
  here=$(sha256sum "$@" 2> /dev/null | sort)
  [ -n "$remote" ] && [ "$remote" = "$here" ]
}
start_job() {  # POD PULL_WAIT_S JOB: under cloud/pod_job.sh, once; seen running
  local POD=$1 wait=$2 job=$3
  rsh "$POD" -- "test -e /root/taz/work/lifecycle.log || { nohup setsid bash /root/taz/pod_job.sh /root/taz/work $wait -- bash -c '$job' > /dev/null 2>&1 < /dev/null & }" >> "$LOG" 2>&1
  sleep 20
  rsh "$POD" -- test -e /root/taz/work/lifecycle.log 2>> "$LOG"
}
mkdir -p $D/pods $STAGE
log "armed (pid $$) at $(git rev-parse --short HEAD)"

# --- S. the rings, packed once -------------------------------------------------------------------
if [ ! -s $STAGE/rings.sha256 ] || [ ! -s $STAGE/rings.tar.zst ]; then
  log "packing the rings (about 33 GB, to about 2.3 GB)"
  # shellcheck disable=SC2086  # RINGS is a list of paths, on purpose
  find $RINGS -type f | sort | xargs sha256sum > $STAGE/rings.sha256.tmp || { log "sha256 of the rings FAILED"; exit 1; }
  # shellcheck disable=SC2086
  tar -cf - $RINGS | zstd -T4 -3 -q -o $STAGE/rings.tar.zst.tmp || { log "packing FAILED"; exit 1; }
  mv $STAGE/rings.tar.zst.tmp $STAGE/rings.tar.zst
  mv $STAGE/rings.sha256.tmp $STAGE/rings.sha256
  log "packed: $(du -h $STAGE/rings.tar.zst | cut -f1), $(wc -l < $STAGE/rings.sha256) files"
fi

# --- T. training ----------------------------------------------------------------------------------
stage_train() {  # ARM SEED POD
  local arm=$1 seed=$2 POD=$3 out=$D/$1/size_$ROWS from=$P/$1/size_$ROWS ok
  retry 3 30 bash cloud/stage_pod.sh "$POD" $START $CFG $from/final.pt >> "$LOG" 2>&1 || { log "$arm: staging failed 3 times on $POD"; return 1; }
  # The state to extend, and its log (which comes with the code): both as they are here.
  same_sums "$POD" $START $CFG $from/final.pt $from/log.jsonl || { log "$arm: start, config, state or log sha256 mismatch on $POD"; return 1; }
  # The route first (RUNLOG-p2_af: one pod took the tarball at 10 MB/s, the other at 0.5): 20 MB, timed.
  local t0 t1 rate
  t0=$(date +%s.%N); head -c 20000000 $STAGE/rings.tar.zst | "${RP[@]}" ssh "$POD" -- "cat > /dev/null" 2>> "$LOG"; t1=$(date +%s.%N)
  rate=$($PY -c "import sys; print(round(20 / max(float(sys.argv[2]) - float(sys.argv[1]), 0.01), 1))" "$t0" "$t1")
  log "$arm: route to $POD about $rate MB/s$($PY -c "import sys; print(' (SLOW ROUTE: the tarball will take over 15 minutes)' if float(sys.argv[1]) < 2.3 else '')" "$rate")"
  retry 3 30 "${RP[@]}" push "$POD" $STAGE/rings.tar.zst /root/taz/rings.tar.zst >> "$LOG" 2>&1 || { log "$arm: rings not pushed"; return 1; }
  retry 3 30 "${RP[@]}" push "$POD" $STAGE/rings.sha256 /root/taz/rings.sha256 >> "$LOG" 2>&1 || return 1
  ok=$(rsh "$POD" -- "cd /root/chess && zstd -dc /root/taz/rings.tar.zst | tar -xf - && sha256sum --quiet -c /root/taz/rings.sha256 && echo RINGS_OK" 2>> "$LOG")
  grep -q RINGS_OK <<< "$ok" || { log "$arm: the rings on $POD do not match their sha256 list"; return 1; }
  if [ -s $out/last.pt ]; then  # a relaunch: the state pulled from the lost pod; distill_curve resumes from it
    rsh "$POD" -- mkdir -p /root/chess/$out >> "$LOG" 2>&1
    retry 3 30 "${RP[@]}" push "$POD" $out/last.pt /root/chess/$out/last.pt >> "$LOG" 2>&1 || { log "$arm: last.pt not pushed"; return 1; }
    retry 3 30 "${RP[@]}" push "$POD" $out/extend_check.json /root/chess/$out/extend_check.json >> "$LOG" 2>&1 || { log "$arm: extend_check.json not pushed"; return 1; }
    log "$arm: resuming from the pulled last.pt"
  fi
  # The rings are read into the page cache first (the sampler does 82,000 samples/s from memory, 900 from disk).
  local job="cd /root/chess && cat runs/p2_u_fresh/teacher/*.dat runs/diag_cod/teacher/*.dat runs/p2_ab/teacher/*.dat \
runs/p2_ac/teacher/*.dat > /dev/null; PYTHONUNBUFFERED=1 python3 scripts/distill_curve.py --start $START \
--d1 runs/p2_u_fresh/teacher --new runs/diag_cod/teacher --new runs/p2_ab/teacher --new runs/p2_ac/teacher \
--holdout runs/p2_u_fresh/teacher_holdout --sizes $ROWS --max-samples $B --select final --keep-at $K6X \
--extend $from/final.pt --seed $seed --out $D/$arm --device cuda"
  start_job "$POD" 7200 "$job" || { log "$arm: job not seen running on $POD"; return 1; }
}
watch_train() {  # ARM POD -> 0 pulled, 1 pod lost (relaunch and resume), 2 stop for a human
  local arm=$1 POD=$2 out=$D/$1/size_$ROWS n=0 code gap last
  mkdir -p $out
  while :; do
    alive "$POD" || { log "$arm: pod $POD gone before its results were pulled"; return 1; }
    "${RP[@]}" pull "$POD" /root/chess/$out/log.jsonl $out/ >> "$LOG" 2>&1
    [ $((n % 3)) -eq 2 ] && "${RP[@]}" pull "$POD" /root/chess/$out/last.pt $out/ >> "$LOG" 2>&1
    if [ ! -e $D/pods/start_ok_$arm ]; then
      # The loaded state, measured on the pod before any update, against the reading p2_ag logged for it.
      # distill_curve.py stops by itself outside 0.003; this is the record, and a second look.
      "${RP[@]}" pull "$POD" /root/chess/$out/extend_check.json $out/ >> "$LOG" 2>&1
      if [ -s $out/extend_check.json ]; then
        gap=$($PY -c "import json,sys; c=json.load(open(sys.argv[1])); print(c['measured_ce'], c['logged_ce'], c['diff'])" $out/extend_check.json)
        if $PY -c "import json,sys; sys.exit(0 if abs(json.load(open(sys.argv[1]))['diff']) <= 0.003 else 1)" $out/extend_check.json; then
          touch $D/pods/start_ok_$arm; log "$arm: the loaded state reads, logged, gap: $gap"
        else
          log "$arm: the loaded state reads, logged, gap: $gap: NOT the same network or data; terminating $POD for a human"
          "${RP[@]}" terminate "$POD" >> "$LOG" 2>&1
          return 2
        fi
      fi
    fi
    if rsh "$POD" -- test -e /root/taz/work/DONE 2> /dev/null; then
      code=$(rsh "$POD" -- cat /root/taz/work/job.exit 2> /dev/null)
      "${RP[@]}" pull "$POD" /root/chess/$D/$arm/ $D/$arm/ >> "$LOG" 2>&1
      "${RP[@]}" pull "$POD" /root/taz/work/job.log $D/$arm/job.log >> "$LOG" 2>&1
      if [ "$code" = 0 ] && same_sums "$POD" $out/final.pt $out/at_$K6X.pt $out/result.json $out/log.jsonl $out/extend_check.json; then
        rsh "$POD" -- touch /root/taz/work/PULLED >> "$LOG" 2>&1
        rm -f $out/last.pt
        touch $D/pods/train_pulled_$arm
        log "$arm: trained and pulled; PULLED written"
        return 0
      elif [ -z "$code" ] || [ "$code" = 0 ]; then
        log "$arm: DONE; job.exit or the pulled files not confirmed this round; trying again"
      else
        log "$arm: DONE with exit '$code' (job.log pulled); a human must decide (the pod waits 2 h)"
        return 2
      fi
    fi
    last=$(tail -n 1 $out/log.jsonl 2> /dev/null | $PY -c "import json,sys; r=json.loads(sys.stdin.read() or '{}'); print(r.get('samples', 0), r.get('teacher_policy_ce', ''))" 2> /dev/null)
    log "$arm: training on $POD, at ${last:-0}"
    n=$((n + 1)); sleep 300
  done
}
train_arm() {  # ARM SEED
  local arm=$1 seed=$2 POD attempt rc
  [ -e $D/pods/train_pulled_$arm ] && return 0
  for attempt in 1 2 3; do
    POD=$(cat $D/pods/train_$arm 2> /dev/null || true)
    if [ -z "$POD" ] || ! alive "$POD"; then
      POD=$(launch p2ah-$arm $TRAIN_HOURS 16 60 100)
      [ -n "$POD" ] || { log "$arm: no pod after 72 tries"; break; }
      log "$arm: pod $POD launched (attempt $attempt)"
      if retry 2 30 "${RP[@]}" wait-ssh "$POD" >> "$LOG" 2>&1 && stage_train "$arm" "$seed" "$POD"; then
        echo "$POD" > $D/pods/train_$arm
        log "$arm: job started on $POD (seed $seed)"
      else
        log "$arm: terminating $POD"; "${RP[@]}" terminate "$POD" >> "$LOG" 2>&1
        rm -f $D/pods/train_$arm
        continue
      fi
    fi
    watch_train "$arm" "$POD"; rc=$?
    [ $rc -eq 0 ] && return 0
    [ $rc -eq 2 ] && break
    rm -f $D/pods/train_$arm
  done
  touch $D/pods/train_$arm.gaveup
  log "$arm: gave up; a human must decide"
  return 1
}
if [ ! -e $D/pods/train_pulled_s3 ] || [ ! -e $D/pods/train_pulled_s5 ]; then
  train_arm s3 3 &
  sleep 60  # stagger: the API rate-limits
  train_arm s5 5 &
  wait
  { [ -e $D/pods/train_pulled_s3 ] && [ -e $D/pods/train_pulled_s5 ]; } || { log "training incomplete; stopping for a human"; exit 0; }
fi

# --- C. checks ------------------------------------------------------------------------------------
if [ ! -s $D/checks.json ]; then
  $PY - "$D" "$ROWS" "$B" "$K3X" "$K6X" "$P" <<'EOF' >> "$LOG" 2>&1 || { log "checks FAILED to run"; exit 1; }
import hashlib, json, sys
from pathlib import Path
d, rows, budget, k3, k6, prev = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), Path(sys.argv[6])
out = {}
for arm in ("s3", "s5"):
    size, before = d / arm / f"size_{rows}", prev / arm / f"size_{rows}"
    res = json.loads((size / "result.json").read_text())
    log = [json.loads(l) for l in open(size / "log.jsonl")]
    old = [json.loads(l) for l in open(before / "log.jsonl")]
    at = {r["samples"]: r for r in log}
    best = min(log, key=lambda r: r["teacher_policy_ce"])
    chk = res.get("extend_check") or json.loads((size / "extend_check.json").read_text())
    state = hashlib.sha256((before / "final.pt").read_bytes()).hexdigest()
    ext = res["settings"].get("extend", {})
    out[arm] = {
        "samples_at_kept": res["samples_at_best"], "updates_attempted": res["updates_attempted"],
        "updates_skipped": res["updates_skipped"], "optimizer_steps": res["optimizer_steps"],
        "kept_at": res["kept_at"], "select": res["select"], "git_sha": res["git_sha"],
        "l2_holds": res["samples_at_best"] == budget and res["optimizer_steps"] == budget // 1024 - res["updates_skipped"]
        and res["kept_at"] == [k6] and res["select"] == "final",
        "extended_from": ext.get("from"), "extended_from_samples": ext.get("samples"),
        "extended_state_is_p2ag_final": ext.get("sha256") == state and ext.get("samples") == k3,
        "carried_log_rows": len(old), "carried_log_is_p2ag_log": log[: len(old)] == old and old[-1]["samples"] == k3,
        "loaded_state_ce": chk["measured_ce"], "loaded_state_logged_ce": chk["logged_ce"],
        "loaded_state_gap": chk["diff"], "l0_within_0.003": abs(chk["diff"]) <= 0.003,
        "ce_at_3x": at[k3]["teacher_policy_ce"], "ce_at_6x": at[k6]["teacher_policy_ce"], "ce_at_9x": res["teacher_policy_ce"],
        "probe_ce_at_3x": at[k3]["probe_ce"], "probe_ce_at_6x": at[k6]["probe_ce"], "probe_ce_at_9x": res["probe_ce"],
        "ce_min": best["teacher_policy_ce"], "ce_min_at": best["samples"],
        "top1_at_6x": at[k6]["top1_agreement"], "top1_at_9x": res["top1_agreement"], "value_mse_at_9x": res["value_mse_vs_teacher"],
        "readings": len(log), "first_new_reading_at": log[len(old)]["samples"] if len(log) > len(old) else None,
    }
(d / "checks.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
EOF
  log "checks written: $D/checks.json"
fi

# --- R. measurement -------------------------------------------------------------------------------
NETS="b3=$B3 c3=$C3 b6=$B6 c6=$C6 b9=$B9 c9=$C9"
NETSL="b3=$B3 b9=$B9"                 # the ladder reading: the standing network's line, its two ends
LADDER="$D/reps_s6 $D/reps_s7 $D/reps_s8"
reps_have() {  # K ROOT... -> rows this pod has delivered here under the roots (144 at skill 5, 24 on the ladder)
  local k=$1; shift
  find "$@" -path "*/m${k}_b*" -name 'reps_*_r*.jsonl' -size +0 2> /dev/null | wc -l
}
sums_of() {  # K ROOT... -> this pod's rows under each root in turn, with their sha256, in the C order
  local k=$1 r; shift
  for r in "$@"; do
    find "$r" -path "*/m${k}_b*" -name 'reps_*_r*.jsonl' 2> /dev/null | LC_ALL=C sort | xargs -r sha256sum 2> /dev/null
  done
}
stage_reps() {  # K POD
  local k=$1 POD=$2 suites=""
  retry 3 30 bash cloud/stage_pod.sh "$POD" $CFG $B3 $C3 $B6 $C6 $B9 $C9 >> "$LOG" 2>&1 || { log "m$k: staging failed 3 times on $POD"; return 1; }
  same_sums "$POD" $CFG $B3 $C3 $B6 $C6 $B9 $C9 || { log "m$k: a checkpoint's sha256 differs on $POD"; return 1; }
  local root
  for root in $D/reps $LADDER; do  # a relaunch: the rows pulled so far, so only the missing repetitions are played
    [ -d $root ] || continue
    rsh "$POD" -- mkdir -p /root/chess/$root >> "$LOG" 2>&1
    retry 3 30 "${RP[@]}" push "$POD" $root/ /root/chess/$root/ >> "$LOG" 2>&1 || return 1
  done
  [ "$k" = 1 ] && suites="b6 b9 c6 c9"
  # Skill 5 first (the verdicts), then the ladder reading, a skill at a time; each runs only if the one
  # before left every row. Four blocks of one repetition: eight tasks side by side.
  local job="cd /root/chess && SUITES=\"$suites\" bash cloud/pod_reps.sh $D/reps m$k $CFG 4 6 $NETS \
&& ANCHOR=stockfish:6 bash cloud/pod_reps.sh $D/reps_s6 m$k $CFG 4 1 $NETSL \
&& ANCHOR=stockfish:7 bash cloud/pod_reps.sh $D/reps_s7 m$k $CFG 4 1 $NETSL \
&& ANCHOR=stockfish:8 bash cloud/pod_reps.sh $D/reps_s8 m$k $CFG 4 1 $NETSL"
  start_job "$POD" 3600 "$job" || { log "m$k: job not seen running on $POD"; return 1; }
}
watch_reps() {  # K POD -> 0 pulled, 1 pod lost, 2 stop for a human
  local k=$1 POD=$2 code have havel remote here root
  # shellcheck disable=SC2086  # LADDER is a list of paths, on purpose
  mkdir -p $D/reps $LADDER
  pull_rows() { for root in $D/reps $LADDER; do "${RP[@]}" pull "$POD" /root/chess/$root/ $root/ >> "$LOG" 2>&1; done; }
  while :; do
    alive "$POD" || { log "m$k: pod $POD gone before its rows were pulled"; return 1; }
    pull_rows
    # shellcheck disable=SC2086
    have=$(reps_have "$k" $D/reps); havel=$(reps_have "$k" $LADDER)
    if rsh "$POD" -- test -e /root/taz/work/DONE 2> /dev/null; then
      code=$(rsh "$POD" -- cat /root/taz/work/job.exit 2> /dev/null)
      pull_rows
      "${RP[@]}" pull "$POD" /root/taz/work/job.log $D/reps/m$k.job.log >> "$LOG" 2>&1
      # shellcheck disable=SC2086
      have=$(reps_have "$k" $D/reps); havel=$(reps_have "$k" $LADDER)
      # Both lists in the C order on both ends (RUNLOG-p2_af section 6), the roots one after the other.
      remote=$(rsh "$POD" -- "cd /root/chess && for r in $D/reps $LADDER; do find \$r -path '*/m${k}_b*' -name 'reps_*_r*.jsonl' | LC_ALL=C sort | xargs -r sha256sum; done" 2> /dev/null)
      # shellcheck disable=SC2086
      here=$(sums_of "$k" $D/reps $LADDER)
      if [ "$code" = 0 ] && [ "$have" = 144 ] && [ "$havel" = 24 ] && [ -n "$remote" ] && [ "$remote" = "$here" ]; then
        rsh "$POD" -- touch /root/taz/work/PULLED >> "$LOG" 2>&1
        touch $D/pods/reps_pulled_m$k
        log "m$k: 144 skill-5 and 24 ladder repetitions pulled; PULLED written"
        return 0
      elif [ -z "$code" ] || [ "$code" = 0 ]; then
        log "m$k: DONE; job.exit, the counts ($have of 144, $havel of 24) or the sha256 not confirmed this round; trying again"
      else
        log "m$k: DONE with exit '$code', $have of 144 and $havel of 24 rows (job.log pulled); a human must decide (the pod waits 1 h)"
        return 2
      fi
    fi
    log "m$k: playing on $POD, $have of 144 skill-5 and $havel of 24 ladder repetitions here"
    sleep 300
  done
}
reps_pod() {  # K
  local k=$1 POD attempt rc
  [ -e $D/pods/reps_pulled_m$k ] && return 0
  for attempt in 1 2 3; do
    POD=$(cat $D/pods/reps_m$k 2> /dev/null || true)
    if [ -z "$POD" ] || ! alive "$POD"; then
      POD=$(launch p2ah-m$k $REPS_HOURS 32 32 40)
      [ -n "$POD" ] || { log "m$k: no pod after 72 tries"; break; }
      log "m$k: pod $POD launched (attempt $attempt)"
      if retry 2 30 "${RP[@]}" wait-ssh "$POD" >> "$LOG" 2>&1 && stage_reps "$k" "$POD"; then
        echo "$POD" > $D/pods/reps_m$k
        log "m$k: repetitions started on $POD"
      else
        log "m$k: terminating $POD"; "${RP[@]}" terminate "$POD" >> "$LOG" 2>&1
        rm -f $D/pods/reps_m$k
        continue
      fi
    fi
    watch_reps "$k" "$POD"; rc=$?
    [ $rc -eq 0 ] && return 0
    [ $rc -eq 2 ] && break
    rm -f $D/pods/reps_m$k
  done
  touch $D/pods/reps_m$k.gaveup
  log "m$k: gave up; a human must decide"
  return 1
}
if [ ! -e $D/pods/reps_pulled_m1 ] || [ ! -e $D/pods/reps_pulled_m2 ]; then
  reps_pod 1 &
  sleep 60
  reps_pod 2 &
  wait
  { [ -e $D/pods/reps_pulled_m1 ] && [ -e $D/pods/reps_pulled_m2 ]; } || { log "measurement incomplete; stopping for a human"; exit 0; }
fi

# --- V. verdicts ----------------------------------------------------------------------------------
rows_of() { find $D/reps/$1 -name 'reps_*_r*.jsonl' | LC_ALL=C sort | tr '\n' ' '; }
rowsl_of() { find $D/reps_s$1/$2 -name 'reps_*_r*.jsonl' | LC_ALL=C sort | tr '\n' ' '; }  # SKILL NAME
verdict() {  # NAME_A FILES_A NAME_B FILES_B OUT (b - a); exit 1 = interval includes zero, a reading
  # shellcheck disable=SC2086  # the file lists are lists, on purpose
  $PY scripts/eval_reps.py verdict --a "$1" $2 --b "$3" $4 --out "$5" >> "$LOG" 2>&1
  [ -s "$5" ] || { log "verdict $5 not written"; exit 1; }
}
for net in b3 c3 b6 c6 b9 c9; do
  n=$(find $D/reps/$net -name 'reps_*_r*.jsonl' | wc -l)
  [ "$n" = 48 ] || { log "$net has $n skill-5 repetitions, not 48; stopping for a human"; exit 1; }
done
for skill in 6 7 8; do
  for net in b3 b9; do
    n=$(find $D/reps_s$skill/$net -name 'reps_*_r*.jsonl' | wc -l)
    [ "$n" = 8 ] || { log "$net has $n skill-$skill repetitions, not 8; stopping for a human"; exit 1; }
  done
done
# Every row is against the opponent its root says: a repetition's file name does not.
$PY - $D <<'EOF' >> "$LOG" 2>&1 || { log "a row is against the wrong opponent, or of the wrong shape; stopping for a human"; exit 1; }
import json, sys
from pathlib import Path
for root, want in (("reps", "stockfish_s5"), ("reps_s6", "stockfish_s6"), ("reps_s7", "stockfish_s7"), ("reps_s8", "stockfish_s8")):
    rows = [json.loads(line) for f in sorted(Path(sys.argv[1], root).glob("*/m*_b*/reps_*_r*.jsonl")) for line in f.read_text().splitlines()]
    seen = {(r["anchor"], r["games"], r["match_sims"]) for r in rows}
    print(root, len(rows), "rows", sorted(seen))
    assert seen == {(want, 200, 48)}, (root, seen)
EOF
verdict b3 "$(rows_of b3)" b6 "$(rows_of b6)" $D/p2ah_verdict_b6_vs_b3.json                  # K1: seed 3, 6x against 3x
verdict c3 "$(rows_of c3)" c6 "$(rows_of c6)" $D/p2ah_verdict_c6_vs_c3.json                  # K2: seed 5, 6x against 3x
verdict b3 "$(rows_of b3)" b9 "$(rows_of b9)" $D/p2ah_verdict_b9_vs_b3.json                  # K3: seed 3, 9x against 3x
verdict c3 "$(rows_of c3)" c9 "$(rows_of c9)" $D/p2ah_verdict_c9_vs_c3.json                  # K4: seed 5, 9x against 3x
verdict b6 "$(rows_of b6)" b9 "$(rows_of b9)" $D/p2ah_verdict_b9_vs_b6.json                  # K5: seed 3, 9x against 6x
verdict c6 "$(rows_of c6)" c9 "$(rows_of c9)" $D/p2ah_verdict_c9_vs_c6.json                  # K6: seed 5, 9x against 6x
verdict x3 "$(rows_of b3) $(rows_of c3)" x6 "$(rows_of b6) $(rows_of c6)" $D/p2ah_verdict_pooled_6x_vs_3x.json
verdict x6 "$(rows_of b6) $(rows_of c6)" x9 "$(rows_of b9) $(rows_of c9)" $D/p2ah_verdict_pooled_9x_vs_6x.json
verdict b3 "$(rows_of b3)" c3 "$(rows_of c3)" $D/p2ah_verdict_c3_vs_b3.json                  # seed to seed at 3x
verdict b6 "$(rows_of b6)" c6 "$(rows_of c6)" $D/p2ah_verdict_c6_vs_b6.json                  # at 6x
verdict b9 "$(rows_of b9)" c9 "$(rows_of c9)" $D/p2ah_verdict_c9_vs_b9.json                  # at 9x
verdict b3_p2ag "$(find $P/reps/b3 -name 'reps_*_r*.jsonl' | LC_ALL=C sort | tr '\n' ' ')" b3_p2ah "$(rows_of b3)" \
    $D/p2ah_verdict_b3_these_pods_vs_p2ag.json                                              # the instrument, pods to pods
verdict c3_p2ag "$(find $P/reps/c3 -name 'reps_*_r*.jsonl' | LC_ALL=C sort | tr '\n' ' ')" c3_p2ah "$(rows_of c3)" \
    $D/p2ah_verdict_c3_these_pods_vs_p2ag.json
for skill in 6 7 8; do  # the ladder reading, 8 against 8 at each skill (reported)
  verdict b3 "$(rowsl_of $skill b3)" b9 "$(rowsl_of $skill b9)" $D/p2ah_verdict_s${skill}_b9_vs_b3.json
done
log "p2_ah complete: $D"
