#!/usr/bin/env bash
# p2_af (PREREG-p2_af), end to end, as the transient user unit taz-p2af. Nothing trains or plays on this box:
# it launches pods, stages them, pulls their results and scores them. Phases, each skipped once its output exists:
#   S. here, once: the five teacher rings as one zstd tarball and their sha256 list (runs/p2_af/stage/)
#   T. two training pods in parallel, E32B (seed 3) and E32C (seed 5): scripts/distill_curve.py on E32's data to
#      44,000,256 samples, --select final, --keep-at 24,750,080; log pulled every 5 min, the resumable last.pt every
#      15 min; a pod lost before its results are pulled is relaunched (three pods an arm at most) and resumes
#   C. here: L1 (E32B's held-out readings against E32's log), L2 (sample and update counts), runs/p2_af/checks.json
#   R. two measurement pods in parallel, each: cloud/pod_reps.sh, four blocks of six skill-5 reps for each of
#      E32, E32R, E32B, E32C (24 reps a network a pod, 48 in all); pod m1 also plays the three suite rows
#   V. here: the verdicts
# Every pod launch is a secure RTX 4090 under cloud/limits; nothing else is spent.
set -uo pipefail
cd /home/michael/Documents/dev/chess
LOG=runs/p2_af_driver.console.log
RP=(.venv/bin/python scripts/runpod_pod.py)
PY=.venv/bin/python
D=runs/p2_af
STAGE=$D/stage
START=runs/p2_w_quarter_down/ckpt_iter0010.pt
CFG=runs/p2_w_quarter_down/config.yaml
RINGS="runs/p2_u_fresh/teacher runs/diag_cod/teacher runs/p2_ab/teacher runs/p2_ac/teacher runs/p2_u_fresh/teacher_holdout"
ROWS=31892957
B=44000256          # the budget: 42,969 batches of 1,024
KEEP=24750080       # E32's own kept point: 24,170 batches
E32=runs/p2_ac/e32/size_$ROWS/best.pt
E32LOG=runs/p2_ac/e32/size_$ROWS/log.jsonl
E32R=$D/e32b/size_$ROWS/at_$KEEP.pt
E32B=$D/e32b/size_$ROWS/final.pt
E32C=$D/e32c/size_$ROWS/final.pt
TRAIN_HOURS=11      # $9.79 a pod at $0.89/h, under the $10 session ceiling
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
  local arm=$1 seed=$2 POD=$3 out=$D/$1/size_$ROWS ok
  retry 3 30 bash cloud/stage_pod.sh "$POD" $START $CFG >> "$LOG" 2>&1 || { log "$arm: staging failed 3 times on $POD"; return 1; }
  same_sums "$POD" $START $CFG || { log "$arm: start or config sha256 mismatch on $POD"; return 1; }
  retry 3 30 "${RP[@]}" push "$POD" $STAGE/rings.tar.zst /root/taz/rings.tar.zst >> "$LOG" 2>&1 || { log "$arm: rings not pushed"; return 1; }
  retry 3 30 "${RP[@]}" push "$POD" $STAGE/rings.sha256 /root/taz/rings.sha256 >> "$LOG" 2>&1 || return 1
  ok=$(rsh "$POD" -- "cd /root/chess && zstd -dc /root/taz/rings.tar.zst | tar -xf - && sha256sum --quiet -c /root/taz/rings.sha256 && echo RINGS_OK" 2>> "$LOG")
  grep -q RINGS_OK <<< "$ok" || { log "$arm: the rings on $POD do not match their sha256 list"; return 1; }
  if [ -s $out/last.pt ]; then  # a relaunch: the state pulled from the lost pod; distill_curve resumes from it
    rsh "$POD" -- mkdir -p /root/chess/$out >> "$LOG" 2>&1
    retry 3 30 "${RP[@]}" push "$POD" $out/last.pt /root/chess/$out/last.pt >> "$LOG" 2>&1 || { log "$arm: last.pt not pushed"; return 1; }
    log "$arm: resuming from the pulled last.pt"
  fi
  # The rings are read into the page cache first (the sampler does 82,000 samples/s from memory, 900 from disk).
  local job="cd /root/chess && cat runs/p2_u_fresh/teacher/*.dat runs/diag_cod/teacher/*.dat runs/p2_ab/teacher/*.dat \
runs/p2_ac/teacher/*.dat > /dev/null; PYTHONUNBUFFERED=1 python3 scripts/distill_curve.py --start $START \
--d1 runs/p2_u_fresh/teacher --new runs/diag_cod/teacher --new runs/p2_ab/teacher --new runs/p2_ac/teacher \
--holdout runs/p2_u_fresh/teacher_holdout --sizes $ROWS --max-samples $B --select final --keep-at $KEEP \
--seed $seed --out $D/$arm --device cuda"
  start_job "$POD" 7200 "$job" || { log "$arm: job not seen running on $POD"; return 1; }
}
watch_train() {  # ARM POD -> 0 pulled, 1 pod lost (relaunch and resume), 2 stop for a human
  local arm=$1 POD=$2 out=$D/$1/size_$ROWS n=0 code start0 here0 last
  mkdir -p $out
  while :; do
    alive "$POD" || { log "$arm: pod $POD gone before its results were pulled"; return 1; }
    "${RP[@]}" pull "$POD" /root/chess/$out/log.jsonl $out/ >> "$LOG" 2>&1
    [ $((n % 3)) -eq 2 ] && "${RP[@]}" pull "$POD" /root/chess/$out/last.pt $out/ >> "$LOG" 2>&1
    if [ ! -e $D/pods/start_ok_$arm ] && [ -s $out/log.jsonl ]; then
      # The start is the same weights on the same held-out rows: it must read as E32's did (2.3673).
      start0=$($PY -c "import json,sys; print(json.loads(open(sys.argv[1]).readline())['teacher_policy_ce'])" $E32LOG)
      here0=$($PY -c "import json,sys; print(json.loads(open(sys.argv[1]).readline())['teacher_policy_ce'])" $out/log.jsonl)
      if $PY -c "import sys; sys.exit(0 if abs(float(sys.argv[1]) - float(sys.argv[2])) <= 0.003 else 1)" "$start0" "$here0"; then
        touch $D/pods/start_ok_$arm; log "$arm: start reads $here0 (E32's log: $start0)"
      else
        log "$arm: start reads $here0, E32's log $start0: NOT the same network or data; terminating $POD for a human"
        "${RP[@]}" terminate "$POD" >> "$LOG" 2>&1
        return 2
      fi
    fi
    if rsh "$POD" -- test -e /root/taz/work/DONE 2> /dev/null; then
      code=$(rsh "$POD" -- cat /root/taz/work/job.exit 2> /dev/null)
      "${RP[@]}" pull "$POD" /root/chess/$D/$arm/ $D/$arm/ >> "$LOG" 2>&1
      "${RP[@]}" pull "$POD" /root/taz/work/job.log $D/$arm/job.log >> "$LOG" 2>&1
      if [ "$code" = 0 ] && same_sums "$POD" $out/final.pt $out/at_$KEEP.pt $out/result.json $out/log.jsonl; then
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
      POD=$(launch p2af-$arm $TRAIN_HOURS 16 60 100)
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
if [ ! -e $D/pods/train_pulled_e32b ] || [ ! -e $D/pods/train_pulled_e32c ]; then
  train_arm e32b 3 &
  sleep 60  # stagger: the API rate-limits
  train_arm e32c 5 &
  wait
  { [ -e $D/pods/train_pulled_e32b ] && [ -e $D/pods/train_pulled_e32c ]; } || { log "training incomplete; stopping for a human"; exit 0; }
fi

# --- C. checks ------------------------------------------------------------------------------------
if [ ! -s $D/checks.json ]; then
  $PY - "$E32LOG" "$D" "$ROWS" "$B" "$KEEP" <<'EOF' >> "$LOG" 2>&1 || { log "checks FAILED to run"; exit 1; }
import json, sys
from pathlib import Path
e32log, d, rows, budget, keep = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
ref = {r["samples"]: r["teacher_policy_ce"] for r in map(json.loads, open(e32log))}
out = {}
for arm in ("e32b", "e32c"):
    size = d / arm / f"size_{rows}"
    res = json.loads((size / "result.json").read_text())
    log = [json.loads(l) for l in open(size / "log.jsonl")]
    ce = {r["samples"]: r["teacher_policy_ce"] for r in log}
    diffs = {s: ce[s] - v for s, v in ref.items() if s <= keep and s in ce}
    worst = max(diffs, key=lambda s: abs(diffs[s]))
    best = min(log, key=lambda r: r["teacher_policy_ce"])
    out[arm] = {
        "samples_at_kept": res["samples_at_best"], "updates_attempted": res["updates_attempted"],
        "updates_skipped": res["updates_skipped"], "optimizer_steps": res["optimizer_steps"],
        "kept_at": res["kept_at"], "select": res["select"], "git_sha": res["git_sha"],
        "l2_holds": res["samples_at_best"] == budget and res["optimizer_steps"] == budget // 1024 - res["updates_skipped"]
        and res["kept_at"] == [keep] and res["select"] == "final",
        "ce_at_budget": res["teacher_policy_ce"], "ce_at_keep": ce.get(keep),
        "ce_min": best["teacher_policy_ce"], "ce_min_at": best["samples"],
        "top1_at_budget": res["top1_agreement"], "value_mse_at_budget": res["value_mse_vs_teacher"],
        "readings_compared_with_e32": len(diffs), "e32_readings_to_keep": sum(1 for s in ref if s <= keep),
        "max_abs_diff_vs_e32": abs(diffs[worst]), "max_abs_diff_at": worst,
        "l1_within_0.002": abs(diffs[worst]) <= 0.002,
    }
(d / "checks.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
EOF
  log "checks written: $D/checks.json"
fi

# --- R. measurement -------------------------------------------------------------------------------
NETS="e32=$E32 e32r=$E32R e32b=$E32B e32c=$E32C"
reps_have() {  # K -> rows this pod has delivered here, of 96
  find $D/reps -path "*/m$1_b*" -name 'reps_*_r*.jsonl' -size +0 2> /dev/null | wc -l
}
stage_reps() {  # K POD
  local k=$1 POD=$2 suites=""
  retry 3 30 bash cloud/stage_pod.sh "$POD" $CFG $E32 $E32R $E32B $E32C >> "$LOG" 2>&1 || { log "m$k: staging failed 3 times on $POD"; return 1; }
  same_sums "$POD" $CFG $E32 $E32R $E32B $E32C || { log "m$k: a checkpoint's sha256 differs on $POD"; return 1; }
  if [ -d $D/reps ]; then  # a relaunch: the rows pulled so far, so only the missing repetitions are played
    rsh "$POD" -- mkdir -p /root/chess/$D/reps >> "$LOG" 2>&1
    retry 3 30 "${RP[@]}" push "$POD" $D/reps/ /root/chess/$D/reps/ >> "$LOG" 2>&1 || return 1
  fi
  [ "$k" = 1 ] && suites="e32r e32b e32c"
  local job="cd /root/chess && SUITES=\"$suites\" bash cloud/pod_reps.sh $D/reps m$k $CFG 4 6 $NETS"
  start_job "$POD" 3600 "$job" || { log "m$k: job not seen running on $POD"; return 1; }
}
watch_reps() {  # K POD -> 0 pulled, 1 pod lost, 2 stop for a human
  local k=$1 POD=$2 code have remote here
  mkdir -p $D/reps
  while :; do
    alive "$POD" || { log "m$k: pod $POD gone before its rows were pulled"; return 1; }
    "${RP[@]}" pull "$POD" /root/chess/$D/reps/ $D/reps/ >> "$LOG" 2>&1
    have=$(reps_have "$k")
    if rsh "$POD" -- test -e /root/taz/work/DONE 2> /dev/null; then
      code=$(rsh "$POD" -- cat /root/taz/work/job.exit 2> /dev/null)
      "${RP[@]}" pull "$POD" /root/chess/$D/reps/ $D/reps/ >> "$LOG" 2>&1
      "${RP[@]}" pull "$POD" /root/taz/work/job.log $D/reps/m$k.job.log >> "$LOG" 2>&1
      have=$(reps_have "$k")
      # Both lists in the C order: the pod sorts in C.UTF-8 and this box in en_US.UTF-8, which put e32/ and
      # e32b/ the other way round, so the same 96 checksums never compared equal (found 2026-12-16 at m2's end).
      remote=$(rsh "$POD" -- "cd /root/chess && find $D/reps -path '*/m${k}_b*' -name 'reps_*_r*.jsonl' | LC_ALL=C sort | xargs sha256sum" 2> /dev/null)
      here=$(find $D/reps -path "*/m${k}_b*" -name 'reps_*_r*.jsonl' | LC_ALL=C sort | xargs sha256sum 2> /dev/null)
      if [ "$code" = 0 ] && [ "$have" = 96 ] && [ -n "$remote" ] && [ "$remote" = "$here" ]; then
        rsh "$POD" -- touch /root/taz/work/PULLED >> "$LOG" 2>&1
        touch $D/pods/reps_pulled_m$k
        log "m$k: 96 repetitions pulled; PULLED written"
        return 0
      elif [ -z "$code" ] || [ "$code" = 0 ]; then
        log "m$k: DONE; job.exit, the count ($have of 96) or the sha256 not confirmed this round; trying again"
      else
        log "m$k: DONE with exit '$code', $have of 96 rows (job.log pulled); a human must decide (the pod waits 1 h)"
        return 2
      fi
    fi
    log "m$k: playing on $POD, $have of 96 repetitions here"
    sleep 300
  done
}
reps_pod() {  # K
  local k=$1 POD attempt rc
  [ -e $D/pods/reps_pulled_m$k ] && return 0
  for attempt in 1 2 3; do
    POD=$(cat $D/pods/reps_m$k 2> /dev/null || true)
    if [ -z "$POD" ] || ! alive "$POD"; then
      POD=$(launch p2af-m$k $REPS_HOURS 32 32 40)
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
rows_of() { find $D/reps/$1 -name 'reps_*_r*.jsonl' | sort | tr '\n' ' '; }
verdict() {  # NAME_A FILES_A NAME_B FILES_B OUT (b - a); exit 1 = interval includes zero, a reading
  # shellcheck disable=SC2086  # the file lists are lists, on purpose
  $PY scripts/eval_reps.py verdict --a "$1" $2 --b "$3" $4 --out "$5" >> "$LOG" 2>&1
  [ -s "$5" ] || { log "verdict $5 not written"; exit 1; }
}
for net in e32 e32r e32b e32c; do
  n=$(find $D/reps/$net -name 'reps_*_r*.jsonl' | wc -l)
  [ "$n" = 48 ] || { log "$net has $n repetitions, not 48; stopping for a human"; exit 1; }
done
verdict e32 "$(rows_of e32)" e32b "$(rows_of e32b)" $D/p2af_verdict_e32b_vs_e32.json        # K1
verdict e32 "$(rows_of e32)" e32c "$(rows_of e32c)" $D/p2af_verdict_e32c_vs_e32.json        # K2
verdict e32r "$(rows_of e32r)" e32b "$(rows_of e32b)" $D/p2af_verdict_e32b_vs_e32r.json     # length, one trajectory
verdict e32 "$(rows_of e32)" e32r "$(rows_of e32r)" $D/p2af_verdict_e32r_vs_e32.json        # the reproduction
verdict e32b "$(rows_of e32b)" e32c "$(rows_of e32c)" $D/p2af_verdict_e32c_vs_e32b.json     # seed to seed
verdict e32 "$(rows_of e32)" pooled "$(rows_of e32b) $(rows_of e32c)" $D/p2af_verdict_pooled_vs_e32.json
verdict e32_here "$(find runs/p2_ac/e32_sf5 -name 'reps_best_r*.jsonl' | sort | tr '\n' ' ')" e32_pods "$(rows_of e32)" \
    $D/p2af_verdict_e32_pods_vs_here.json                                                    # the instrument
log "p2_af complete: $D"
