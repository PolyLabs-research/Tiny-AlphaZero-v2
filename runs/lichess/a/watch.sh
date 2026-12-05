#!/bin/bash
# lichess_a stop rule: stop the bot (graceful: a running game finishes) once N rated blitz games have
# finished (unfinished records, result "*", do not count) or MAX seconds have passed since the launch
# epoch in launch_epoch (so a restarted watcher keeps the original deadline).
N=${1:-200}; MAX=${2:-604800}
D=/home/michael/Documents/dev/chess/runs/lichess/a; G=$D/games
start=$(cat "$D/launch_epoch")
count() {
  local n=0 f
  for f in "$G"/*.pgn; do
    [ -e "$f" ] || continue
    if grep -q '^\[Event "rated blitz game"\]' "$f" && ! grep -q '^\[Result "\*"\]' "$f"; then n=$((n + 1)); fi
  done
  echo "$n"
}
while :; do
  n=$(count)
  if [ "$n" -ge "$N" ] || [ $(( $(date +%s) - start )) -ge "$MAX" ]; then
    echo "$(date -u +%FT%TZ) stop rule met: rated games=$n, elapsed=$(( $(date +%s) - start )) s"
    systemctl --user stop taz-lichess-bot.service
    echo "$(date -u +%FT%TZ) bot stopped; restarts=$(systemctl --user show taz-lichess-bot.service -p NRestarts --value)"
    exit 0
  fi
  sleep 60
done
