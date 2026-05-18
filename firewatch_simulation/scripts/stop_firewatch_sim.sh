#!/usr/bin/env bash
set -euo pipefail

current_pgid="$(ps -o pgid= -p "$$" | tr -d ' ')"

mapfile -t groups < <(
  ps -eo pgid=,comm=,args= \
    | awk -v current_pgid="$current_pgid" '
        $1 == current_pgid { next }
        $2 == "MicroXRCEAgent" { print $1; next }
        $2 == "px4" { print $1; next }
        $2 == "ruby" && $0 ~ /gz sim/ { print $1; next }
        $2 == "parameter_bridg" { print $1; next }
        $2 ~ /^firewatch_/ { print $1; next }
        $2 == "python" && $0 ~ /firewatch_detector/ { print $1; next }
        $2 == "ros2" && $0 ~ /launch firewatch_mission/ { print $1; next }
        $2 == "make" && $0 ~ /px4_sitl/ { print $1; next }
        $2 == "cmake" && $0 ~ /px4_sitl/ { print $1; next }
      ' \
    | sort -u
)

for pgid in "${groups[@]}"; do
  kill -TERM -- "-${pgid}" 2>/dev/null || true
done

sleep 2

for pgid in "${groups[@]}"; do
  kill -KILL -- "-${pgid}" 2>/dev/null || true
done

rm -f /tmp/px4-sock-0 /tmp/px4_lock-0
