#!/usr/bin/env bash
set -euo pipefail

DEBUG_ROOT="${FIREWATCH_DEBUG_ROOT:-$HOME/firewatch_debug}"

rm -rf \
  "$DEBUG_ROOT/gimbal_frames" \
  "$DEBUG_ROOT/thermal_frames" \
  "$DEBUG_ROOT/mission_summaries"

mkdir -p "$DEBUG_ROOT"
printf 'Cleaned FireWatch debug output under %s\n' "$DEBUG_ROOT"
