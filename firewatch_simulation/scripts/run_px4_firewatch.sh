#!/usr/bin/env bash
set -euo pipefail

PX4_ROOT="${PX4_ROOT:-$HOME/PX4-Autopilot}"
cd "$PX4_ROOT"
PX4_GZ_WORLD=firewatch make px4_sitl gz_x500_gimbal
