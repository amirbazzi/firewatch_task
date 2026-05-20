# FireWatch Submission Checklist

## Autonomy Boundaries

- No fire coordinates or corridor waypoints are configured in the mission.
- Smoke acquisition comes from gimbal RGB detections and image-derived bearing geometry.
- Obstacle avoidance uses local 360-degree LiDAR planning toward the locked bearing.
- Final fire alignment uses downward thermal image centering, not world pose.
- The Gazebo LiDAR steering visualizer is debug-only and publishes no navigation commands.
- The Gazebo suppression node is a replaceable simulation adapter behind payload request/status topics.

## Terminal Outcomes

- Success requires payload contact plus thermal cooldown confirmation.
- Major failures move the mission to `failed` and write a JSON summary.
- Handled failure cases include takeoff timeout, smoke-search timeout, sustained blocked LiDAR planning, payload failure, cooldown timeout, and landing timeout.

## Demo Outputs

- Gimbal detector frames: `~/firewatch_debug/gimbal_frames`
- Thermal frames: `~/firewatch_debug/thermal_frames`
- Mission summaries: `~/firewatch_debug/mission_summaries`

## Recommended Demo Commands

```bash
cd firewatch_simulation
./scripts/clean_firewatch_debug.sh
./scripts/run_px4_firewatch.sh
./scripts/run_firewatch_demo.sh
```

## Evaluation Launch

```bash
cd firewatch_simulation
./scripts/run_firewatch_eval.sh
```

The eval launch disables simulator-only visualization and suppression by default.
An external payload/suppression node must publish `/firewatch/payload/status` in
that mode.
