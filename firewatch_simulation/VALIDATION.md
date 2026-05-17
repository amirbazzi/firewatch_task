# FireWatch Smoke Bearing Fix Validation

Branch: `firewatch-smoke-bearing-fix`

Status: not fully validated end-to-end.

What passed:

- `firewatch_mission` Python compile check passed.
- `firewatch_mission` unit tests passed: `12 passed`.
- `firewatch_mission` rebuilt successfully in `~/ws_px4_ros2`.
- PX4/Gazebo launched headless with `PX4_GZ_WORLD=firewatch`.
- The modular mission took off and entered `search_smoke`.

What changed:

- Smoke detections are filtered into stable smoke-bearing estimates before they are published as valid.
- The mission latches a stable smoke course instead of continuously following raw smoke box movement.
- LiDAR body-angle sign conversion is handled in the obstacle-avoidance ROS adapter.
- Smoke history is cleared when entering `SEARCH_SMOKE`, so smoke seen during takeoff cannot become the locked course.

Remaining blocker:

- In the latest run, after clearing takeoff smoke history, the drone stayed in `search_smoke` because no stable post-takeoff smoke samples were detected before the run stopped being useful for autonomy validation.
- This branch should be treated as a source-level smoke-bearing fix that still needs a successful full mission run before it is marked complete.
