# FireWatch Smoke Bearing Fix Validation

Branch: `firewatch-smoke-bearing-fix`

Status: partially validated; not fully validated end-to-end.

What passed:

- `firewatch_mission` Python compile check passed.
- `firewatch_mission` unit tests passed: `12 passed`.
- `firewatch_mission` rebuilt successfully in `~/ws_px4_ros2`.
- PX4/Gazebo launched headless with `PX4_GZ_WORLD=firewatch`.
- The modular mission took off and entered `search_smoke`.
- A compact smoke-lock check reached `follow_smoke_bearing` after the detector threshold / smoke model updates.
- A later adapter sanity check confirmed takeoff still works after the yaw-rate fix and reached `search_smoke`.

What changed:

- Smoke detections are filtered into stable smoke-bearing estimates before they are published as valid.
- The mission latches a stable smoke course instead of continuously following raw smoke box movement.
- LiDAR body-angle sign conversion is handled in the obstacle-avoidance ROS adapter.
- Smoke history is cleared when entering `SEARCH_SMOKE`, so smoke seen during takeoff cannot become the locked course.
- The smoke model has additional high, forward-drift plume volumes textured with detector-positive smoke assets.
- Search camera pitch is less steep so the x500 can see the high smoke cue over the walls.
- The detector can optionally save capped annotated debug frames; this is disabled by default.
- PX4 yaw handling now sends `NaN` yaw only for yaw-rate-only commands, so position takeoff still has a finite yaw while search can request continuous yaw rate.

Remaining blocker:

- The latest compact run reached `search_smoke`, but the full mission was not completed in this session.
- The run before the yaw-rate fix saw one valid smoke sample after takeoff, then the heading stopped sweeping; this led to the PX4 yaw-rate adapter fix.
- The final short run verified takeoff/search after that fix, but did not run long enough to prove smoke follow, obstacle avoidance, fire reacquisition, hover, payload release, and suppression.
- This branch should be treated as a source-level smoke acquisition / search-control fix that still needs a successful full mission run before it is marked complete.
