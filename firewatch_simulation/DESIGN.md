# FireWatch System Design Document

Date: 2026-05-21  
Project: FireWatch PX4/Gazebo/ROS 2 Simulation

## 1. Scope

### 1.1 Purpose

FireWatch is a PX4, Gazebo, and ROS 2 simulation of an autonomous quadrotor fire response mission. The vehicle must find a fire without being given the fire's coordinates, navigate around walls, center itself over the fire, release a simulated payload, verify that the fire cooled, and land.

This document describes the implemented system design and the reasoning behind its major choices. It assumes familiarity with PX4, ROS 2, and Gazebo, but it defines the FireWatch-specific mission logic, node responsibilities, topics, simulation assets, and constraints.

### 1.2 Project Artifacts

| Artifact | Location | Role |
| --- | --- | --- |
| Mission package | `ros2_packages/firewatch_mission` | ROS 2 package containing the mission manager, perception nodes, navigation node, PX4 command node, gimbal controller, simulator integration nodes, launch files, configuration, and tests. |
| Detector package | `firewatch_yolo` | Python package wrapping an Ultralytics YOLO fire/smoke model used by the ROS detector node. |
| Gazebo world | `px4_gz/worlds/firewatch.sdf` | Simulation world containing ground, walls, lighting, physics systems, sensor systems, contact systems, and the fire model. |
| Vehicle model | `px4_gz/models/x500_gimbal/model.sdf` | PX4 X500-derived quadrotor with a pitch-controlled RGB gimbal camera, a fixed downward thermal camera, and a 360-degree 2D LiDAR. |
| Fire model | `px4_gz/models/firewatch_fire/model.sdf` | Fire source with visible smoke/flame geometry, thermal hot regions, and a contact collision body for payload-hit verification. |
| PX4 airframe | `px4_airframes/4019_gz_x500_gimbal` | PX4 SITL airframe definition that selects the custom `x500_gimbal` model and configures gimbal-related PX4 parameters. |
| Installation scripts | `scripts/` | Shell scripts for copying assets into PX4/ROS workspaces, launching PX4/Gazebo, launching the mission, cleaning debug output, and stopping stale processes. |

### 1.3 Mission Summary

The FireWatch mission proceeds as follows:

1. The vehicle arms in PX4 offboard mode and climbs to a configured search altitude.
2. The forward RGB gimbal camera sweeps the environment in yaw steps.
3. A YOLO detector identifies smoke in requested RGB frames.
4. The target tracker converts the smoke box's horizontal image error and the vehicle heading into a NED bearing.
5. The mission manager locks the smoke bearing only after stable smoke evidence.
6. A LiDAR planner follows that bearing while selecting local collision-free path segments through wall openings.
7. When fire is detected or the bearing-follow search reaches the fire area, the mission switches to downward thermal alignment.
8. The thermal tracker centers the vehicle over the hottest region and requires stable alignment.
9. The mission publishes a payload release request.
10. A simulator payload node spawns a payload, detects contact with the fire body, replaces the fire visual with a cooled burn footprint, and publishes payload status.
11. The mission verifies thermal cooldown and lands.

The mission manager does not use the known Gazebo fire pose as a target, and it does not store corridor waypoints. Targeting and approach are driven by RGB detections, thermal imagery, LiDAR scans, and PX4 state feedback.

### 1.4 Mission Evidence Images

The following figures are generated from the simulation and detector assets included with this submission. They are used as report evidence for the runnable prototype, not as a claim that the field hardware has already been built.

![Initial simulated vehicle state before autonomous search.](report_images/initial_state.png)

![Gazebo world overview with the wall course, fire region, and operating area.](report_images/world_overview.png)

![Simulated fire and smoke source used as the visual target for RGB perception.](report_images/fire_and_smoke.png)

## 2. Requirements and Boundaries

### 2.1 Functional Requirements

| Requirement | Design Response |
| --- | --- |
| Search without fire coordinates | The mission searches for smoke with a yaw sweep and derives a bearing from image geometry. |
| Navigate around obstacles | The obstacle avoidance node builds local plans from the 360-degree LiDAR scan. |
| Avoid hard-coded corridor route | The mission publishes a desired bearing, not a list of wall-passage waypoints. |
| Center accurately before release | The mission requires stable thermal alignment before payload release. |
| Verify suppression | Success requires payload status plus thermal cooldown, not only a release command. |
| Support inspection | Detector frames, thermal frames, and mission summaries are saved under `~/firewatch_debug`. |
| Keep PX4 command authority clear | Only `firewatch_offboard_commander` publishes PX4 command topics. |

### 2.2 Non-Requirements

FireWatch does not implement:

- Real payload hardware control.
- Real-world fire/smoke physics.
- Persistent SLAM or a global occupancy map.
- Multi-fire selection.
- Dataset creation or detector training.
- Certified UAV failsafe behavior beyond PX4 SITL behavior and mission-level terminal failure states.

### 2.3 Autonomy Boundary

The fire location exists in the Gazebo world so the simulator can render the fire and compute payload contact. That pose is not used by the mission manager to fly to the fire or decide when to release. The only node that stores the fire pose is `firewatch_suppression`, whose role is limited to simulation side effects after the mission has already requested a payload release. It uses the pose to modify the visual scene after a simulated payload hit.

This boundary is important because it separates mission autonomy from simulator mechanics:

- Mission autonomy: perception, bearing lock, LiDAR planning, thermal centering, payload request, cooldown verification.
- Simulator mechanics: Gazebo camera/LiDAR/thermal transport, payload object spawning, contact polling, fire visual replacement, debug steering arrow.

## 3. System Architecture

### 3.1 Architectural Style

FireWatch is decomposed into ROS 2 nodes with narrow responsibilities. Nodes communicate through ROS topics. PX4 state and standard sensor streams use typed PX4/ROS messages. FireWatch mission-level messages use compact JSON objects carried in `std_msgs/String`; these JSON schemas are centralized in `firewatch_mission/msg_like/types.py`.

This design was chosen for three reasons:

- Command authority is auditable: only one node can publish PX4 command topics.
- Perception, navigation, mission state, and simulator effects can be tested separately.
- FireWatch-specific message schemas can change without adding generated custom ROS message definitions for each internal payload.

The main tradeoff is that JSON-over-`String` lacks compile-time type checking. The implementation reduces that risk by using small payloads, shared encode/decode helpers, dataclass-shaped message definitions, and unit tests for message conversion.

### 3.2 Runtime Data Flow

```mermaid
flowchart LR
    Gazebo[Gazebo FireWatch World] --> Bridge[Sensor Bridge]
    Bridge --> RGB[RGB Image Topic]
    Bridge --> ThermalImage[Thermal Image Topic]
    Bridge --> Scan[LiDAR Scan Topic]

    RGB --> Detector[firewatch_detector]
    Detector --> Tracker[firewatch_target_tracker]
    Tracker --> Mission[firewatch_mission_manager]

    ThermalImage --> Thermal[firewatch_thermal_tracker]
    Thermal --> Mission

    Scan --> Avoidance[firewatch_obstacle_avoidance]
    Mission --> Avoidance
    Avoidance --> Commander[firewatch_offboard_commander]

    Mission --> Commander
    Commander <--> PX4[PX4 SITL]
    Mission --> Gimbal[firewatch_gimbal_controller]
    Mission --> Payload[firewatch_suppression or external payload node]
    Payload --> Mission
    Payload --> Gazebo
```

### 3.3 Node Responsibilities

| Node | Executable | Responsibility |
| --- | --- | --- |
| PX4 command node | `firewatch_offboard_commander` | Converts FireWatch arm, land, position, and velocity requests into PX4 offboard messages. Republishes PX4 vehicle state as a FireWatch JSON message. |
| Mission manager | `firewatch_mission_manager` | Owns mission phase transitions, requests detector frames, chooses camera modes, publishes desired bearings, commands release, verifies cooldown, and writes terminal summaries. |
| RGB detector | `firewatch_detector` | Runs the YOLO model on requested RGB frames and publishes smoke/fire bounding boxes. |
| Target tracker | `firewatch_target_tracker` | Converts RGB detections into a filtered smoke bearing, a fire lock, and optional RGB overhead alignment data. |
| Thermal tracker | `firewatch_thermal_tracker` | Converts thermal images into hot-region alignment and temperature statistics. |
| Obstacle avoidance | `firewatch_obstacle_avoidance` | Converts desired bearing plus 2D LiDAR scan into local velocity commands and avoidance status. |
| Gimbal controller | `firewatch_gimbal_controller` | Converts mission camera mode requests into Gazebo gimbal pitch commands. |
| Sensor bridge | `ros_gz_bridge` configuration and optional `firewatch_gazebo_sensor_bridge` | Converts Gazebo camera, thermal, and LiDAR topics into ROS sensor topics. |
| Payload/suppression node | `firewatch_suppression` | In simulation mode, spawns a payload, checks contact with the fire collision body, changes the fire visual to a cooled footprint, and publishes payload status. |
| Steering visualizer | `firewatch_gazebo_bearing_visualizer` | Optional debug node that draws the selected LiDAR steering direction in Gazebo. It does not publish navigation commands. |

### 3.4 Launch Profiles

| Launch/script | Behavior |
| --- | --- |
| `scripts/run_px4_firewatch.sh` | Starts PX4 SITL with the `firewatch` Gazebo world and the `x500_gimbal` airframe. |
| `scripts/run_firewatch_demo.sh` | Starts the full ROS mission graph with the Gazebo steering visualizer and simulated payload/suppression node enabled. |
| `scripts/run_firewatch_eval.sh` | Starts the mission graph with Gazebo steering visualization and the Gazebo payload/suppression node disabled by default. A separate implementation must publish `/firewatch/payload/status`. |
| `firewatch.launch.py` | Launches the sensor bridge and mission graph. |
| `mission_only.launch.py` | Launches mission nodes without the sensor bridge. |
| `bridge.launch.py` | Launches `ros_gz_bridge` with `gazebo_bridge_config.yaml`. |

## 4. Mission Design

### 4.1 State Machine

The mission manager is a finite-state controller. It consumes vehicle state, smoke bearing, fire lock, thermal alignment, avoidance status, and payload status. It publishes arm/land requests, position or velocity commands, camera mode requests, detector requests, desired bearings, payload release requests, and mission summaries.

| State | Purpose | Exit Condition |
| --- | --- | --- |
| `init` | Initialize mission state. | Immediately transitions to `takeoff`. |
| `takeoff` | Arm, enter offboard mode, and climb to search altitude. | PX4 reports armed and the configured altitude fraction is reached. |
| `search_smoke` | Sweep yaw in fixed increments with the RGB camera facing forward. | The tracker publishes enough recent smoke evidence. |
| `acquire_smoke` | Rotate to center smoke in the image and convert that centered view into a locked bearing. | Smoke image error remains within threshold for the hold duration. |
| `follow_smoke_bearing` | Publish the locked bearing to the LiDAR planner and advance through obstacles. | Fire is confirmed, or a terminal timeout/failure occurs. |
| `acquire_fire` | Refine the fire observation before look-down centering. | Fire centering criteria allow transition to final servo. |
| `visual_servo_to_fire` | Use look-down RGB/thermal evidence to move over the fire. | Thermal alignment is valid and recent. |
| `hover_over_fire` | Hold release altitude and verify alignment stability. | Hover hold time completes while alignment remains valid. |
| `release_payload` | Publish a release request containing vehicle pose and release direction. | Payload status reports progress or failure. |
| `verify_suppression` | Require thermal cooldown after payload contact. | Temperature criteria pass for the configured hold duration. |
| `land` | Publish a land request to PX4. | PX4 reports landed, or landing timeout occurs. |
| `complete` | Terminal success state. | Summary has been written. |
| `failed` | Terminal failure state. | Summary has been written. |

### 4.2 Failure Policy

The mission manager enters `failed` when a required condition cannot be met within configured limits. Handled failure paths include:

- Takeoff timeout.
- Smoke search timeout.
- Sustained `blocked_hold` or missing progress from LiDAR planning.
- Payload release or contact verification timeout.
- Thermal cooldown timeout.
- Landing timeout.

Terminal states publish `/firewatch/mission/summary` and write a JSON file under `~/firewatch_debug/mission_summaries`.

### 4.3 Detector Request Policy

The detector does not subscribe permanently and infer at camera frame rate by default. The mission manager publishes a `/firewatch/perception/detect_once` request when a phase needs a fresh RGB observation. The request includes:

- `request_id`: monotonically increasing identifier.
- `context`: mission phase or reason for the request.
- `requested_heading_ned_rad`: vehicle heading associated with the requested frame.
- `camera_mode`: forward, follow-smoke, track-fire, or look-down context.

The detector opens an image subscription for one frame, runs inference in a worker thread, and publishes detections with the same request ID. The mission manager rejects responses that do not match the active request context. This prevents stale RGB detections from causing state transitions after the vehicle has already changed heading or camera mode.

## 5. Perception Design

### 5.1 RGB Detection

The RGB detector node uses the `firewatch_yolo` package. That package wraps an Ultralytics YOLO model whose default weights are `LK-ROBOTICS/nxp-sf-yolo11n-balanced` from Hugging Face.

The detector node is configured for CPU inference:

- `image_size`: 320 by default in `detector.yaml`.
- `max_fps`: 0.5 by default, because inference is request-gated and the mission uses settled search frames.
- `confidence_smoke`: low threshold to preserve distant plume candidates.
- `confidence_fire`: low threshold to preserve small fire candidates.
- `torch_num_threads` and `opencv_num_threads`: both constrained to one for predictable CPU load.

The detector output is a JSON `DetectionArray` containing labels, confidences, bounding boxes, image size, inference time, request ID, requested heading, camera mode, and context.

### 5.2 Smoke Bearing Estimation

Smoke is not treated as a 3D point. It is treated as a bearing cue: if the smoke plume appears left or right of the image center, the vehicle heading plus the camera horizontal field of view defines a NED bearing toward the plume.

The target tracker selects the smoke detection most useful for navigation using:

- Confidence.
- Bounding-box area.
- How far down the plume extends in the image.
- Horizontal centrality.
- Rejection of boxes too close to image edges.

The selected box is passed to `SmokeBearingStabilizer`, which requires several recent bearing measurements whose angular spread is below a configured limit. Once locked, later measurements refine the bearing only if they fall within an update gate. This prevents a single high plume lobe or false positive from abruptly steering the vehicle.

![RGB smoke bearing lock frame. The detector output is converted into a heading-relative bearing rather than a hard-coded world waypoint.](report_images/smoke_bearing_lock.jpg.jpeg)

### 5.3 Fire Detection

Fire detections are used for transition decisions and optional look-down RGB alignment. The target tracker rejects fire boxes that are too small, too close to the image edge, below confidence threshold, or stale. A valid fire lock contains:

- Bounding-box center and bottom position.
- Image error in x and y.
- Whether the fire base is visible.
- Detection age.
- Measured NED bearing from image geometry.

The mission uses fire locks as evidence that it has reached the fire area. Final release alignment is still based primarily on thermal tracking.

![RGB fire bearing lock frame used to transition from bearing-follow behavior into final fire acquisition.](report_images/fire_bearing_lock.jpg.jpeg)

### 5.4 Thermal Alignment and Cooldown

The thermal tracker converts Gazebo thermal image values into Kelvin using the configured thermal resolution. For each frame it computes:

- Maximum temperature.
- Median background temperature.
- Temperature contrast.
- Hot-region threshold.
- Hot-region area.
- Weighted centroid of pixels above threshold.

A hot region is accepted only if it exceeds absolute temperature and contrast thresholds and its area is within configured bounds. Alignment becomes valid only after the hot-region centroid remains inside the image-error threshold for the hold duration.

After payload release, the mission records a thermal baseline and requires cooldown before success. Cooldown is defined by configured maximum post-release temperature and minimum temperature drop from the baseline.

The raw thermal image artifact `report_images/fire_thermal_before_suppression.ppm` is included in the repository as the pre-suppression thermal sensor frame. It is kept in its native PPM format for inspection by image tools that support raw portable pixmap data.

## 6. Navigation and Control Design

### 6.1 PX4 Command Isolation

`firewatch_offboard_commander` is the only FireWatch node that publishes:

- `/fmu/in/offboard_control_mode`
- `/fmu/in/trajectory_setpoint`
- `/fmu/in/vehicle_command`

All other mission nodes publish internal FireWatch JSON request topics. The commander translates those requests into PX4 messages and maintains the offboard heartbeat. If a velocity command becomes stale, it holds the vehicle's present position instead of continuing the last velocity indefinitely.

This design prevents conflicting PX4 command publishers and gives the mission manager a simple interface: publish desired position, velocity, arm, or land intent.

### 6.2 Coordinate Frames

The system uses these frame conventions:

- PX4 local position and trajectory setpoints are represented in NED.
- Gazebo model positions are represented in ENU/world coordinates.
- The LiDAR planner chooses path directions in the vehicle body frame.
- RGB image errors are converted to bearing offsets using the camera horizontal field of view and the vehicle heading.

The helper functions in `firewatch_mission/common/frames.py` centralize ENU/NED position conversion, ENU/NED velocity conversion, yaw conversion, body-to-NED velocity conversion, and angle wrapping. This keeps sign conventions out of mission-state code.

### 6.3 LiDAR Planner

The obstacle avoidance node receives:

- `/firewatch/lidar/scan`: 360-degree `LaserScan`.
- `/firewatch/nav/desired_bearing`: NED bearing from the mission manager.
- `/firewatch/vehicle/state`: vehicle heading and position.

It converts the desired NED bearing into a body-frame goal angle and runs `LidarReactiveNavigator`. The planner:

1. Builds a local occupancy grid from the scan.
2. Inflates obstacle cells by vehicle radius plus clearance margin.
3. Marks the vehicle footprint free so planning can start.
4. Uses Dijkstra search to find reachable free cells.
5. Attempts a local goal in the desired bearing direction.
6. Falls back to a reachable frontier if the local goal is blocked.
7. Detects range discontinuities that represent passages and can select the passage center when appropriate.
8. Returns a body-frame path and steering angle.

The ROS node converts the body-frame path into NED waypoints, follows it with a lookahead controller, and replans after distance progress or significant bearing change. It publishes `/firewatch/nav/avoidance_status` so the mission manager can detect prolonged blocked conditions.

### 6.4 Why Local Planning Is Sufficient for This Scenario

The FireWatch world is a wall-course search problem with visible local passages. The mission objective is to follow a sensor-derived fire bearing while avoiding nearby walls. A local LiDAR planner is appropriate because it uses only onboard range data and does not require preloaded corridor waypoints.

The limitation is explicit: if a future environment requires backtracking, memory of previously blocked corridors, or planning around obstacles outside LiDAR range, this design should be extended with a map-backed planner.

## 7. Simulation Design

### 7.1 World

`firewatch.sdf` defines a flat ground plane, a fire source, and multiple wall segments. The walls are collision objects, not only visuals, so LiDAR planning and vehicle collision behavior are based on physical scene geometry.

The world loads Gazebo systems for:

- Physics.
- User commands.
- Scene broadcasting.
- Particle emitters.
- Contacts.
- IMU, air pressure, air speed, navsat, and magnetometer support.
- Sensors using the Ogre2 render engine.

### 7.2 Vehicle

The custom `x500_gimbal` model contains:

- A forward RGB camera on a revolute pitch joint.
- A fixed downward thermal camera.
- A fixed 360-degree GPU LiDAR.

The RGB camera supports smoke search and forward fire detection. The gimbal controller commands pitch modes:

- `SEARCH_SMOKE`: forward search.
- `TRACK_SMOKE`: forward smoke centering.
- `FOLLOW_SMOKE`: slightly pitched view while following the bearing.
- `TRACK_FIRE`: fire tracking.
- `LOOK_DOWN`: downward final alignment.

The thermal camera is fixed downward because final release alignment is an overhead task. The LiDAR is fixed because obstacle avoidance needs a stable horizontal scan around the vehicle.

### 7.3 Fire and Suppression

The fire model provides three separate simulation functions:

- RGB visibility: smoke and flame visuals that the YOLO detector can see.
- Thermal visibility: hot visuals with Gazebo thermal plugins.
- Payload-hit verification: a collision body with a contact sensor.

The simulated suppression node is not an autonomy source. It does not tell the mission where to fly. It handles only the consequence of a release request:

1. Spawn a payload sphere at the vehicle position converted from NED to Gazebo ENU.
2. Apply a powder-burst visual in the release direction.
3. Poll the fire contact sensor.
4. If contact occurs, replace the active fire with a cooled burn footprint and remove the smoke column.
5. Publish payload status.

The mission still requires thermal cooldown after this visual change.

![Suppression result after the simulated release: the active fire is removed and the cooled footprint / foam visual remains for verification.](report_images/extinguished_fire_and_foam.png)

### 7.4 Bridge Compatibility

The install script vendors and builds a Harmonic-compatible `ros_gz_bridge` overlay because ROS 2 Humble apt bridge packages may be built against an older Gazebo ABI. In that mismatch, topics can appear but camera or LiDAR samples may not flow reliably. Building the bridge against the Gazebo Harmonic libraries used by PX4 SITL makes the sensor transport path deterministic for this project.

## 8. Interfaces

### 8.1 FireWatch JSON Topics

| Topic | Producer | Consumer | Meaning |
| --- | --- | --- | --- |
| `/firewatch/vehicle/state` | PX4 command node | Mission, tracker, navigation | Vehicle validity, armed/offboard/landed/failsafe flags, NED position/velocity, heading, and feedback age. |
| `/firewatch/vehicle/arm` | Mission manager | PX4 command node | Request to arm. |
| `/firewatch/vehicle/land` | Mission manager | PX4 command node | Request to land. |
| `/firewatch/nav/setpoint` | Mission manager | PX4 command node | Position setpoint, usually for takeoff or hold behavior. |
| `/firewatch/nav/velocity` | Mission manager or obstacle avoidance | PX4 command node | Velocity command with altitude or z-position constraint. |
| `/firewatch/nav/desired_bearing` | Mission manager | Obstacle avoidance | NED bearing, speed, altitude, source label, and validity flag. |
| `/firewatch/nav/avoidance_status` | Obstacle avoidance | Mission manager, visualizer | Planner status, selected body angle, clearances, and hold flag. |
| `/firewatch/perception/detect_once` | Mission manager | RGB detector | Request for one detector inference frame. |
| `/firewatch/perception/detections` | RGB detector | Target tracker | Detected smoke/fire boxes and associated request context. |
| `/firewatch/target/smoke_bearing` | Target tracker | Mission manager | Validity, NED bearing, confidence, image error, sample count, spread, and request ID. |
| `/firewatch/target/fire_lock` | Target tracker | Mission manager | Validity, fire bounding-box geometry, image error, age, bearing, and request context. |
| `/firewatch/target/thermal_alignment` | Thermal tracker | Mission manager | Hot-region detection, center error, stability time, temperature statistics, and validity. |
| `/firewatch/gimbal/request` | Mission manager | Gimbal controller | Camera mode string that maps to gimbal pitch. |
| `/firewatch/payload/release_request` | Mission manager | Payload/suppression node | Release flag, vehicle NED pose, and burst bearing. |
| `/firewatch/payload/status` | Payload/suppression node | Mission manager | Payload state, success flag, attempt count, and detail string. |
| `/firewatch/mission/state` | Mission manager | Thermal tracker, observers | Active mission state and timing metadata. |
| `/firewatch/mission/summary` | Mission manager | Observers | Terminal result summary. |

### 8.2 Sensor Topics

| Topic | Type | Meaning |
| --- | --- | --- |
| `/firewatch/camera/image_raw` | `sensor_msgs/Image` | Forward/gimballed RGB image used by the detector. |
| `/firewatch/thermal/image_raw` | `sensor_msgs/Image` | Downward thermal image used by the thermal tracker. |
| `/firewatch/lidar/scan` | `sensor_msgs/LaserScan` | Horizontal 360-degree scan used by obstacle avoidance. |

### 8.3 PX4 Topics

The PX4 command node subscribes to PX4 feedback topics including local position, vehicle status, and land detection. It publishes PX4 offboard control mode, trajectory setpoints, and vehicle commands. The rest of the FireWatch system does not publish PX4 topics.

## 9. Configuration

Configuration files are installed with the `firewatch_mission` package:

| File | Contents |
| --- | --- |
| `firewatch_mission/config/mission.yaml` | Mission manager, target tracker, thermal tracker, obstacle avoidance, gimbal controller, visualizer, suppression, and commander parameters. |
| `firewatch_mission/config/detector.yaml` | RGB detector model, inference, confidence, threading, camera topic, and debug-image settings. |
| `firewatch_mission/config/topics.yaml` | Topic-name reference configuration. |
| `firewatch_mission/simulation/gazebo_bridge_config.yaml` | Gazebo-to-ROS camera, thermal, and LiDAR bridge mappings. |

Important parameter groups include:

- Search: altitude, yaw step, settle time, heading tolerance, detector request interval, and timeout.
- Smoke acquisition: image-error threshold, hold time, bearing update gate, stability window, area filter, and memory duration.
- Fire acquisition: confirmation count, confidence/area filters, look-down behavior, and fire memory.
- Thermal alignment: minimum temperature, contrast, hot threshold, area limits, center threshold, and hold time.
- Navigation: vehicle radius, clearance margin, grid resolution, planning horizon, passage detection, replanning distance, and path-follow speed.
- Payload and cooldown: release altitude, release timeout, cooldown temperature limit, cooldown delta, cooldown hold time, and verification timeout.

### 9.1 Key Mission Parameters

The following parameters are central to the system behavior. Values come from `mission.yaml`, `detector.yaml`, `firewatch.sdf`, and `x500_gimbal/model.sdf`.

#### Mission Geometry

| Parameter | Value | Rationale |
| --- | --- | --- |
| Wall height | `6.0 m` | Wall collision boxes in `firewatch.sdf` are 6 m tall. This makes the wall course a real navigation constraint. |
| Search altitude | `4.75 m` | The search altitude is below the 6 m wall height, so the vehicle cannot solve the course by flying over the walls. It must use LiDAR to find openings. |
| Airborne altitude fraction | `0.85` | Takeoff is considered complete at 85% of the requested altitude, allowing the mission to proceed once the vehicle is clearly airborne and close to target height. |
| Release altitude | `5.75 m` | Payload release happens below the wall top while keeping enough height for a visible payload drop and thermal camera coverage. |
| Release altitude tolerance | `0.25 m` | The mission accepts release only when the altitude is within a narrow band around the release height. |
| Fire pose in world | `(18.0, 0.0, 0.0)` | Used only by the Gazebo suppression node to replace the visual fire after contact. It is not used by the mission manager for navigation or release. |

#### Search and RGB Detection

| Parameter | Value | Rationale |
| --- | --- | --- |
| RGB camera horizontal FOV | `2.0 rad` / `114.59 deg` | Wide enough to see smoke during yaw sweeps without requiring very small angular steps. |
| RGB camera resolution | `640 x 360` | Simulation render resolution. The detector downsizes to its configured inference size. |
| Search yaw step | `5.0 deg` | Provides fine angular sampling so the mission can center the smoke plume before locking a bearing. |
| Search yaw rate | `0.18 rad/s` | Slow enough for stable image capture after each commanded yaw step. |
| Search settle time | `1.4 s` | Gives PX4, Gazebo rendering, and the gimbal view time to settle before requesting detection. |
| Search heading tolerance | `3.0 deg` | Detector requests are delayed until the vehicle heading is close to the commanded search heading. |
| Search timeout | `180 s` | Bounds the search phase so a missing detector signal becomes a terminal failure instead of an infinite loop. |
| Detector request interval | `2.5 s` | Prevents excessive CPU inference requests while the vehicle is rotating and settling. |
| Detector inference image size | `320 px` | Reduces CPU cost while preserving enough resolution for large smoke/fire structures. |
| Detector max FPS | `0.5` | Matches the one-frame request model; the mission values settled observations over frame-rate tracking. |
| Smoke confidence threshold | `0.04` | Low threshold preserves distant or weak smoke boxes, which are later filtered by geometry and stability. |
| Fire confidence threshold | `0.05` | Low threshold preserves small fire boxes during transition into final alignment. |

#### Smoke Bearing and Fire Confirmation

| Parameter | Value | Rationale |
| --- | --- | --- |
| Smoke center error threshold | `0.06` | Smoke must be close to the horizontal image center before the mission locks the bearing. |
| Smoke center hold time | `0.5 s` | Avoids locking on a single momentary centered frame. |
| Smoke confirmation count | `2` | Requires repeated smoke evidence before leaving search. |
| Smoke confirmation window | `12.0 s` | Allows low-rate detector requests while still rejecting stale evidence. |
| Smoke memory | `22.0 s` | Allows the vehicle to continue along a locked bearing while walls temporarily block the plume. |
| Smoke bearing update alpha | `0.35` | Refines the locked bearing gradually instead of snapping to each new measurement. |
| Smoke bearing update gate | `45.0 deg` | Rejects large bearing jumps that are likely false positives or different plume lobes. |
| Target tracker smoke stability window | `12.0 s` | Gives the tracker enough history to judge bearing stability at low detector rates. |
| Target tracker smoke stability samples | `2` | Requires at least two smoke-bearing samples before publishing a stable bearing. |
| Target tracker smoke max spread | `28.0 deg` | Rejects inconsistent smoke observations even if individual detections are valid. |
| Fire confirmation count | `1` | A single quality-gated fire lock is enough to begin final fire acquisition because thermal alignment still gates payload release. |
| Fire memory | `6.0 s` | Allows brief loss of RGB fire visibility during camera/gimbal transition. |
| Fire detection max age | `1.5 s` | Prevents old RGB detections from driving state transitions. |

#### LiDAR Planning

| Parameter | Value | Rationale |
| --- | --- | --- |
| LiDAR scan coverage | `360 samples`, `-pi` to `pi` | Full horizontal scan supports passage selection and local avoidance in all directions. |
| LiDAR max range | `30 m` | Longer than the local planning horizon, so planner range is limited by algorithm parameters rather than sensor cutoff in the course. |
| LiDAR update rate | `1 Hz` | Low-rate scan is sufficient because the course is static and the vehicle speed is conservative. |
| Obstacle avoidance command rate | `8 Hz` | Publishes smooth velocity commands between LiDAR replans. |
| Vehicle radius | `0.45 m` | Approximate vehicle footprint used to inflate obstacle cells. |
| Clearance margin | `0.55 m` | Adds safety margin around obstacles; combined inflated radius is 1.0 m. |
| Grid resolution | `0.30 m` | Balances passage detail against planner cost. |
| Grid horizon | `22.0 m` | Local forward planning distance; long enough to see the next passage in the wall course. |
| Grid half width | `18.0 m` | Lateral grid extent around the vehicle for side passages and avoidance arcs. |
| Local goal distance | `16.0 m` | The planner tries to make meaningful progress along the smoke bearing instead of only picking a near obstacle-free point. |
| Replan distance | `3.5 m` | The node executes a local segment before recomputing from a fresh scan and vehicle position. |
| Plan hold time | `0.8 s` | The vehicle pauses briefly while selecting a local plan, reducing command churn around tight passages. |
| Path follow speed | `0.6 m/s` | Conservative speed for wall navigation and low-rate LiDAR. |
| Waypoint tolerance | `0.45 m` | Close enough for local path following without forcing exact grid-cell convergence. |
| Path lookahead | `1.0 m` | Smooths path following by aiming ahead on the selected path. |
| Passage minimum depth | `5.0 m` | Rejects shallow openings that do not represent useful route progress. |
| Passage extra clearance | `0.4 m` | Requires more than the inflated vehicle width before accepting a passage center. |
| Passage range jump | `1.0 m` | Detects wall edge discontinuities that indicate openings. |
| Passage crossing margin | `2.0 m` | Extends the centerline path through the passage rather than stopping at the edge. |
| Passage max goal error | `120.0 deg` | Allows detours through side openings while rejecting passages pointing mostly backward. |
| Blocked path timeout | `18.0 s` | Converts sustained blocked planning into a terminal mission failure. |

#### Thermal Alignment and Suppression

| Parameter | Value | Rationale |
| --- | --- | --- |
| Thermal camera horizontal FOV | `1.35 rad` / `77.35 deg` | Narrower downward view improves final overhead alignment. |
| Thermal camera resolution | `320 x 240` | Enough resolution for centroid-based hot-region alignment. |
| Thermal update rate | `5 Hz` | Faster than RGB detection, because final alignment depends on live thermal feedback. |
| Thermal resolution | `0.02 K/unit` | Converts Gazebo thermal image values into Kelvin estimates. |
| Minimum hot temperature | `500 K` | Rejects normal background surfaces. |
| Minimum thermal contrast | `80 K` | Requires the hot region to stand out from the frame background. |
| Hot threshold fraction | `0.70` | Selects pixels near the top of the frame's thermal contrast range. |
| Hot threshold minimum delta | `60 K` | Ensures the hot mask is above background even in high-temperature frames. |
| Thermal center error threshold | `0.16` | Payload release requires the hot centroid to be near image center. |
| Thermal overhead hold time | `1.0 s` | Requires stable centering before declaring alignment valid. |
| Cooldown maximum temperature | `380 K` | Post-suppression target temperature must fall near a cool burn footprint. |
| Cooldown delta | `180 K` | Suppression must reduce temperature significantly from the release-time baseline. |
| Cooldown hold time | `1.2 s` | Prevents a single cool frame from ending the mission. |
| Suppression verification timeout | `12.0 s` | Bounds the cooldown verification phase. |

#### Payload Simulation

| Parameter | Value | Rationale |
| --- | --- | --- |
| Payload sphere radius | `0.35 m` | Large enough for reliable Gazebo contact detection while visually representing a compact drop payload. |
| Payload sphere mass | `0.6 kg` | Gives the payload physical presence in the simulation without dominating vehicle behavior. |
| Payload drop offset | `0.65 m` | Spawns the payload below the vehicle so it immediately separates from the airframe. |
| Powder burst length | `5.0 m` | Visualizes the release direction and suppression effect. |
| Powder burst lateral spread | `0.75 m` | Gives the burst visible width without covering the whole fire area. |
| Payload contact timeout | `8.0 s` | A drop that does not contact the fire body within this time is considered failed. |

## 10. Verification

### 10.1 Unit Tests

The test suite covers the implementation logic that can be checked without a full simulator:

- Frame and yaw conversion.
- Image geometry and bearing conversion.
- Mission state progression.
- Smoke bearing stabilization and large-jump rejection.
- LiDAR planner behavior in open space, blocked space, narrow gaps, and passages.
- Obstacle avoidance node planning and path following.
- Thermal hot-region detection and alignment publication.
- Payload release conversion from PX4 NED to Gazebo ENU.
- Detector debug metadata and annotation.
- JSON message encoding and type conversion.

### 10.2 Simulation Verification

An end-to-end run is considered successful when logs show:

```text
Smoke bearing locked: ...
LiDAR plan selected: status=...
Fire confirmed during bearing follow; switching to look-down fire centering.
Thermal hot region: valid=True ...
Payload release requested.
Suppression verified by thermal cooldown.
Mission state: complete
```

Inspection outputs are written to:

```text
~/firewatch_debug/gimbal_frames
~/firewatch_debug/thermal_frames
~/firewatch_debug/mission_summaries
```

## 11. Real Aircraft Hardware and Firmware Plan

The runnable prototype uses PX4 SITL because the inherited simulator assets and `x500_gimbal` model are already integrated with PX4/Gazebo. For a physical fire-response drone, the proposed aircraft would use ArduPilot/ArduCopter on a Pixhawk-class controller while preserving the same high-level FireWatch autonomy graph.

### 11.1 Hardware Bill of Materials

| Subsystem | Proposed selection | Reason |
| --- | --- | --- |
| Airframe | Heavy-lift octocopter, approximately 1800-2200 mm motor-to-motor class | Provides redundancy, prop clearance, and useful-load margin for payload release hardware and future tether hardware. |
| Flight controller | Holybro Pixhawk 6C | Supported by both PX4 and ArduPilot, with sufficient IO for sensors, ESC telemetry, payload release, and failsafe wiring. |
| Firmware | ArduPilot / ArduCopter for the physical drone | Mature heavy multicopter tuning workflow, Mission Planner support, broad payload/servo integration, and configurable failsafes. |
| Companion computer | NVIDIA Jetson Orin NX or equivalent | Runs ROS 2, YOLO inference, thermal processing, LiDAR planning, mission state management, and logging. |
| RGB sensor | Forward gimbal RGB camera | Detects smoke/fire bearing during search and approach. |
| Thermal sensor | Downward thermal camera | Centers over the hottest region and verifies cooldown after suppression. |
| Obstacle sensor | 360-degree 2D LiDAR, with optional radar/mmWave altimeter | Supports local obstacle avoidance in smoke and low visibility. |
| Navigation sensors | RTK GNSS, magnetometer, barometer, IMU, rangefinder | Provides outdoor localization and altitude feedback. |
| Payload system | Three-ball fire-extinguishing release rack | Matches the scoped demo's release-and-verify behavior while allowing repeated drops. |
| Power / tether interface | External tether power and fluid interface in future revision | Current prototype does not simulate tether physics; the airframe should reserve mass and mounting volume for it. |

### 11.2 Payload and Propulsion Sizing

The proposed payload concept uses three fire-extinguishing balls. Commercial fire-extinguishing balls in the ELIDE/AFO class are typically around `1.3-1.5 kg` each, so this design budgets `1.5 kg` per ball and `4.5 kg` total suppressant payload. A three-ball rack, release servos, wiring, guards, and mounting structure add roughly `2-3 kg`, giving a near-term release payload budget of about `7-8 kg`.

The aircraft is therefore sized with up to `15 kg` useful-load margin. That margin covers the three-ball system, sensor payload, protective mounts, future tether hardware, and a heavier suppressant mechanism if the payload changes from ball drop to hose/nozzle delivery.

Propulsion should use low-KV heavy-lift motors with large propellers rather than high-KV motors with small propellers. A representative choice is:

- `8x` T-MOTOR U12II KV120-class motors.
- `8x` 30 inch carbon propellers matched to the motor data.
- `8x` T-MOTOR Alpha 120A HV 12S ESCs or equivalent.
- 12S high-current power bus for battery development flights, later replaced or supplemented by tether power conditioning.

The ESC choice follows the motor class: U12II KV120-class motors can draw high current near maximum thrust, so a 120A HV ESC gives practical current and thermal margin instead of running the ESC at its limit. Final propeller, battery/tether voltage, and all-up mass must be validated with measured thrust-stand data before flight.

### 11.3 Why ArduPilot for the Real Drone

PX4 remains the right choice for this submission's existing simulator because the world, airframe, and offboard commander are already built around PX4 SITL. For the physical heavy-lift aircraft, ArduPilot is the recommended firmware because:

- ArduCopter has mature support for large multicopters and field tuning workflows.
- Mission Planner gives practical setup for motor order, ESC calibration, failsafe behavior, payload servo outputs, geofence, and flight-mode testing.
- Pixhawk 6C is supported by ArduPilot.
- Payload release can be implemented through ArduPilot servo, relay, or MAVLink command paths.
- ROS 2 integration is available through ArduPilot DDS interfaces, with MAVLink/MAVROS as a fallback.

### 11.4 Controller Changes for ArduPilot

The current code isolates PX4-specific command publication inside `firewatch_offboard_commander`. That boundary makes the hardware migration straightforward: keep perception, tracking, mission state, thermal verification, and LiDAR planning unchanged, then replace the vehicle-command adapter.

Required controller changes:

- Add `firewatch_ardupilot_commander` beside the current PX4 commander.
- Replace PX4 `/fmu/in/offboard_control_mode`, `/fmu/in/trajectory_setpoint`, and `/fmu/in/vehicle_command` publication with ArduPilot GUIDED-mode position/velocity setpoints.
- Map FireWatch arm, land, hold, velocity, and position requests to ArduPilot mode changes and MAVLink/DDS commands.
- Parse ArduPilot state for armed state, mode, EKF health, landed state, failsafe state, local/global position, velocity, and yaw.
- Route payload release through an ArduPilot servo/relay command instead of a Gazebo contact adapter.
- Retune mission parameters for the heavier aircraft: lower cruise speed near obstacles, slower yaw rate, larger vehicle radius, larger clearance margin, longer takeoff/landing timeouts, and gentler acceleration limits.
- Validate octocopter frame class/type, motor order, thrust expo, ESC calibration, GPS/compass orientation, geofence, RC kill behavior, and emergency land/hold behavior before autonomous release tests.

### 11.5 Tether Expansion

The take-home task requires a tethered drone, but the current demo intentionally scopes tether dynamics out of the runnable simulation. The next engineering step is to add a tether layer on top of the selected airframe and planner:

- Add a ground-station anchor frame and estimate tether length, angle, and tension.
- Add a maximum tether length constraint to the mission manager.
- Add no-wrap obstacle costs to the local planner so the path avoids routing the tether around walls, trees, poles, and vehicles.
- Add tether tension and slack limits as mission failure conditions.
- Keep the payload/suppression interface stable so a ball-drop rack, tethered hose, or future nozzle controller can all report through `/firewatch/payload/status`.

This keeps the current prototype's autonomy structure useful: perception still finds the target, LiDAR still avoids local obstacles, thermal still verifies cooldown, and the tether layer becomes an additional navigation constraint rather than a rewrite of the mission.

## 12. Limitations and Risks

- JSON-over-`String` messages rely on runtime validation rather than generated ROS message type checking.
- The LiDAR planner is local and does not remember a global map; maze-like environments may require a map-backed planner.
- The detector depends on the selected pretrained model and the visual appearance of the simulated smoke/fire assets.
- The Gazebo fire is a visual, thermal, and contact test fixture; it is not a physical model of combustion or smoke dynamics.
- Thermal thresholds are calibrated for the Gazebo thermal values produced by `x500_gimbal` and `firewatch_fire`.
- The simulated payload represents release/contact/cooldown logic, not real suppressant physics.
- CPU inference is intentionally slow and request-gated; higher-speed flight would need faster inference or a different detection schedule.
- The hardware plan is a concept-level bill of materials. Final motor, propeller, ESC, and structural choices require thrust-stand testing and thermal validation at the expected all-up mass.
- The current system does not yet model tether dynamics, tether tension, or tether wrapping around obstacles.

## 13. Future Work

- Replace internal JSON payloads with custom ROS interfaces if the schemas become stable enough to justify generated messages.
- Add a global or map-backed planner for environments that require backtracking or route memory.
- Add detector calibration notes and dataset provenance.
- Add automated end-to-end mission assertions from mission summary files.
- Add fault-injection tests for stale sensors, dropped detector responses, blocked paths, and PX4 failsafe transitions.
- Add a hardware payload abstraction that uses the same `/firewatch/payload/release_request` and `/firewatch/payload/status` boundary.
- Implement the ArduPilot commander adapter and run hardware-in-the-loop tests before field flight.
- Add tether-state topics, no-wrap planning constraints, and tension-based abort conditions.

## 14. References

- ELIDE Fire: fire-extinguishing ball product information and weight class, https://elidefire.elidefire.info/support.htm
- Drones journal article on UAV fire-extinguishing balls, https://www.mdpi.com/2504-446X/3/1/17
- T-MOTOR U12II KV120 product data, https://store.tmotor.com/product/u12-v2-kv120-u-efficiency.html
- Holybro Pixhawk 6C supported firmware, https://docs.holybro.com/autopilot/pixhawk-6c/supported-firmware
- ArduPilot ROS 2 interfaces, https://ardupilot.org/dev/docs/ros2-interfaces.html
