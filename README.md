# PX4 + Gazebo + ROS2 Firefighting Drone Simulation

This README explains how to run the transferred PX4 + Gazebo + ROS2 autonomous firefighting drone simulation on another laptop.

The package includes:

- ROS2 package: `my_drone_control`
- PX4 `x500_depth` drone setup
- Gazebo OSM city world/model
- Depth-camera obstacle detection
- Obstacle avoidance mission
- Fire detection / fire mission nodes
- OSM city generator script

---

# 1. Expected Environment

The receiving laptop should already have:

- Ubuntu / WSL2
- ROS2 Jazzy
- PX4-Autopilot at:

```bash
~/PX4-Autopilot


~/px4_ros_ws

~/QGroundControl.AppImage

MicroXRCEAgent installed
ros_gz_bridge installed
Python 3 installed


Unzip the Transfer Package

Place drone_firefighting_transfer.zip in the Ubuntu home directory.

Then run:

cd ~
unzip drone_firefighting_transfer.zip

Expected folder:

~/drone_firefighting_transfer/
├── README.md
├── my_drone_control/
├── gazebo_models/
├── gazebo_worlds/
└── generate_osm_gazebo_city.py
3. Copy Files Into Place
3.1 Copy ROS2 Package
mkdir -p ~/px4_ros_ws/src
rm -rf ~/px4_ros_ws/src/my_drone_control
cp -r ~/drone_firefighting_transfer/my_drone_control ~/px4_ros_ws/src/
3.2 Copy Gazebo Models
mkdir -p ~/.gz/models
cp -r ~/drone_firefighting_transfer/gazebo_models/* ~/.gz/models/
3.3 Copy Gazebo Worlds
mkdir -p ~/PX4-Autopilot/Tools/simulation/gz/worlds
cp ~/drone_firefighting_transfer/gazebo_worlds/*.sdf ~/PX4-Autopilot/Tools/simulation/gz/worlds/
3.4 Copy OSM City Generator Script
cp ~/drone_firefighting_transfer/generate_osm_gazebo_city.py ~/
4. Initial Checks
4.1 Check ROS2
source /opt/ros/jazzy/setup.bash
ros2 --version
4.2 Check PX4 Folder
ls ~/PX4-Autopilot

Expected: PX4 repository files should appear.

4.3 Check Gazebo Command

Run:

export PATH=/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin:$PATH
unset GZ_CONFIG_PATH
unset IGN_CONFIG_PATH
hash -r

which gz
gz --commands

Important: gz --commands must include:

sim

If sim is missing, the wrong gz command is being used.

5. Check Transferred Files
5.1 Check ROS Nodes
ls ~/px4_ros_ws/src/my_drone_control/my_drone_control

Expected files include:

avoidance_test.py
obstacle_avoidance.py
fire_detector.py
fire_mission.py
extinguisher.py
orange_detector.py
stability_test.py
5.2 Check ROS Executables Registered in setup.py
grep -A40 "console_scripts" ~/px4_ros_ws/src/my_drone_control/setup.py

Expected entries include:

obstacle_avoidance
avoidance_test
fire_detector
fire_mission
extinguisher
stability_test
5.3 Check Gazebo Models
ls ~/.gz/models

Expected to see one of these:

osm_qatar_city
osm_generated_city
5.4 Check Gazebo Worlds
ls ~/PX4-Autopilot/Tools/simulation/gz/worlds | grep osm

Expected to see one of these:

osm_qatar_city_world.sdf
osm_generated_city_world.sdf
6. Build ROS2 Package
cd ~/px4_ros_ws
source /opt/ros/jazzy/setup.bash
colcon build --packages-select my_drone_control
source install/setup.bash

Expected output:

Finished <<< my_drone_control
7. Launch Sequence

Use separate terminals.

Terminal 1 — MicroXRCEAgent
source /opt/ros/jazzy/setup.bash
MicroXRCEAgent udp4 -p 8888

Keep this terminal running.

Terminal 2 — PX4 + Gazebo + OSM City + x500_depth

Important: do not source ROS in this terminal.

cd ~/PX4-Autopilot

export PATH=/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin:$PATH
unset GZ_CONFIG_PATH
unset IGN_CONFIG_PATH
hash -r

export GZ_SIM_RESOURCE_PATH=$HOME/.gz/models:$HOME/PX4-Autopilot/Tools/simulation/gz/worlds:$GZ_SIM_RESOURCE_PATH

PX4_GZ_WORLD=osm_qatar_city_world \
PX4_GZ_MODEL_POSE="0,-120,0.2,0,0,1.57" \
make px4_sitl gz_x500_depth

If osm_qatar_city_world does not exist, use:

PX4_GZ_WORLD=osm_generated_city_world \
PX4_GZ_MODEL_POSE="0,-120,0.2,0,0,1.57" \
make px4_sitl gz_x500_depth

Expected:

Gazebo opens
OSM city appears
x500_depth drone appears
PX4 terminal reaches pxh>

What the pose means:

x = 0
y = -120
z = 0.2
yaw = 1.57 rad

This places the drone near the beginning of the terrain, facing the +Y direction.

Terminal 3 — QGroundControl
cd ~
./QGroundControl.AppImage

If permission denied:

chmod +x ~/QGroundControl.AppImage
./QGroundControl.AppImage

Wait until QGroundControl connects to the drone.

This is important because PX4 may reject arming if it says:

Preflight Fail: No connection to the GCS
Terminal 4 — ROS/Gazebo Depth Bridge
source /opt/ros/jazzy/setup.bash

ros2 run ros_gz_bridge parameter_bridge \
/depth_camera@sensor_msgs/msg/Image@gz.msgs.Image \
/depth_camera/points@sensor_msgs/msg/PointCloud2@gz.msgs.PointCloudPacked

Keep this terminal running.

8. Verify Depth Camera Feed

Open a new terminal:

source /opt/ros/jazzy/setup.bash
ros2 topic list | grep depth

Expected:

/depth_camera
/depth_camera/points

Check rate:

ros2 topic hz /depth_camera

Expected example:

average rate: 5–10 Hz
9. Run Obstacle Detection Node

Open a new terminal:

source /opt/ros/jazzy/setup.bash
source ~/px4_ros_ws/install/setup.bash

ros2 run my_drone_control obstacle_avoidance

Expected output when clear:

Obstacle: False | Distance_p10: ... | Direction: CLEAR

Expected output when facing a building:

Obstacle: True | Distance_p10: ... | Direction: MOVE_SIDEWAYS

Optional checks:

ros2 topic echo /obstacle_detected
ros2 topic echo /obstacle_distance
10. Run Avoidance Mission

Open a new terminal:

source /opt/ros/jazzy/setup.bash
source ~/px4_ros_ws/install/setup.bash

ros2 run my_drone_control avoidance_test --ros-args \
-p goal_x:=0.0 \
-p goal_y:=240.0 \
-p altitude:=2.0 \
-p avoid_step:=1.5

Expected behavior:

Drone takes off vertically to 2 m
Drone faces forward along +Y
Drone moves from the beginning of the terrain toward the far side
If obstacle is detected:
    Drone stops forward progress
    Drone moves sideways
    Once obstacle clears, drone continues toward the goal
Drone lands at the far side

If the mission reaches State: TAKEOFF but the drone does not move, run this in the PX4 terminal:

commander arm
commander mode offboard

Then check:

commander status

Expected:

Armed
navigation mode: Offboard
11. Optional — Save a Depth Camera Snapshot

Create script:

cat > /tmp/save_depth_once.py <<'PY'
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import numpy as np
import cv2

TOPIC = "/depth_camera"

class SaveDepth(Node):
    def __init__(self):
        super().__init__("save_depth_once")
        self.bridge = CvBridge()
        self.sub = self.create_subscription(Image, TOPIC, self.cb, 10)

    def cb(self, msg):
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="32FC1")
        valid = np.isfinite(depth)
        depth_vis = np.zeros_like(depth, dtype=np.float32)
        depth_vis[valid] = np.clip(depth[valid], 0.0, 10.0)
        depth_vis = 255.0 * (1.0 - depth_vis / 10.0)
        depth_vis = np.clip(depth_vis, 0, 255).astype(np.uint8)
        cv2.imwrite("/tmp/depth_frame.png", depth_vis)
        self.get_logger().info("Saved /tmp/depth_frame.png")
        rclpy.shutdown()

rclpy.init()
node = SaveDepth()
rclpy.spin(node)
PY

Run:

source /opt/ros/jazzy/setup.bash
source ~/px4_ros_ws/install/setup.bash

python3 /tmp/save_depth_once.py
cp /tmp/depth_frame.png ~/depth_frame.png
explorer.exe .

Open:

depth_frame.png

In the image:

Bright = close object
Dark = far object
12. Optional — Save an RGB Camera Snapshot

Create script:

cat > /tmp/save_rgb_once.py <<'PY'
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2

TOPIC = "/world/default/model/x500_depth_0/link/camera_link/sensor/IMX214/image"

class SaveImage(Node):
    def __init__(self):
        super().__init__("save_rgb_once")
        self.bridge = CvBridge()
        self.sub = self.create_subscription(Image, TOPIC, self.cb, 10)

    def cb(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")

        if msg.encoding == "rgb8":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        elif msg.encoding == "rgba8":
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        elif msg.encoding == "bgra8":
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        cv2.imwrite("/tmp/rgb_frame.png", img)
        self.get_logger().info("Saved /tmp/rgb_frame.png")
        rclpy.shutdown()

rclpy.init()
node = SaveImage()
rclpy.spin(node)
PY

Run:

source /opt/ros/jazzy/setup.bash
source ~/px4_ros_ws/install/setup.bash

python3 /tmp/save_rgb_once.py
cp /tmp/rgb_frame.png ~/rgb_frame.png
explorer.exe .

Open:

rgb_frame.png
13. OSM City Generator

The file:

~/generate_osm_gazebo_city.py

can regenerate the Gazebo city from OpenStreetMap data.

It uses:

CENTER_LAT
CENTER_LON
DIST_METERS

For a 200 m × 200 m area, use:

DIST_METERS = 100

because this is a radius around the center point.

Run generator:

source ~/osm_city_venv/bin/activate
python3 ~/generate_osm_gazebo_city.py

Expected:

Downloading OSM buildings...
Downloading OSM roads...
Done.
Buildings generated: ...
Road segments generated: ...
Approx area: 200m x 200m

The generated model is saved to:

~/.gz/models/osm_qatar_city

or:

~/.gz/models/osm_generated_city

depending on the model name in the script.

14. Troubleshooting
Problem: gz --commands does not show sim

Run:

export PATH=/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin:$PATH
unset GZ_CONFIG_PATH
unset IGN_CONFIG_PATH
hash -r
which gz
gz --commands

gz --commands must include:

sim
Problem: PX4 says “No connection to the GCS”

Start QGroundControl:

cd ~
./QGroundControl.AppImage

Then wait until it connects.

Problem: Depth topics are missing

Make sure the bridge terminal is running:

ros2 run ros_gz_bridge parameter_bridge \
/depth_camera@sensor_msgs/msg/Image@gz.msgs.Image \
/depth_camera/points@sensor_msgs/msg/PointCloud2@gz.msgs.PointCloudPacked

Then check:

ros2 topic list | grep depth
Problem: Drone is unstable or waving

Possible causes:

CPU overloaded
Gazebo running slowly
Too many visual objects
WSL graphics load
PX4 timing instability

Try:

Close heavy applications
Close browser tabs
Run only Gazebo, QGC, bridge, obstacle node, and mission node
Test on stronger hardware
Reduce city complexity if needed
Problem: Obstacle is always false

Check:

ros2 topic hz /depth_camera
ros2 run my_drone_control obstacle_avoidance

Make sure:

Depth bridge is running
Drone is facing buildings
Drone altitude is low enough to see building facades
Buildings are in front of the camera
Problem: Mission reaches TAKEOFF but drone does not move

In PX4 terminal:

commander status

If not armed/offboard:

commander arm
commander mode offboard
Problem: Gazebo world does not load

Check that the model and world exist:

ls ~/.gz/models
ls ~/PX4-Autopilot/Tools/simulation/gz/worlds | grep osm

Check resource path:

export GZ_SIM_RESOURCE_PATH=$HOME/.gz/models:$HOME/PX4-Autopilot/Tools/simulation/gz/worlds:$GZ_SIM_RESOURCE_PATH
15. Important Files

ROS package:

~/px4_ros_ws/src/my_drone_control

Important ROS nodes:

obstacle_avoidance.py  -> reads depth camera and publishes obstacle status
avoidance_test.py      -> moves drone across city while avoiding buildings
fire_detector.py       -> YOLO fire detection
fire_mission.py        -> fire mission logic
extinguisher.py        -> simulated extinguisher release
orange_detector.py     -> HSV backup detector
stability_test.py      -> waypoint movement test

Gazebo models:

~/.gz/models/osm_qatar_city
~/.gz/models/osm_generated_city

Gazebo worlds:

~/PX4-Autopilot/Tools/simulation/gz/worlds/osm_qatar_city_world.sdf
~/PX4-Autopilot/Tools/simulation/gz/worlds/osm_generated_city_world.sdf
16. Terminal Summary

Minimum required terminals:

Terminal 1: MicroXRCEAgent
Terminal 2: PX4 + Gazebo
Terminal 3: QGroundControl
Terminal 4: Depth bridge
Terminal 5: obstacle_avoidance
Terminal 6: avoidance_test

Recommended launch order:

1. MicroXRCEAgent
2. PX4 + Gazebo
3. QGroundControl
4. Depth bridge
5. obstacle_avoidance
6. avoidance_test
