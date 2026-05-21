# FireWatch Submission Guide

**Repository:** [github.com/amirbazzi/firewatch_task](https://github.com/amirbazzi/firewatch_task)  
**Design report:** [firewatch_simulation/DESIGN.pdf](https://github.com/amirbazzi/firewatch_task/blob/main/firewatch_simulation/DESIGN.pdf)  
**Demo video:** [firewatch_simulation/demo_video/firewatch_demo.mp4](https://github.com/amirbazzi/firewatch_task/blob/main/firewatch_simulation/demo_video/firewatch_demo.mp4)  
**Setup guide:** [firewatch_simulation/README.md](https://github.com/amirbazzi/firewatch_task/blob/main/firewatch_simulation/README.md)

## Fastest Reviewer Path

```bash
git clone https://github.com/amirbazzi/firewatch_task.git
cd firewatch_task/firewatch_simulation
./scripts/reviewer_menu.sh
```

The reviewer menu opens with `WELCOME MR SAYEGH` and provides four direct actions:

1. Watch the demo video.
2. Open the design PDF.
3. Start the setup installer.
4. Print the manual run commands.

## What Is Included

FireWatch is a PX4/Gazebo/ROS 2 autonomous fire-response prototype. The demo searches for smoke, locks a visual bearing, avoids walls using 360-degree LiDAR, centers over the hot region with thermal imagery, releases a simulated payload, verifies cooldown, and lands.

The design report also explains the proposed real aircraft: a heavy-lift octocopter, Pixhawk 6C, ArduPilot/ArduCopter migration path, three-payload fire-extinguishing system, propulsion sizing, sensor stack, and future tether/no-wrap planning layer.

## Delivery Note

This submission is packaged as a standalone public repository so reviewers can open the default `main` branch directly without switching branches or accessing unrelated project history.
