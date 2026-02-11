# Ned ROS stack

Licensed under GPLv3 (see [LICENSE file](LICENSE))

This repository contains all ROS packages used on Ned robot (Raspberry Pi 4B - Ubuntu server 20.04 for ARM).
## Ned ROS Stack overview

Here's a global overview of Ned ROS Stack :

![Ned ros stack - global overview](docs/.static/images/ROS_stack_overview.png)

## How to use Ned with a graphical interface ?

You can [download Niryo Studio](https://niryo.com/niryostudio/) (Linux, Windows and MacOS compatible).

## Documentation link

You can find the whole generated documentation of this project at [Niryo Documentation](https://niryorobotics.github.io/ned_ros/)

## Paper Controller (ROS1 - Ned3 Pro)

This repo includes an experimental controller based on the adaptive PID paper. It can:
- send torque/current commands in real-time to joint_5 (DXL ID 6, XM430)
- update the motor PID gains in real-time
- run a sine trajectory test for quick validation

Package:
`niryo_robot_hardware_stack/niryo_robot_paper_controller`

### Topics
- Desired joint state: `/niryo_robot_paper_adaptive_pid_controller/desired_joint_states`
- Torque/current command: `/niryo_robot_paper_adaptive_pid_controller/torque_cmd`
- PID command: `/niryo_robot_paper_adaptive_pid_controller/pid_cmd`
- Position command (PD): `/niryo_robot_paper_adaptive_pid_controller/position_cmd_pd`
- Position command (paper law): `/niryo_robot_paper_adaptive_pid_controller/position_cmd_paper`
- Present current (raw): `/niryo_robot_paper_adaptive_pid_controller/present_current_raw`

### Controller config
`niryo_robot_hardware_stack/niryo_robot_paper_controller/config/ned3pro_paper_controller.yaml`

### Build
```
cd /ws/ned_ros
catkin_make
source devel/setup.bash
```

### Load + switch controllers
```
rosparam load niryo_robot_hardware_stack/niryo_robot_paper_controller/config/ned3pro_paper_controller.yaml
rosservice call /controller_manager/load_controller "name: 'niryo_robot_paper_adaptive_pid_controller'"
rosservice call /controller_manager/switch_controller "{start_controllers: ['niryo_robot_paper_adaptive_pid_controller'], stop_controllers: ['niryo_robot_follow_joint_trajectory_controller'], strictness: 2}"
```

Note: The default trajectory controller must be stopped, otherwise it will conflict with the paper controller.

If you need to disable learning mode:
```
rosservice call /niryo_robot/learning_mode/activate "value: false"
```

### Sine test runner (10 deg)
```
rosrun niryo_robot_paper_controller paper_sine_runner.py --amp-deg 10 --freq-hz 0.1 --rate 50
```

### Manual commands
Torque:
```
rosrun niryo_robot_paper_controller paper_controller_cli.py --torque 0.35
```

PID gains:
```
rosrun niryo_robot_paper_controller paper_controller_cli.py --pid 800 0 100 0 0 0 0
```

Torque vs current:
- `torque_cmd_is_current=false` means `torque_cmd` is treated as N·m and converted to raw current using `torque_to_current`.
- `torque_cmd_is_current=true` means `torque_cmd` is raw current units (XM430 raw unit ≈ 2.69mA).

Position (PD):
```
rostopic pub -1 /niryo_robot_paper_adaptive_pid_controller/position_cmd_pd std_msgs/Float64 "data: 0.0872665"
```

Position (paper law):
```
rostopic pub -1 /niryo_robot_paper_adaptive_pid_controller/position_cmd_paper std_msgs/Float64 "data: 0.0872665"
```

Read present current (raw):
```
rostopic echo /niryo_robot_paper_adaptive_pid_controller/present_current_raw
```
