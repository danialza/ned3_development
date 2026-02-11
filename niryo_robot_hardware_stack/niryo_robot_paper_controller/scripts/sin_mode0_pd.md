# Mode=0 Sine Tracking (Outer PD)

This script generates a sine reference for `joint_5` and uses an outer-loop PD to publish torque/current command to:

- `/niryo_robot_paper_adaptive_pid_controller/torque_cmd`

It is intended for **Operating Mode = 0** (Current Control).
The sine reference is centered at the current joint position when the script starts.

## Script

- `sin_mode0_pd.py`

## Preconditions

1. ROS stack is running.
2. Paper controller is loaded and running.
3. `joint_5` motor (ID=6) is in Operating Mode `0`.
4. Default trajectory controller is stopped.

## Run on robot (SSH)

```bash
source /home/niryo/paper_ctrl_ws/devel/setup.bash
rosrun niryo_robot_paper_controller sin_mode0_pd.py \
  --amplitude-deg 5 \
  --frequency-hz 0.1 \
  --kp 2.0 \
  --kd 0.15 \
  --rate 50 \
  --max-current-raw 120 \
  --max-torque-nm 0.4
```

If your controller is configured with `torque_cmd_is_current=true`, run:

```bash
rosrun niryo_robot_paper_controller sin_mode0_pd.py \
  --amplitude-deg 5 \
  --frequency-hz 0.1 \
  --kp 2.0 \
  --kd 0.15 \
  --rate 50 \
  --max-current-raw 120 \
  --max-torque-nm 0.4 \
  --torque-cmd-is-current
```

## Stop safely

Press `Ctrl+C`, then publish zero torque/current:

```bash
rostopic pub -1 /niryo_robot_paper_adaptive_pid_controller/torque_cmd std_msgs/Float64 "data: 0.0"
```

## Plot with PlotJuggler

Start PlotJuggler:

```bash
rosrun plotjuggler plotjuggler
```

Subscribe to these topics:

- `/niryo_robot_paper_adaptive_pid_controller/debug/q_ref`
- `/niryo_robot_paper_adaptive_pid_controller/debug/q_meas`
- `/niryo_robot_paper_adaptive_pid_controller/debug/q_err`
- `/niryo_robot_paper_adaptive_pid_controller/debug/tau_cmd_nm`
- `/niryo_robot_paper_adaptive_pid_controller/debug/current_cmd_raw`
- `/niryo_robot_paper_adaptive_pid_controller/present_current_raw`

Also useful:

- `/joint_states` (for full robot state)

## Notes

- Keep `amplitude` and clamps small at start.
- In Mode=0, this is torque/current control with an external position loop.
- If behavior is aggressive, reduce `kp`, `kd`, `max-current-raw`, and `max-torque-nm`.
