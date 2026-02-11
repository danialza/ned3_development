#!/usr/bin/env python3
import argparse
import math

import rospy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64


class Mode0SinePD:
    def __init__(self, args):
        self.ns = args.ns.rstrip('/')
        self.joint_name = args.joint
        self.rate_hz = args.rate

        self.amplitude_rad = math.radians(args.amplitude_deg)
        self.frequency_hz = args.frequency_hz
        self.kp = args.kp
        self.kd = args.kd

        self.torque_cmd_is_current = args.torque_cmd_is_current
        self.torque_to_current = args.torque_to_current
        self.max_current_raw = abs(args.max_current_raw)
        self.max_torque_nm = abs(args.max_torque_nm)
        self.command_sign = 1.0 if args.command_sign >= 0.0 else -1.0
        self.current_bias_raw = float(args.current_bias_raw)
        self.max_current_slew = abs(args.max_current_slew)
        self.max_error_rad = math.radians(abs(args.max_error_deg))
        self.max_delta_rad = math.radians(abs(args.max_delta_deg))
        self.stale_timeout = max(0.05, args.stale_timeout)
        self.prev_cmd_raw = 0.0

        self.q = None
        self.qd = 0.0
        self.last_q_time = None
        self.start_time = None
        self.center_position = None

        self.torque_pub = rospy.Publisher(self.ns + '/torque_cmd', Float64, queue_size=1)
        self.q_ref_pub = rospy.Publisher(self.ns + '/debug/q_ref', Float64, queue_size=1)
        self.q_meas_pub = rospy.Publisher(self.ns + '/debug/q_meas', Float64, queue_size=1)
        self.err_pub = rospy.Publisher(self.ns + '/debug/q_err', Float64, queue_size=1)
        self.tau_pub = rospy.Publisher(self.ns + '/debug/tau_cmd_nm', Float64, queue_size=1)
        self.cur_pub = rospy.Publisher(self.ns + '/debug/current_cmd_raw', Float64, queue_size=1)

        rospy.Subscriber('/joint_states', JointState, self._joint_state_cb, queue_size=1)

    def _joint_state_cb(self, msg):
        try:
            idx = msg.name.index(self.joint_name)
        except ValueError:
            return

        if idx < len(msg.position):
            self.q = msg.position[idx]
            self.last_q_time = rospy.Time.now().to_sec()
        if idx < len(msg.velocity):
            self.qd = msg.velocity[idx]

    def run(self):
        rospy.loginfo('Mode0SinePD started for joint=%s ns=%s', self.joint_name, self.ns)
        rate = rospy.Rate(self.rate_hz)
        self.start_time = rospy.Time.now().to_sec()

        while not rospy.is_shutdown():
            if self.q is None:
                rate.sleep()
                continue

            # Use current pose as sine center to avoid hard saturation around absolute zero.
            if self.center_position is None:
                self.center_position = self.q
                rospy.loginfo('Mode0SinePD center position locked at %.4f rad', self.center_position)

            t = rospy.Time.now().to_sec() - self.start_time
            now = rospy.Time.now().to_sec()
            if self.last_q_time is None or (now - self.last_q_time) > self.stale_timeout:
                rospy.logerr('Joint feedback stale (%.3fs). Sending zero command and stopping.',
                             0.0 if self.last_q_time is None else (now - self.last_q_time))
                self.torque_pub.publish(Float64(data=0.0))
                return

            omega = 2.0 * math.pi * self.frequency_hz

            q_ref = self.center_position + self.amplitude_rad * math.sin(omega * t)
            qd_ref = self.amplitude_rad * omega * math.cos(omega * t)

            err = q_ref - self.q
            delta_from_center = self.q - self.center_position
            if abs(err) > self.max_error_rad:
                rospy.logerr('Position error exceeded limit (err=%.4f rad). Sending zero and stopping.', err)
                self.torque_pub.publish(Float64(data=0.0))
                return
            if abs(delta_from_center) > self.max_delta_rad:
                rospy.logerr('Joint moved too far from center (delta=%.4f rad). Sending zero and stopping.',
                             delta_from_center)
                self.torque_pub.publish(Float64(data=0.0))
                return

            err_d = qd_ref - self.qd

            tau_nm = self.kp * err + self.kd * err_d
            tau_nm = max(-self.max_torque_nm, min(self.max_torque_nm, tau_nm))

            if self.torque_cmd_is_current:
                control_raw = tau_nm
            else:
                control_raw = tau_nm * self.torque_to_current

            # Apply sign only to feedback control path; keep bias absolute for easy tuning.
            cmd_raw = (self.command_sign * control_raw) + self.current_bias_raw

            # Optional slew-rate limiter to avoid bang-bang oscillation.
            if self.max_current_slew > 0.0:
                max_step = self.max_current_slew / max(1.0, self.rate_hz)
                if cmd_raw > self.prev_cmd_raw + max_step:
                    cmd_raw = self.prev_cmd_raw + max_step
                elif cmd_raw < self.prev_cmd_raw - max_step:
                    cmd_raw = self.prev_cmd_raw - max_step

            cmd_raw = max(-self.max_current_raw, min(self.max_current_raw, cmd_raw))
            self.prev_cmd_raw = cmd_raw

            self.torque_pub.publish(Float64(data=cmd_raw))
            self.q_ref_pub.publish(Float64(data=q_ref))
            self.q_meas_pub.publish(Float64(data=self.q))
            self.err_pub.publish(Float64(data=err))
            self.tau_pub.publish(Float64(data=tau_nm))
            self.cur_pub.publish(Float64(data=cmd_raw))

            rate.sleep()


def build_parser():
    parser = argparse.ArgumentParser(description='Sine position tracking in Mode=0 using outer-loop PD and torque/current command')
    parser.add_argument('--ns', default='/niryo_robot_paper_adaptive_pid_controller', help='controller namespace')
    parser.add_argument('--joint', default='joint_5', help='joint name to control')

    parser.add_argument('--amplitude-deg', type=float, default=5.0, help='sine amplitude in degrees')
    parser.add_argument('--frequency-hz', type=float, default=0.10, help='sine frequency in Hz')
    parser.add_argument('--rate', type=float, default=50.0, help='control loop rate in Hz')

    parser.add_argument('--kp', type=float, default=2.0, help='outer-loop proportional gain')
    parser.add_argument('--kd', type=float, default=0.15, help='outer-loop derivative gain')

    parser.add_argument('--torque-cmd-is-current', action='store_true',
                        help='publish raw current directly (torque_cmd_is_current=true in controller)')
    parser.add_argument('--torque-to-current', type=float, default=210.0,
                        help='raw current per N.m when torque_cmd_is_current=false')

    parser.add_argument('--max-current-raw', type=float, default=120.0,
                        help='safety clamp for command (raw current units)')
    parser.add_argument('--max-torque-nm', type=float, default=0.40,
                        help='safety clamp for tau command before conversion')
    parser.add_argument('--current-bias-raw', type=float, default=0.0,
                        help='constant raw current bias added after feedback sign')
    parser.add_argument('--max-current-slew', type=float, default=120.0,
                        help='max command slew (raw current units per second); set 0 to disable')
    parser.add_argument('--command-sign', type=float, default=1.0,
                        help='set to -1.0 if command direction is inverted')
    parser.add_argument('--max-error-deg', type=float, default=6.0,
                        help='stop if |q_ref-q| exceeds this limit')
    parser.add_argument('--max-delta-deg', type=float, default=8.0,
                        help='stop if joint moves farther than this from locked center')
    parser.add_argument('--stale-timeout', type=float, default=0.25,
                        help='stop if joint feedback is stale for this many seconds')
    return parser


def main():
    rospy.init_node('sin_mode0_pd')
    args = build_parser().parse_args(rospy.myargv()[1:])
    node = Mode0SinePD(args)
    node.run()


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
