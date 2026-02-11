#!/usr/bin/env python3
import argparse
import math
import os

import numpy as np
import rospy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64

from paper_formulas_cnnpid import (
    AdaptiveNNConfig,
    BLFConfig,
    adaptive_gain_from_nn,
    build_rbf_input,
    constrained_pid_torque,
    generalized_error,
    pid_base_gains_from_kappa0,
    position_error,
    rbf_gaussian_basis,
    unconstrained_pid_torque,
    update_nn_weights,
    velocity_error,
)


class PaperCNNPIDMode0:
    """ROS runtime wrapper for paper formulas (single-joint practical implementation)."""

    def __init__(self, args):
        self.ns = args.ns.rstrip('/')
        self.joint_name = args.joint
        self.rate_hz = args.rate

        self.amplitude_rad = math.radians(args.amplitude_deg)
        self.frequency_hz = args.frequency_hz

        self.kappa0 = args.kappa0
        self.kd = args.kd
        self.nn_cfg = AdaptiveNNConfig(alpha=args.alpha, gamma=args.gamma, lambda_reg=args.lambda_reg)
        self.use_blf = not args.disable_blf
        self.blf_cfg = BLFConfig(kb=args.kb, C=args.constraint_c)

        self.torque_cmd_is_current = args.torque_cmd_is_current
        self.torque_to_current = args.torque_to_current
        self.max_current_raw = abs(args.max_current_raw)
        self.max_torque_nm = abs(args.max_torque_nm)
        self.command_sign = 1.0 if args.command_sign >= 0.0 else -1.0
        self.current_bias_raw = float(args.current_bias_raw)
        self.max_current_slew = abs(args.max_current_slew)
        self.deadzone_current_raw = abs(args.deadzone_current_raw)
        self.gravity_current_amp_raw = float(args.gravity_current_amp_raw)
        self.gravity_phase_rad = math.radians(args.gravity_phase_deg)
        self.integral_limit = abs(args.integral_limit)
        self.anti_windup = not args.disable_anti_windup

        self.max_error_rad = math.radians(abs(args.max_error_deg))
        self.max_delta_rad = math.radians(abs(args.max_delta_deg))
        self.stale_timeout = max(0.05, args.stale_timeout)
        self.csv_path = args.log_csv
        self.csv_decimate = max(1, args.csv_decimate)

        self.prev_cmd_raw = 0.0
        self.prev_z = 0.0
        self.loop_count = 0

        self.q = None
        self.qd = 0.0
        self.last_q_time = None
        self.start_time = None
        self.center_position = None
        self.last_step_time = None

        self.e_int = 0.0
        self.w_hat = np.zeros((args.sigma,), dtype=float)
        self.sigma = args.sigma
        self.rbf_width = args.rbf_width

        self.centers = np.zeros((self.sigma, 6), dtype=float)
        self.widths = np.full((self.sigma,), self.rbf_width, dtype=float)
        self.csv_file = None

        self.torque_pub = rospy.Publisher(self.ns + '/torque_cmd', Float64, queue_size=1)

        self.q_ref_pub = rospy.Publisher(self.ns + '/debug/q_ref', Float64, queue_size=1)
        self.q_meas_pub = rospy.Publisher(self.ns + '/debug/q_meas', Float64, queue_size=1)
        self.e_pub = rospy.Publisher(self.ns + '/debug/e', Float64, queue_size=1)
        self.e_dot_pub = rospy.Publisher(self.ns + '/debug/e_dot', Float64, queue_size=1)
        self.z_pub = rospy.Publisher(self.ns + '/debug/z', Float64, queue_size=1)
        self.kappa_d_pub = rospy.Publisher(self.ns + '/debug/kappa_d', Float64, queue_size=1)
        self.kappa_p_pub = rospy.Publisher(self.ns + '/debug/kappa_p', Float64, queue_size=1)
        self.kappa_i_pub = rospy.Publisher(self.ns + '/debug/kappa_i', Float64, queue_size=1)
        self.kd_total_pub = rospy.Publisher(self.ns + '/debug/kd_total', Float64, queue_size=1)
        self.kp_total_pub = rospy.Publisher(self.ns + '/debug/kp_total', Float64, queue_size=1)
        self.ki_total_pub = rospy.Publisher(self.ns + '/debug/ki_total', Float64, queue_size=1)
        self.w_hat_norm_pub = rospy.Publisher(self.ns + '/debug/w_hat_norm', Float64, queue_size=1)
        self.tau_un_pub = rospy.Publisher(self.ns + '/debug/tau_unconstrained_nm', Float64, queue_size=1)
        self.tau_blf_pub = rospy.Publisher(self.ns + '/debug/tau_blf_nm', Float64, queue_size=1)
        self.tau_cmd_pub = rospy.Publisher(self.ns + '/debug/tau_cmd_nm', Float64, queue_size=1)
        self.i_from_tau_pub = rospy.Publisher(self.ns + '/debug/current_from_tau_raw', Float64, queue_size=1)
        self.i_gravity_pub = rospy.Publisher(self.ns + '/debug/current_gravity_raw', Float64, queue_size=1)
        self.cur_cmd_pub = rospy.Publisher(self.ns + '/debug/current_cmd_raw', Float64, queue_size=1)
        self.e_int_pub = rospy.Publisher(self.ns + '/debug/e_int', Float64, queue_size=1)
        self.err_pub = rospy.Publisher(self.ns + '/debug/q_err', Float64, queue_size=1)

        rospy.Subscriber('/joint_states', JointState, self._joint_state_cb, queue_size=1)

        if self.csv_path:
            self._open_csv()

    def _open_csv(self):
        folder = os.path.dirname(self.csv_path)
        if folder and not os.path.isdir(folder):
            os.makedirs(folder)
        self.csv_file = open(self.csv_path, 'w', encoding='utf-8')
        self.csv_file.write(
            't,q_ref,q_meas,qd_ref,e,e_dot,e_int,z,z_dot,kappa_d,w_hat_norm,'
            'kappa_p,kappa_i,kp_total,ki_total,kd_total,'
            'tau_un_nm,tau_blf_nm,tau_cmd_nm,current_from_tau_raw,current_gravity_raw,cmd_raw\\n'
        )
        self.csv_file.flush()

    def _write_csv_row(self, row):
        if self.csv_file is None:
            return
        self.loop_count += 1
        if (self.loop_count % self.csv_decimate) != 0:
            return
        self.csv_file.write(','.join(f'{v:.10f}' for v in row) + '\\n')
        if (self.loop_count % (self.csv_decimate * 20)) == 0:
            self.csv_file.flush()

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

    def _safe_stop(self, reason):
        rospy.logerr('%s Sending zero command and stopping.', reason)
        self.torque_pub.publish(Float64(data=0.0))
        if self.csv_file is not None:
            self.csv_file.flush()
            self.csv_file.close()
            self.csv_file = None

    def run(self):
        rospy.loginfo('PaperCNNPIDMode0 started: joint=%s ns=%s use_blf=%s', self.joint_name, self.ns, self.use_blf)
        rate = rospy.Rate(self.rate_hz)
        now = rospy.Time.now().to_sec()
        self.start_time = now
        self.last_step_time = now

        while not rospy.is_shutdown():
            if self.q is None:
                rate.sleep()
                continue

            if self.center_position is None:
                self.center_position = self.q
                rospy.loginfo('Center position locked at %.4f rad', self.center_position)

            now = rospy.Time.now().to_sec()
            dt = max(1e-4, now - self.last_step_time)
            self.last_step_time = now

            if self.last_q_time is None or (now - self.last_q_time) > self.stale_timeout:
                self._safe_stop('Joint feedback stale (%.3fs).' % (0.0 if self.last_q_time is None else (now - self.last_q_time)))
                return

            t = now - self.start_time
            omega = 2.0 * math.pi * self.frequency_hz

            q_ref = self.center_position + self.amplitude_rad * math.sin(omega * t)
            qd_ref = self.amplitude_rad * omega * math.cos(omega * t)
            qdd_ref = -self.amplitude_rad * (omega ** 2) * math.sin(omega * t)

            e = float(position_error(np.array([q_ref]), np.array([self.q]))[0])
            e_dot = float(velocity_error(np.array([qd_ref]), np.array([self.qd]))[0])
            e_int_candidate = self.e_int + (e * dt)
            if self.integral_limit > 0.0:
                e_int_candidate = max(-self.integral_limit, min(self.integral_limit, e_int_candidate))
            e_int_used = e_int_candidate

            z = float(generalized_error(np.array([e]), np.array([e_int_used]), np.array([e_dot]), self.kappa0)[0])
            z_dot = (z - self.prev_z) / dt

            delta_from_center = self.q - self.center_position
            if abs(e) > self.max_error_rad:
                self._safe_stop('Position error exceeded limit (e=%.4f rad).' % e)
                return
            if abs(delta_from_center) > self.max_delta_rad:
                self._safe_stop('Joint moved too far from center (delta=%.4f rad).' % delta_from_center)
                return

            if self.use_blf and abs(z) >= self.blf_cfg.C:
                rospy.logwarn_throttle(1.0, 'BLF boundary touched: |z|=%.4f >= C=%.4f', abs(z), self.blf_cfg.C)

            Z_in = build_rbf_input(
                e=np.array([e]),
                e_dot=np.array([e_dot]),
                q=np.array([self.q]),
                z=np.array([z]),
                q_ddot_d=np.array([qdd_ref]),
                z_dot=np.array([z_dot]),
            )
            h = rbf_gaussian_basis(Z_in, self.centers, self.widths)

            kappa_D = adaptive_gain_from_nn(self.nn_cfg.alpha, self.w_hat, h)
            self.w_hat, _ = update_nn_weights(self.w_hat, np.array([z]), h, self.nn_cfg, dt)
            kappa_P = 2.0 * self.kappa0 * kappa_D
            kappa_I = (self.kappa0 ** 2) * kappa_D

            tau_un = float(unconstrained_pid_torque(self.kd, kappa_D, np.array([z]))[0])
            kd_blf = 0.0
            if self.use_blf:
                tau_cmd = float(constrained_pid_torque(self.kd, kappa_D, np.array([z]), self.blf_cfg)[0])
                denom = (self.blf_cfg.C ** 2) - (z ** 2)
                if abs(denom) < 1e-9:
                    denom = 1e-9 if denom >= 0.0 else -1e-9
                kd_blf = float(self.blf_cfg.kb / denom)
            else:
                tau_cmd = tau_un

            tau_blf = tau_cmd - tau_un
            tau_cmd_sat = max(-self.max_torque_nm, min(self.max_torque_nm, tau_cmd))
            if self.anti_windup:
                # Freeze integral when torque saturates and error pushes deeper into saturation.
                saturated = abs(tau_cmd - tau_cmd_sat) > 1e-9
                same_dir = (tau_cmd * e) > 0.0
                if saturated and same_dir:
                    e_int_used = self.e_int
                    z = float(generalized_error(np.array([e]), np.array([e_int_used]), np.array([e_dot]), self.kappa0)[0])
                    z_dot = (z - self.prev_z) / dt
                    tau_un = float(unconstrained_pid_torque(self.kd, kappa_D, np.array([z]))[0])
                    if self.use_blf:
                        tau_cmd = float(constrained_pid_torque(self.kd, kappa_D, np.array([z]), self.blf_cfg)[0])
                        denom = (self.blf_cfg.C ** 2) - (z ** 2)
                        if abs(denom) < 1e-9:
                            denom = 1e-9 if denom >= 0.0 else -1e-9
                        kd_blf = float(self.blf_cfg.kb / denom)
                    else:
                        tau_cmd = tau_un
                    tau_blf = tau_cmd - tau_un
                    tau_cmd_sat = max(-self.max_torque_nm, min(self.max_torque_nm, tau_cmd))

            tau_cmd = tau_cmd_sat
            self.e_int = e_int_used
            self.prev_z = z
            kp_base, ki_base, kd_base = pid_base_gains_from_kappa0(self.kd, self.kappa0)
            kp_total = kp_base + kappa_P + (2.0 * self.kappa0 * kd_blf)
            ki_total = ki_base + kappa_I + ((self.kappa0 ** 2) * kd_blf)
            kd_total = kd_base + kappa_D + kd_blf

            if self.torque_cmd_is_current:
                control_raw = tau_cmd
            else:
                control_raw = tau_cmd * self.torque_to_current
            current_from_tau_raw = tau_cmd * self.torque_to_current

            gravity_current_raw = self.gravity_current_amp_raw * math.sin((self.q - self.center_position) + self.gravity_phase_rad)
            cmd_raw = (self.command_sign * control_raw) + self.current_bias_raw + gravity_current_raw

            if self.deadzone_current_raw > 0.0 and abs(cmd_raw) > 1e-9 and abs(cmd_raw) < self.deadzone_current_raw:
                cmd_raw = math.copysign(self.deadzone_current_raw, cmd_raw)

            if self.max_current_slew > 0.0:
                max_step = self.max_current_slew * dt
                if cmd_raw > self.prev_cmd_raw + max_step:
                    cmd_raw = self.prev_cmd_raw + max_step
                elif cmd_raw < self.prev_cmd_raw - max_step:
                    cmd_raw = self.prev_cmd_raw - max_step

            cmd_raw = max(-self.max_current_raw, min(self.max_current_raw, cmd_raw))
            self.prev_cmd_raw = cmd_raw

            self.torque_pub.publish(Float64(data=cmd_raw))

            self.q_ref_pub.publish(Float64(data=q_ref))
            self.q_meas_pub.publish(Float64(data=self.q))
            self.e_pub.publish(Float64(data=e))
            self.e_dot_pub.publish(Float64(data=e_dot))
            self.z_pub.publish(Float64(data=z))
            self.kappa_d_pub.publish(Float64(data=kappa_D))
            self.kappa_p_pub.publish(Float64(data=kappa_P))
            self.kappa_i_pub.publish(Float64(data=kappa_I))
            self.kp_total_pub.publish(Float64(data=kp_total))
            self.ki_total_pub.publish(Float64(data=ki_total))
            self.kd_total_pub.publish(Float64(data=kd_total))
            self.w_hat_norm_pub.publish(Float64(data=float(np.linalg.norm(self.w_hat))))
            self.tau_un_pub.publish(Float64(data=tau_un))
            self.tau_blf_pub.publish(Float64(data=tau_blf))
            self.tau_cmd_pub.publish(Float64(data=tau_cmd))
            self.i_from_tau_pub.publish(Float64(data=current_from_tau_raw))
            self.i_gravity_pub.publish(Float64(data=gravity_current_raw))
            self.cur_cmd_pub.publish(Float64(data=cmd_raw))
            self.e_int_pub.publish(Float64(data=self.e_int))
            self.err_pub.publish(Float64(data=e))

            self._write_csv_row(
                (
                    t,
                    q_ref,
                    self.q,
                    qd_ref,
                    e,
                    e_dot,
                    self.e_int,
                    z,
                    z_dot,
                    kappa_D,
                    float(np.linalg.norm(self.w_hat)),
                    kappa_P,
                    kappa_I,
                    kp_total,
                    ki_total,
                    kd_total,
                    tau_un,
                    tau_blf,
                    tau_cmd,
                    current_from_tau_raw,
                    gravity_current_raw,
                    cmd_raw,
                )
            )

            rate.sleep()

        if self.csv_file is not None:
            self.csv_file.flush()
            self.csv_file.close()


def build_parser():
    p = argparse.ArgumentParser(
        description='Paper-based constrained neural adaptive PID (Mode=0) for one joint practical run'
    )

    p.add_argument('--ns', default='/niryo_robot_paper_adaptive_pid_controller', help='controller namespace')
    p.add_argument('--joint', default='joint_5', help='joint name to control')
    p.add_argument('--rate', type=float, default=50.0, help='control loop rate Hz')

    p.add_argument('--amplitude-deg', type=float, default=0.2, help='sine amplitude deg')
    p.add_argument('--frequency-hz', type=float, default=0.005, help='sine frequency Hz')

    p.add_argument('--kappa0', type=float, default=1.0, help='paper gain coupling parameter kappa0')
    p.add_argument('--kd', type=float, default=10.0, help='constant kd in paper compact PID')
    p.add_argument('--alpha', type=float, default=10.0, help='adaptive gain alpha (Eq.7/8)')
    p.add_argument('--gamma', type=float, default=100.0, help='adaptive update gain gamma (Eq.8)')
    p.add_argument('--lambda-reg', type=float, default=0.05, help='regularization lambda in Eq.8')

    p.add_argument('--sigma', type=int, default=10, help='number of RBF nodes')
    p.add_argument('--rbf-width', type=float, default=10.0, help='RBF Gaussian width')

    p.add_argument('--disable-blf', action='store_true', help='disable BLF term and run unconstrained Eq.6')
    p.add_argument('--kb', type=float, default=1.0, help='BLF gain kb')
    p.add_argument('--constraint-c', type=float, default=0.1, help='BLF boundary C for |z|<C')

    p.add_argument('--torque-cmd-is-current', action='store_true',
                   help='publish raw current directly (controller expects current units)')
    p.add_argument('--torque-to-current', type=float, default=210.0,
                   help='raw current per N.m when torque_cmd_is_current=false')
    p.add_argument('--max-current-raw', type=float, default=12.0,
                   help='safety clamp on raw current command')
    p.add_argument('--max-torque-nm', type=float, default=0.1,
                   help='safety clamp on paper torque output before conversion')
    p.add_argument('--current-bias-raw', type=float, default=-10.0,
                   help='constant raw current bias added after sign')
    p.add_argument('--max-current-slew', type=float, default=20.0,
                   help='max command slew in raw current units per second (0 to disable)')
    p.add_argument('--deadzone-current-raw', type=float, default=0.0,
                   help='minimum nonzero current magnitude to overcome motor deadzone (raw units)')
    p.add_argument('--gravity-current-amp-raw', type=float, default=0.0,
                   help='gravity compensation amplitude in raw current units')
    p.add_argument('--gravity-phase-deg', type=float, default=0.0,
                   help='phase for gravity compensation sin(q-center+phase)')
    p.add_argument('--integral-limit', type=float, default=2.0,
                   help='absolute clamp for integral state e_int')
    p.add_argument('--disable-anti-windup', action='store_true',
                   help='disable anti-windup freezing when torque saturates')
    p.add_argument('--command-sign', type=float, default=-1.0,
                   help='set -1 if actuator direction is inverted')

    p.add_argument('--max-error-deg', type=float, default=40.0, help='stop if |e| exceeds this')
    p.add_argument('--max-delta-deg', type=float, default=45.0, help='stop if joint drifts too far from center')
    p.add_argument('--stale-timeout', type=float, default=0.25, help='stop if joint feedback is stale')
    p.add_argument('--log-csv', default='', help='optional path to save debug log CSV for paper-style plots')
    p.add_argument('--csv-decimate', type=int, default=1, help='log every N control cycles (1=all)')
    return p


def main():
    rospy.init_node('paper_cnnpid_mode0_ros')
    args = build_parser().parse_args(rospy.myargv()[1:])
    node = PaperCNNPIDMode0(args)
    node.run()


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
