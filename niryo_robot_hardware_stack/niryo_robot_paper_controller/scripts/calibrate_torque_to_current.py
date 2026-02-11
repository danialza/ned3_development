#!/usr/bin/env python3
import argparse
import csv
import os

import numpy as np
import rospy
import rostopic
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64


class TorqueToCurrentCalibrator:
    def __init__(self, args):
        self.ns = args.ns.rstrip('/')
        self.joint_name = args.joint
        self.duration = args.duration
        self.rate_hz = args.rate
        self.max_pair_dt = args.max_pair_dt
        self.min_abs_tau = args.min_abs_tau
        self.max_abs_qd = args.max_abs_qd
        self.min_samples = args.min_samples
        self.csv_path = args.csv
        self.status_period = args.status_period
        self.current_topic_arg = args.current_topic

        self.latest_tau = None
        self.latest_tau_t = None
        self.latest_i = None
        self.latest_i_t = None
        self.latest_qd = None
        self.latest_qd_t = None

        self.samples = []  # (t, tau_nm, i_meas_raw, qd)
        self.reject_not_fresh = 0
        self.reject_not_static = 0
        self.reject_tau_small = 0

        tau_topic = self.ns + '/debug/tau_cmd_nm'
        i_topic = self._choose_current_topic()

        rospy.Subscriber(tau_topic, Float64, self._tau_cb, queue_size=1)
        self._subscribe_numeric_topic(i_topic, self._i_cb)
        rospy.Subscriber('/joint_states', JointState, self._joint_cb, queue_size=1)

        rospy.loginfo('Calibrator listening: tau=%s i=%s joint_states=/joint_states', tau_topic, i_topic)

    def _subscribe_numeric_topic(self, topic_name, callback):
        """
        Subscribe to a numeric std_msgs topic even if exact type is Int32/Float64/etc.
        """
        topic_class, _, _ = rostopic.get_topic_class(topic_name, blocking=True)
        if topic_class is None:
            raise RuntimeError('Could not resolve topic type for %s' % topic_name)
        rospy.loginfo('Resolved %s type as %s', topic_name, topic_class.__name__)
        rospy.Subscriber(topic_name, topic_class, callback, queue_size=1)

    def _choose_current_topic(self):
        """
        Select current-like topic.
        Priority when auto:
        1) present_current_raw (measured hardware current)
        2) debug/current_from_tau_raw (computed from torque mapping)
        3) debug/current_cmd_raw (final commanded current after shaping)
        """
        if self.current_topic_arg and self.current_topic_arg != 'auto':
            rospy.loginfo('Using user-selected current topic: %s', self.current_topic_arg)
            return self.current_topic_arg

        candidates = [
            self.ns + '/present_current_raw',
            self.ns + '/debug/current_from_tau_raw',
            self.ns + '/debug/current_cmd_raw',
        ]
        published = set(name for name, _ in rospy.get_published_topics())

        for topic in candidates:
            if topic in published:
                if topic.endswith('/present_current_raw'):
                    rospy.logwarn('Using measured current topic: %s', topic)
                elif topic.endswith('/debug/current_from_tau_raw'):
                    rospy.logwarn('Measured current topic not found. Using model-mapped current topic: %s', topic)
                else:
                    rospy.logwarn('Measured/mapped current topic not found. Using commanded current topic: %s', topic)
                return topic

        raise RuntimeError(
            'No usable current topic found. Checked: %s. '
            'Use --current-topic to set one explicitly.' % ', '.join(candidates)
        )

    def _tau_cb(self, msg):
        self.latest_tau = float(msg.data)
        self.latest_tau_t = rospy.Time.now().to_sec()

    def _i_cb(self, msg):
        self.latest_i = float(msg.data)
        self.latest_i_t = rospy.Time.now().to_sec()

    def _joint_cb(self, msg):
        try:
            idx = msg.name.index(self.joint_name)
        except ValueError:
            return
        if idx < len(msg.velocity):
            self.latest_qd = float(msg.velocity[idx])
            self.latest_qd_t = rospy.Time.now().to_sec()

    def _is_pair_fresh(self, now):
        if self.latest_tau is None or self.latest_i is None:
            return False
        if self.latest_tau_t is None or self.latest_i_t is None:
            return False
        if abs(self.latest_tau_t - self.latest_i_t) > self.max_pair_dt:
            return False
        if now - self.latest_tau_t > self.max_pair_dt:
            return False
        if now - self.latest_i_t > self.max_pair_dt:
            return False
        return True

    def _joint_is_quasi_static(self, now):
        if self.latest_qd is None or self.latest_qd_t is None:
            return False
        if now - self.latest_qd_t > self.max_pair_dt:
            return False
        return abs(self.latest_qd) <= self.max_abs_qd

    def run(self):
        start = rospy.Time.now().to_sec()
        end = start + self.duration
        rate = rospy.Rate(self.rate_hz)
        next_status = start + self.status_period

        rospy.loginfo('Calibration started for %.1f s', self.duration)

        while (not rospy.is_shutdown()) and (rospy.Time.now().to_sec() < end):
            now = rospy.Time.now().to_sec()

            if not self._is_pair_fresh(now):
                self.reject_not_fresh += 1
                rate.sleep()
                if now >= next_status:
                    self._print_status(now, start, end)
                    next_status = now + self.status_period
                continue
            if not self._joint_is_quasi_static(now):
                self.reject_not_static += 1
                rate.sleep()
                if now >= next_status:
                    self._print_status(now, start, end)
                    next_status = now + self.status_period
                continue
            if abs(self.latest_tau) < self.min_abs_tau:
                self.reject_tau_small += 1
                rate.sleep()
                if now >= next_status:
                    self._print_status(now, start, end)
                    next_status = now + self.status_period
                continue

            self.samples.append((now - start, self.latest_tau, self.latest_i, self.latest_qd))
            if now >= next_status:
                self._print_status(now, start, end)
                next_status = now + self.status_period
            rate.sleep()

        if len(self.samples) < self.min_samples:
            self._save_csv()
            if self.latest_tau is None:
                rospy.logerr(
                    'No tau samples received on %s/debug/tau_cmd_nm. '
                    'Start the controller node that publishes debug tau first.',
                    self.ns,
                )
            rospy.logerr('Not enough usable samples: %d < %d', len(self.samples), self.min_samples)
            return 2

        self._save_csv()
        self._estimate_and_print()
        return 0

    def _print_status(self, now, start, end):
        remain = max(0.0, end - now)
        rospy.loginfo(
            'calib status: samples=%d, reject[fresh=%d static=%d tau=%d], '
            'latest[tau=%.5f, i=%.2f, qd=%.4f], remain=%.1fs',
            len(self.samples),
            self.reject_not_fresh,
            self.reject_not_static,
            self.reject_tau_small,
            float('nan') if self.latest_tau is None else self.latest_tau,
            float('nan') if self.latest_i is None else self.latest_i,
            float('nan') if self.latest_qd is None else self.latest_qd,
            remain,
        )

    def _save_csv(self):
        folder = os.path.dirname(self.csv_path)
        if folder and not os.path.isdir(folder):
            os.makedirs(folder)

        with open(self.csv_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['t', 'tau_cmd_nm', 'current_topic_value', 'joint_qd'])
            for row in self.samples:
                w.writerow(row)

        rospy.loginfo('Saved %d samples: %s', len(self.samples), self.csv_path)

    def _estimate_and_print(self):
        arr = np.array(self.samples, dtype=float)
        x = arr[:, 1]  # tau
        y = arr[:, 2]  # measured current raw

        # Through-origin fit: y = a*x
        denom = float(np.dot(x, x))
        a0 = float(np.dot(x, y) / denom) if denom > 1e-12 else float('nan')

        # Affine fit: y = a*x + b
        A = np.column_stack([x, np.ones_like(x)])
        coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        a = float(coef[0])
        b = float(coef[1])

        y_pred = a * x + b
        ss_res = float(np.sum((y - y_pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else float('nan')

        command_sign = 1.0 if a0 >= 0.0 else -1.0
        torque_to_current_abs = abs(a0)

        rospy.loginfo('--- Calibration result ---')
        rospy.loginfo('samples=%d', len(self.samples))
        rospy.loginfo('fit through-origin: present_current_raw = a0 * tau, a0=%.6f raw/Nm', a0)
        rospy.loginfo('fit affine: present_current_raw = a * tau + b, a=%.6f raw/Nm, b=%.6f raw', a, b)
        rospy.loginfo('affine R2=%.5f', r2)
        rospy.loginfo('recommended --torque-to-current %.6f', torque_to_current_abs)
        rospy.loginfo('recommended --command-sign %.1f', command_sign)
        rospy.loginfo('note: keep tuning --current-bias-raw separately for gravity hold')


def build_parser():
    p = argparse.ArgumentParser(description='Estimate torque_to_current from real robot data in ~5 minutes')
    p.add_argument('--ns', default='/niryo_robot_paper_adaptive_pid_controller', help='controller namespace')
    p.add_argument('--joint', default='joint_5', help='joint name for quasi-static filtering')
    p.add_argument('--duration', type=float, default=300.0, help='recording duration (s), 300=5min')
    p.add_argument('--rate', type=float, default=100.0, help='sampling loop rate (Hz)')
    p.add_argument('--max-pair-dt', type=float, default=0.05, help='max timestamp mismatch between tau and current')
    p.add_argument('--min-abs-tau', type=float, default=0.01, help='discard near-zero torque samples (Nm)')
    p.add_argument('--max-abs-qd', type=float, default=0.08, help='quasi-static filter on |joint velocity| (rad/s)')
    p.add_argument('--min-samples', type=int, default=300, help='minimum usable samples')
    p.add_argument('--csv', default='/tmp/torque_to_current_calibration.csv', help='output CSV path')
    p.add_argument('--status-period', type=float, default=5.0, help='seconds between progress logs')
    p.add_argument('--current-topic', default='auto',
                   help='current topic path or auto (auto tries present_current_raw, then debug/current_from_tau_raw, then debug/current_cmd_raw)')
    return p


def main():
    rospy.init_node('calibrate_torque_to_current')
    args = build_parser().parse_args(rospy.myargv()[1:])
    node = TorqueToCurrentCalibrator(args)
    code = node.run()
    raise SystemExit(code)


if __name__ == '__main__':
    main()
