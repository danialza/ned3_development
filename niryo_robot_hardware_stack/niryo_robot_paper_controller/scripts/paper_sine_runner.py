#!/usr/bin/env python3
import math
import argparse
import rospy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray


class PaperSineRunner:
    def __init__(self, args):
        self.joint_name = args.joint
        self.ns = args.ns
        self.rate_hz = args.rate
        self.amp_deg = args.amp_deg
        self.freq_hz = args.freq_hz

        # Paper parameters (defaults from paper simulation)
        self.kappa0 = args.kappa0
        self.kd = args.kd
        self.alpha = args.alpha
        self.gamma = args.gamma
        self.rho = args.rho
        self.use_blf = args.use_blf
        self.kb = args.kb
        self.c_bound = args.c_bound

        # RBF parameters
        self.rbf_nodes = args.rbf_nodes
        self.rbf_width = args.rbf_width
        self.centers = self._build_centers()

        # Runtime state
        self.e_int = 0.0
        self.prev_theta = 0.0
        self.w_hat = [0.0] * self.rbf_nodes
        self.last_time = None
        self.latest_q = None
        self.latest_qd = None

        # Publishers
        self.pid_pub = rospy.Publisher(self.ns + "/pid_cmd", Float64MultiArray, queue_size=1)
        self.torque_pub = rospy.Publisher(self.ns + "/torque_cmd", Float64, queue_size=1)
        self.des_pub = rospy.Publisher(self.ns + "/desired_joint_states", JointState, queue_size=1)

        # Subscriber
        rospy.Subscriber("/joint_states", JointState, self._joint_state_cb, queue_size=1)

    def _build_centers(self):
        if self.rbf_nodes <= 1:
            return [[0.0] * 6]
        centers = []
        min_c = -2.5
        max_c = 2.5
        for i in range(self.rbf_nodes):
            c = min_c + (max_c - min_c) * float(i) / float(self.rbf_nodes - 1)
            centers.append([c] * 6)
        return centers

    def _rbf(self, z):
        h = []
        denom = 2.0 * self.rbf_width * self.rbf_width
        for c in self.centers:
            dist_sq = 0.0
            for i in range(min(len(z), len(c))):
                d = z[i] - c[i]
                dist_sq += d * d
            h.append(math.exp(-dist_sq / denom))
        return h

    def _joint_state_cb(self, msg):
        try:
            idx = msg.name.index(self.joint_name)
        except ValueError:
            return
        if idx < len(msg.position):
            self.latest_q = msg.position[idx]
        if idx < len(msg.velocity):
            self.latest_qd = msg.velocity[idx]

    def run(self):
        rate = rospy.Rate(self.rate_hz)
        amp = math.radians(self.amp_deg)
        omega = 2.0 * math.pi * self.freq_hz

        while not rospy.is_shutdown():
            now = rospy.Time.now()
            if self.last_time is None:
                self.last_time = now
                rate.sleep()
                continue

            dt = (now - self.last_time).to_sec()
            if dt <= 0.0:
                rate.sleep()
                continue

            t = now.to_sec()

            # Desired trajectory (sine)
            q_des = amp * math.sin(omega * t)
            qd_des = amp * omega * math.cos(omega * t)
            qdd_des = -amp * omega * omega * math.sin(omega * t)

            # Publish desired joint state for logging/visualization
            js = JointState()
            js.header.stamp = now
            js.name = [self.joint_name]
            js.position = [q_des]
            js.velocity = [qd_des]
            js.effort = [qdd_des]
            self.des_pub.publish(js)

            if self.latest_q is None or self.latest_qd is None:
                self.last_time = now
                rate.sleep()
                continue

            q = self.latest_q
            qd = self.latest_qd

            # Errors
            e = q_des - q
            e_dot = qd_des - qd
            self.e_int += e * dt

            # Generalized error (paper)
            theta = (2.0 * self.kappa0 * e) + (self.kappa0 * self.kappa0 * self.e_int) + e_dot
            theta_dot = (theta - self.prev_theta) / dt
            self.prev_theta = theta

            # RBF + adaptive gain
            z = [e, e_dot, q, theta, qdd_des, theta_dot]
            h = self._rbf(z)

            theta_sq = theta * theta
            for i in range(self.rbf_nodes):
                w_dot = (self.gamma * self.alpha * theta_sq * h[i]) - (self.rho * self.w_hat[i])
                self.w_hat[i] += w_dot * dt

            kappa_d = self.alpha * sum(self.w_hat[i] * h[i] for i in range(self.rbf_nodes))

            kd_total = self.kd + kappa_d
            if self.use_blf:
                denom = (self.c_bound * self.c_bound) - (theta * theta)
                if denom > 1e-6:
                    kd_total += self.kb / denom
                else:
                    kd_total += self.kb / 1e-6

            # Control torque
            tau = kd_total * theta

            # Compute paper PID gains (for reference / motor PID)
            kp = 2.0 * self.kappa0 * self.kd
            ki = (self.kappa0 * self.kappa0) * self.kd
            kP = 2.0 * self.kappa0 * kappa_d
            kI = (self.kappa0 * self.kappa0) * kappa_d
            pos_p = kp + kP
            pos_i = ki + kI
            pos_d = self.kd + kappa_d

            # Publish PID and torque
            pid_msg = Float64MultiArray(data=[pos_p, pos_i, pos_d, 0.0, 0.0, 0.0, 0.0])
            self.pid_pub.publish(pid_msg)
            self.torque_pub.publish(Float64(tau))

            self.last_time = now
            rate.sleep()


def main():
    parser = argparse.ArgumentParser(description="Run paper controller on sinusoidal joint position")
    parser.add_argument("--ns", default="/niryo_robot_paper_adaptive_pid_controller", help="controller namespace")
    parser.add_argument("--joint", default="joint_5", help="joint name")
    parser.add_argument("--amp-deg", type=float, default=10.0, help="sin amplitude in degrees")
    parser.add_argument("--freq-hz", type=float, default=0.1, help="sin frequency in Hz")
    parser.add_argument("--rate", type=float, default=50.0, help="control loop rate")

    # Paper defaults
    parser.add_argument("--kappa0", type=float, default=1.0)
    parser.add_argument("--kd", type=float, default=10.0)
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--gamma", type=float, default=100.0)
    parser.add_argument("--rho", type=float, default=0.05)

    parser.add_argument("--use-blf", action="store_true")
    parser.add_argument("--kb", type=float, default=1.0)
    parser.add_argument("--c-bound", type=float, default=1.0)

    parser.add_argument("--rbf-nodes", type=int, default=10)
    parser.add_argument("--rbf-width", type=float, default=10.0)

    args = parser.parse_args()

    rospy.init_node("paper_sine_runner", anonymous=True)
    runner = PaperSineRunner(args)
    runner.run()


if __name__ == "__main__":
    main()
