#!/usr/bin/env python3
import argparse
import rospy
from std_msgs.msg import Float64, Float64MultiArray


def publish_pid(pub, values):
    msg = Float64MultiArray(data=values)
    pub.publish(msg)


def publish_torque(pub, value):
    msg = Float64(data=value)
    pub.publish(msg)


def main():
    parser = argparse.ArgumentParser(description="Send torque and PID commands to paper controller")
    parser.add_argument("--ns", default="/niryo_robot_paper_adaptive_pid_controller", help="controller namespace")

    parser.add_argument("--torque", type=float, help="torque command (Nm) or current if controller set torque_cmd_is_current=true")
    parser.add_argument("--pid", nargs=7, type=float, metavar=("P","I","D","VP","VI","FF1","FF2"),
                        help="PID gains for motor [pos_p pos_i pos_d vel_p vel_i ff1 ff2]")

    parser.add_argument("--rate", type=float, default=10.0, help="publish rate (Hz) if --loop is set")
    parser.add_argument("--loop", action="store_true", help="publish continuously")

    args = parser.parse_args()

    rospy.init_node("paper_controller_cli", anonymous=True)

    pid_pub = rospy.Publisher(args.ns + "/pid_cmd", Float64MultiArray, queue_size=1)
    torque_pub = rospy.Publisher(args.ns + "/torque_cmd", Float64, queue_size=1)

    rate = rospy.Rate(args.rate)

    def publish_once():
        if args.pid is not None:
            publish_pid(pid_pub, args.pid)
        if args.torque is not None:
            publish_torque(torque_pub, args.torque)

    if args.loop:
        while not rospy.is_shutdown():
            publish_once()
            rate.sleep()
    else:
        # publish a few times to ensure delivery
        for _ in range(3):
            publish_once()
            rate.sleep()


if __name__ == "__main__":
    main()
