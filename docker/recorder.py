#!/usr/bin/env python3
"""Records one trial from the ROS side and decides when it is over (never touches the controller).

usage: recorder.py OUT_DIR GOAL_X GOAL_Y
Writes odom.csv, cmd.csv, subgoal.csv, rates.json. Ends when the robot has stayed 15 s (simulated) in the goal
circle, has stayed 20 s inside a 0.5 m circle away from the goal, 120 s are over, or the controller has ended.
"""
import json
import math
import os
import sys
import time

import rospy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from rospy.msg import AnyMsg

GOAL_RADIUS = 0.35   # upstream minimumDistance
STUCK_RADIUS, STUCK_TIME, MAX_TIME, AFTER_GOAL = 0.5, 20.0, 120.0, 15.0


class Recorder:
    def __init__(self, out, goal):
        self.goal = goal
        self.t0 = self.wall0 = self.goal_t = self.anchor = None
        self.pose = None
        self.last_cmd_wall = None
        self.counts = {"costmap": 0, "lidar": 0, "cmd": 0, "subgoal": 0}
        self.files = {n: open(os.path.join(out, n + ".csv"), "w") for n in ("odom", "cmd", "subgoal")}
        self.files["odom"].write("t,x,y,yaw\n")
        self.files["cmd"].write("t,wall,v,w\n")
        self.files["subgoal"].write("t,x,y\n")
        self.subscribers = [
            rospy.Subscriber("/ground_truth/odom", Odometry, self.on_odom, queue_size=50),
            rospy.Subscriber("/mppi/cmd_vel", Twist, self.on_cmd, queue_size=50),
            rospy.Subscriber("/gp_subgoal", PoseStamped, self.on_subgoal, queue_size=50),
            rospy.Subscriber("/move_base/local_costmap/costmap", AnyMsg, self.count, "costmap", queue_size=5),
            rospy.Subscriber("/mid/points", AnyMsg, self.count, "lidar", queue_size=5),
        ]

    def count(self, _msg, name):
        if self.t0 is not None:
            self.counts[name] += 1

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        t = msg.header.stamp.to_sec()
        self.pose = (t, p.x, p.y)
        self.files["odom"].write("%.4f,%.5f,%.5f,%.5f\n" % (t, p.x, p.y, yaw))

    def on_cmd(self, msg):
        t, wall = rospy.get_time(), time.time()
        if self.t0 is None:
            self.t0, self.wall0 = t, wall
        self.last_cmd_wall = wall
        self.count(msg, "cmd")
        self.files["cmd"].write("%.4f,%.4f,%.5f,%.5f\n" % (t, wall, msg.linear.x, msg.angular.z))

    def on_subgoal(self, msg):
        self.count(msg, "subgoal")
        self.files["subgoal"].write("%.4f,%.4f,%.4f\n" % (rospy.get_time(), msg.pose.position.x, msg.pose.position.y))

    def finished(self):
        if self.t0 is None or self.pose is None:
            return None
        t, x, y = self.pose
        dist = math.hypot(x - self.goal[0], y - self.goal[1])
        if self.goal_t is None and dist <= GOAL_RADIUS:
            self.goal_t = t
        if self.goal_t is not None and t - self.goal_t > AFTER_GOAL:
            return "goal"
        if time.time() - self.last_cmd_wall > 10.0:
            return "controller ended"
        if self.anchor is None or math.hypot(x - self.anchor[1], y - self.anchor[2]) > STUCK_RADIUS:
            self.anchor = (t, x, y)
        if self.goal_t is None and t - self.anchor[0] > STUCK_TIME:
            return "stuck"
        if t - self.t0 > MAX_TIME:
            return "time limit"
        return None


def main():
    out, goal = sys.argv[1], (float(sys.argv[2]), float(sys.argv[3]))
    rospy.init_node("trial_recorder", disable_signals=True)
    rec = Recorder(out, goal)
    begin, reason = time.time(), None
    while reason is None:
        time.sleep(0.25)
        reason = rec.finished()
        if rec.t0 is None and time.time() - begin > 90:
            reason = "no command"
        if time.time() - begin > 1800:
            reason = "wall limit"
    info = {"end": reason, "t0": rec.t0, "goal_t": rec.goal_t}
    if rec.t0 is not None:
        sim, wall = rec.pose[0] - rec.t0, time.time() - rec.wall0
        info.update(sim_s=sim, wall_s=wall, real_time_factor=sim / wall)
        info.update({k + "_hz_sim": v / max(sim, 1e-3) for k, v in rec.counts.items()})
    for subscriber in rec.subscribers:
        subscriber.unregister()
    time.sleep(0.5)
    for handle in rec.files.values():
        handle.close()
    with open(os.path.join(out, "rates.json"), "w") as handle:
        json.dump(info, handle, indent=1)
    print("[recorder]", json.dumps(info))


if __name__ == "__main__":
    main()
