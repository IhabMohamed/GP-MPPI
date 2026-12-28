#!/usr/bin/env python3
"""Runs trials of MPPI, log-MPPI and GP-MPPI (sm = sample mode, rm = recovery mode) in headless Gazebo.

Every trial restarts Gazebo and all nodes. Results: $OUT_DIR/<mission>/<method>/<trial>/. A trial that already has
a rates.json is skipped, so an interrupted series can be continued.
"""
import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import tempfile
import time

LAUNCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "launch")
# paper, section IV-B: world, start (x, y, deg), goal (x, y, deg)
MISSIONS = {
    "forest": ("forest1", (-5, -8, 0), (20, 20, 45)),
    "mu1": ("maze1", (-5, -8, 60), (4, 4, 45)),
    "mu2": ("maze1", (-6, 8, 0), (8, -8, 170)),
}
# upstream README: normal_dist, gp_mppi, recovery_mode
METHODS = {
    "mppi": ("true", "false", "false"),
    "logmppi": ("false", "false", "false"),
    "sm": ("true", "true", "false"),
    "rm": ("true", "true", "true"),
}


def gpu_state():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
                         stdout=subprocess.PIPE, check=True, universal_newlines=True).stdout
    return [int(v) for v in out.strip().splitlines()[0].split(",")]


def wait_for_gpu(limit_mib, limit_s=7200):
    """For a shared GPU: start only when others use less than the limit, and with the card below 75 C."""
    begin = time.time()
    while True:
        used, temp = gpu_state()
        if used < limit_mib and temp < 75:
            return used, temp
        if time.time() - begin > limit_s:
            raise SystemExit("[run] GPU still busy after %d s (%d MiB, %d C)" % (limit_s, used, temp))
        time.sleep(3)


def stop(proc, wait=40):
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(wait)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def ready(topic, wait):
    """Waits for the first message on a topic (rostopic gives up at once while there is no master)."""
    end = time.time() + wait
    while time.time() < end:
        cmd = ["timeout", "20", "rostopic", "echo", "-n", "1", "--noarr", topic]
        if subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
            return True
        time.sleep(1)
    return False


def trial(mission, method, out, speed, before):
    world, start, goal = MISSIONS[mission]
    normal, gp_on, recovery = METHODS[method]
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "controller"))
    env = dict(os.environ, GZ_LOG_DIR=out, GZ_SPEED=str(speed), ROS_LOG_DIR=os.path.join(out, "roslog"))
    goal_yaw = math.radians(goal[2])
    sim_log = open(os.path.join(out, "sim.log"), "w")
    ctl_log = open(os.path.join(out, "control.log"), "w")
    sim = subprocess.Popen(
        ["roslaunch", os.path.join(LAUNCH, "sim.launch"), "env_name:=" + world, "x:=%g" % start[0],
         "y:=%g" % start[1], "yaw:=%.5f" % math.radians(start[2]), "goal_x:=%g" % goal[0], "goal_y:=%g" % goal[1],
         "goal_yaw:=%.5f" % goal_yaw, "gp:=" + gp_on], env=env, stdout=sim_log, stderr=subprocess.STDOUT)
    control = None
    try:
        if not ready("/move_base/local_costmap/costmap", 180):
            print("[run] no costmap", flush=True)
            return
        if gp_on == "true" and not ready("/gp_subgoal", 120):
            print("[run] no GP subgoal", flush=True)
            return
        time.sleep(3)
        here = os.path.dirname(LAUNCH)
        recorder = subprocess.Popen(["python3", os.path.join(here, "recorder.py"), out, str(goal[0]), str(goal[1])],
                                    env=env)
        time.sleep(2)
        control = subprocess.Popen(
            ["roslaunch", "--wait", os.path.join(LAUNCH, "control.launch"),
             "final_goal:=[%g, %g, %.5f]" % (goal[0], goal[1], goal_yaw), "normal_dist:=" + normal,
             "gp_mppi:=" + gp_on, "recovery_mode:=" + recovery, "results:=" + os.path.join(out, "controller")],
            env=env, stdout=ctl_log, stderr=subprocess.STDOUT)
        peak = [0, 0]
        while recorder.poll() is None:
            time.sleep(5)
            state = gpu_state()
            peak = [max(a, b) for a, b in zip(peak, state)]
            if state[1] >= 80:
                print("[run] GPU at %d C: trial stopped" % state[1], flush=True)
                recorder.kill()
        print("[run] GPU peak: %d MiB, %d C" % tuple(peak), flush=True)
        with open(os.path.join(out, "gpu.json"), "w") as handle:  # total use of the card, all processes
            json.dump({"before_mib": before[0], "peak_mib": peak[0], "peak_c": peak[1]}, handle)
    finally:
        if control is not None:
            stop(control)
        stop(sim)
        # Gazebo sometimes outlives roslaunch; this is the private process space of the container
        subprocess.run(["pkill", "-9", "-x", "gzserver"], check=False)
        sim_log.close()
        ctl_log.close()
        shutil.rmtree(os.path.join(out, "roslog"), ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--missions", nargs="+", default=list(MISSIONS), choices=list(MISSIONS))
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--first", type=int, default=0, help="number of the first trial")
    parser.add_argument("--minutes", type=float, default=1e9, help="start no new trial after this time")
    parser.add_argument("--gpu-limit", type=int, default=1000000,
                        help="on a shared GPU: start a trial only below this memory use [MiB]")
    args = parser.parse_args()
    root = os.environ.get("OUT_DIR") or tempfile.mkdtemp()
    speed = float(os.environ.get("SPEED", "0.5"))
    begin = time.time()
    for number in range(args.first, args.first + args.trials):
        for mission in args.missions:
            for method in args.methods:
                out = os.path.join(root, mission, method, "%02d" % number)
                if os.path.exists(os.path.join(out, "rates.json")):
                    continue
                if time.time() - begin > args.minutes * 60:
                    print("[run] time budget used", flush=True)
                    return
                used, temp = wait_for_gpu(args.gpu_limit)
                print("[run] %s %s %02d (GPU before: %d MiB, %d C)" % (mission, method, number, used, temp), flush=True)
                trial(mission, method, out, speed, (used, temp))
    print("[run] results in", root)


if __name__ == "__main__":
    main()
