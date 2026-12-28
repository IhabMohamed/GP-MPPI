#!/usr/bin/env python3
"""Scores the trials of run_trials.py from the poses and contacts logged by the Gazebo plugin.

usage: evaluate.py RESULTS_DIR [--demo]

Success = the robot centre comes within 0.35 m of the goal (upstream minimumDistance) before the end of the trial,
with no contact on the way. Contacts: maze = physics contacts of the jackal with anything but the ground;
forest = overlap of the robot rectangle with a tree cross-section (the trees of forest1.world have
max_contacts 0, so the physics engine never reports them).

A trial is valid if the controller kept >= 27 Hz of its 30 Hz (simulated time) with at most 1 % of the command
intervals above 0.10 s; the table counts valid trials only, invalid ones are listed.
"""
import argparse
import csv
import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
from shapely import affinity
from shapely.geometry import MultiPoint, Polygon
from shapely.strtree import STRtree

GOALS = {"forest": (20, 20), "mu1": (4, 4), "mu2": (8, -8)}
GOAL_RADIUS = 0.35
HALF_LENGTH, HALF_WIDTH = 0.229, 0.208  # wheelbase 0.262 + wheel radius 2 x 0.098; track 0.376 + wheel width 0.04
METHODS = ["mppi", "logmppi", "sm", "rm"]
PAPER = {  # Table I: trapped of 10, distance, speed, GP assistance
    "forest": {"mppi": (6, 38.60, 1.29, None), "logmppi": (2, 38.62, 1.18, None), "sm": (0, 40.19, 1.29, None),
               "rm": (0, 39.16, 1.30, 11.04)},
    "mu1": {"mppi": (10, 3.58, None, None), "logmppi": (10, 3.59, None, None), "sm": (0, 34.48, None, None),
            "rm": (0, 32.74, None, 46.82)},
    "mu2": {"mppi": (10, 8.82, None, None), "logmppi": (10, 8.86, None, None), "sm": (0, 38.92, None, None),
            "rm": (0, 41.74, None, 45.88)},
}
GAZEBO = "/catkin_ws/src/jackal_gazebo"


def table(path):
    with open(path) as handle:
        rows = list(csv.reader(handle))
    width = len(rows[0])
    return rows[0], [r for r in rows[1:] if len(r) == width]


def numbers(path):
    names, rows = table(path)
    data = np.array(rows, dtype=float).reshape(-1, len(names))
    return {n: data[:, i] for i, n in enumerate(names)}


def tree_sections():
    """Outlines of the six tree meshes at heights of 5 to 30 cm (robot height), in metres at scale 1."""
    import trimesh
    outlines = {}
    folder = os.path.join(GAZEBO, "models_low_res")
    for name in sorted(os.listdir(folder)):
        scene = trimesh.load(os.path.join(folder, name), force="scene")
        parts = {}
        for z in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
            for mesh in scene.dump():
                vertices = mesh.vertices * 0.0254  # <unit name="inch">
                mesh = trimesh.Trimesh(vertices, mesh.faces, process=False)
                lines = trimesh.intersections.mesh_plane(mesh, [0, 0, 1], [0, 0, z])
                if len(lines):  # one trunk or branch per mesh: its cut is convex
                    parts.setdefault(z, []).append(MultiPoint(lines.reshape(-1, 3)[:, :2]).convex_hull)
        outlines[name] = parts
    return outlines


def forest():
    outlines = tree_sections()
    trees = []
    world = ET.parse(os.path.join(GAZEBO, "worlds", "forest1.world"))
    for link in world.iter("link"):
        mesh = link.find("collision/geometry/mesh")
        if mesh is None:
            continue
        pose = [float(v) for v in link.find("pose").text.split()]
        scale = float(mesh.find("scale").text.split()[0])
        name = os.path.basename(mesh.find("uri").text.strip())
        for z, shapes in outlines[name].items():
            if z * scale > 0.30:
                continue
            for shape in shapes:
                shape = affinity.scale(shape, scale, scale, origin=(0, 0))
                shape = affinity.rotate(shape, pose[5], origin=(0, 0), use_radians=True)
                trees.append(affinity.translate(shape, pose[0], pose[1]))
    return trees


def robot(x, y, yaw):
    box = Polygon([(HALF_LENGTH, HALF_WIDTH), (HALF_LENGTH, -HALF_WIDTH), (-HALF_LENGTH, -HALF_WIDTH),
                   (-HALF_LENGTH, HALF_WIDTH)])
    return affinity.translate(affinity.rotate(box, yaw, origin=(0, 0), use_radians=True), x, y)


def tree_contacts(pose, trees):
    index = STRtree(trees)
    hits, clearance = [], 9.0
    for t, x, y, yaw in pose[::2]:
        box = robot(x, y, yaw)
        near = [s for s in index.query(box.buffer(1.0))]
        gap = min([box.distance(s) for s in near] or [9.0])
        clearance = min(clearance, gap)
        if gap <= 0:
            hits.append(t)
    return hits, clearance


def score(folder, mission, trees):
    with open(os.path.join(folder, "rates.json")) as handle:
        rates = json.load(handle)
    if rates["t0"] is None:
        return {"outcome": "invalid", "end": rates["end"]}
    log = numbers(os.path.join(folder, "pose.csv"))
    t_end = rates["t0"] + rates["sim_s"]
    keep = (log["sim_t"] >= rates["t0"]) & (log["sim_t"] <= t_end)
    t, x, y = log["sim_t"][keep], log["x"][keep], log["y"][keep]
    pose = np.column_stack((t, x, y, log["yaw"][keep]))
    gx, gy = GOALS[mission]
    dist = np.hypot(x - gx, y - gy)
    reached = np.flatnonzero(dist <= GOAL_RADIUS)
    if len(reached):
        last = reached[0]
    else:  # up to the first moment within 0.1 m of the place where the robot stays in the last 10 s
        end = t >= t[-1] - 10.0
        rest = (float(np.median(x[end])), float(np.median(y[end])))
        still = np.hypot(np.ptp(x[end]), np.ptp(y[end])) < 1.0
        last = int(np.argmax(np.hypot(x - rest[0], y - rest[1]) < 0.1)) if still else len(t) - 1
    path = float(np.sum(np.hypot(np.diff(x[:last + 1]), np.diff(y[:last + 1]))))
    seconds = float(t[last] - t[0])

    if mission == "forest":
        hits, clearance = tree_contacts(pose[:last + 1], trees)
    else:
        clearance = None
        rows = table(os.path.join(folder, "contacts.csv"))[1]
        hits = [float(r[0]) for r in rows if rates["t0"] <= float(r[0]) <= t[last]]
    cmd = numbers(os.path.join(folder, "cmd.csv"))
    until = (cmd["t"] >= t[0]) & (cmd["t"] <= t[last])
    speed = np.abs(cmd["v"][until])
    moving = speed[speed >= 0.08]  # as in upstream test_summary()

    steps = np.diff(cmd["t"])  # control periods in simulated time, first to last command
    rate, late = float(len(steps) / np.sum(steps)), 100.0 * float(np.mean(steps > 0.10))
    valid = rate >= 27.0 and late <= 1.0 and rates["end"] != "wall limit"
    solve = None

    assist = assist_all = None  # share of control steps with the GP subgoal: until the goal circle, whole run
    for sub in sorted(os.listdir(os.path.join(folder, "controller"))):
        file = os.path.join(folder, "controller", sub, "results.csv")
        if os.path.exists(file):
            data = numbers(file)
            count, solve = data["counter"], 1000.0 * float(np.mean(data["t_mppi"][20:]))
            if len(count):
                assist_all = 100.0 * float(np.mean(count))
                assist = 100.0 * float(np.mean(count[:max(1, int(np.sum(until)))]))
    if len(reached):
        outcome = "collision" if hits else "success"
    else:
        outcome = "trapped"
    return {"outcome": outcome, "end": rates["end"], "distance": path, "time": seconds,
            "speed_cmd": float(np.mean(moving)) if len(moving) else 0.0, "speed": path / max(seconds, 1e-3),
            "contacts": len(hits), "first_contact": hits[0] - rates["t0"] if hits else None, "clearance": clearance,
            "min_goal_dist": float(dist.min()), "stop": [round(float(x[last]), 2), round(float(y[last]), 2)],
            "assist": assist, "assist_whole_run": assist_all, "rtf": rates["real_time_factor"], "valid": valid, "cmd_hz": rate, "late_pct": late,
            "solve_ms": solve,
            "subgoal_hz": rates["subgoal_hz_sim"], "costmap_hz": rates["costmap_hz_sim"]}


def stat(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return "%.2f +- %.2f" % (np.mean(values), np.std(values)) if values else "-"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results")
    parser.add_argument("--demo", action="store_true", help="check of the two demo trials (mu1: mppi, sm)")
    args = parser.parse_args()
    trees, every = None, {}
    for mission in GOALS:
        for method in METHODS:
            base = os.path.join(args.results, mission, method)
            for number in sorted(os.listdir(base)) if os.path.isdir(base) else []:
                folder = os.path.join(base, number)
                if not os.path.exists(os.path.join(folder, "rates.json")):
                    continue
                if mission == "forest" and trees is None:
                    trees = forest()
                row = score(folder, mission, trees)
                every.setdefault(mission, {}).setdefault(method, []).append(row)
                shown = {k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()}
                print("%s %s %s %s" % (mission, method, number, json.dumps(shown)))
    print("\n%-7s %-8s %3s %4s %4s %4s | %-16s %-13s %-15s | paper: trapped/10, d, v, Agp" % (
        "mission", "method", "n", "ok", "trap", "coll", "distance [m]", "v_cmd [m/s]", "GP assist [%]"))
    for mission, methods in every.items():
        for method, rows in methods.items():
            rows = [r for r in rows if r.get("valid")]
            done = [r for r in rows if r["outcome"] == "success"]
            scored = done if method in ("sm", "rm") else rows  # GP-MPPI: successful trials; baselines: all
            count = {o: sum(r["outcome"] == o for r in rows) for o in ("success", "trapped", "collision")}
            print("%-7s %-8s %3d %4d %4d %4d | %-16s %-13s %-15s | %s" % (
                mission, method, len(rows), count["success"], count["trapped"], count["collision"],
                stat(scored, "distance"), stat(scored, "speed_cmd"), stat(scored, "assist") if method == "rm" else "-",
                PAPER[mission][method]))
    with open(os.path.join(args.results, "scores.json"), "w") as handle:
        json.dump(every, handle, indent=1)
    if args.demo:
        good = True
        for method, name, wanted in (("mppi", "MPPI is trapped", "trapped"),
                                     ("sm", "GP-MPPI (sample mode) reaches the goal without contact", "success")):
            rows = every.get("mu1", {}).get(method, [])
            passed = len(rows) > 0 and all(r["outcome"] == wanted for r in rows)
            good = good and passed
            seen = ["%s after %.1f m (paper %.1f m), control %.1f Hz" % (
                r["outcome"], r["distance"], PAPER["mu1"][method][1], r["cmd_hz"]) if "distance" in r else r["outcome"]
                for r in rows]
            print("[demo] %s: maze MU1, %s: %s" % ("PASS" if passed else "FAIL", name, "; ".join(seen) or "no trial"))
        print("[demo] The distances are shown, not judged.")
        print("[demo] RESULT: %s" % ("PASS" if good else "FAIL"))
        sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
