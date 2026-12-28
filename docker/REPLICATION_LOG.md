---
venue: IROS
year: 2023
repo: IhabMohamed__GP-MPPI
url: https://github.com/IhabMohamed/GP-MPPI
commit: 5f2970c
paper: "GP-Guided MPPI for Efficient Navigation in Complex Unknown Cluttered Environments"
languages: Python (CUDA kernels through PyCUDA), C++
ros: ROS 1 Noetic
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/ (launch/, gz_trial_logger/, run_trials.py, recorder.py, evaluate.py, run_demo.sh, entrypoint.sh)
base_image: nvidia/cuda:11.3.1-devel-ubuntu20.04
gpu_required: "yes"
data: "bundled (Gazebo worlds maze1 and forest1, one recorded run of the authors)"
demo: "one MPPI and one GP-MPPI trial of the maze mission MU1 in headless Gazebo, judged from the simulator's own poses and contacts"
run_command: "docker build -t osrr/ihabmohamed__gp-mppi:demo . && docker run --rm --gpus all --cpus=3 osrr/ihabmohamed__gp-mppi:demo"
result: partial
result_detail: "Table I with 5 trials per cell (paper 10), criterion FAIL on one cell. Central claim holds: in the maze MPPI and log-MPPI trapped in 20/20 trials (paper 40/40), GP-MPPI reached the goal in 19/20, 18 without contact (paper 100 %). Distances: MU1 33.7 m SM, 45.5 m RM (paper 34.5, 32.7; two RM robots drove the loop twice), MU2 41.0, 41.4 (38.9, 41.7), forest 40.3, 38.2 (40.2, 39.2) at 1.30 m/s (1.30). GP-MPPI forest 9/10; log-MPPI trapped 5/5 there (paper 2/10)"
fixes: "CUDA 11.3 base with ROS Noetic from packages.ros.org; Python packages pinned (numpy 1.21.6, TensorFlow CPU 2.8.4, GPflow 2.5.2 without its dependency on the full TensorFlow, PyCUDA 2022.2.2, Jinja2 3.1.2); gp_subgoal messages generated before oc_srfc_proj (missing add_dependencies); headless launch files with start pose and goal as arguments"
image_size: 10.2 GB
build_minutes: 15
work_minutes: 370
date: "2026-12-28"
---

## Summary

GP-MPPI is an MPPI local planner that receives subgoals from a sparse Gaussian process fitted online to the lidar scan, so that
the robot leaves dead ends without a global map. The released code ran without changes in headless Gazebo, and I repeated the
three missions of Table I with all four methods: 60 valid trials, 5 per cell (paper: 10), judged from the simulator's own poses
and contacts.

- **The central claim holds.** In the maze, MPPI and log-MPPI were trapped in 20 of 20 trials, at the paper's distances
  (3.5 and 8.8 m). GP-MPPI reached the goal in 19 of 20 trials, 18 of them without contact.
- **Distances and speeds are close** in five of the six GP-MPPI cells (within 6 % of the paper) and in all four baseline cells of the maze (within 0.12 m).
- **Not reproduced:** the paper's 100 % for GP-MPPI (here 27 of 30 over all missions); the MU1 distance in recovery mode (45.5 m against 32.7 m, because two
  of the five robots turned back at a corner and drove the loop twice); and log-MPPI in the forest (trapped in 5 of 5, paper 2 of 10).

The pass criterion, written before the first scored trial, asked for all distances within 15 %. One cell misses it, so the table is a **FAIL** and the result is `partial`.

## Repository

- `gp_subgoal`: C++ node that turns lidar and odometry into an occupancy surface, and the Python node with the sparse GP (GPflow, CPU).
- `mppi_control`: the controller (2528 rollouts of 6 s at 30 Hz) with its CUDA kernel, costmap settings, and **one recorded run of the authors** (MU1, recovery mode: 34.36 m, 40.0 % GP assistance).
- `jackal_ros`, `velodyne_simulator`: robot, worlds and a 500 x 16 ray lidar simulated on the CPU.
- Issue #4 (open, no answer): a user on Noetic in Docker could not start `gp_subgoal_sim.launch`. Issue #5 (closed, no written answer): other robots.

## Steps

1. Read the paper (arXiv 2307.04019; Table I also from the page image) and the installation notes of `log-MPPI_ros`.
2. Checked the authors' recorded run: recomputed from its `results.csv`, the distance (34.36 m) and the GP assistance (40.04 %) equal its summary; the mean speed does not
   (1.19 m/s with the formula in the code, 0.94 in the summary). In recovery mode the subgoal changed 1.17 times per second.
3. Build problems, all solved in the Dockerfile:
   - `gp_subgoal/PosePcl2.h: No such file or directory`: `oc_srfc_proj` has no `add_dependencies()` on the generated messages, so a parallel build can fail. The messages are built first.
   - GPflow pulls the full TensorFlow; pyOpenSSL and Jinja2 of Ubuntu 20.04 break with the newer packages that TensorFlow and PyCUDA bring. Versions pinned.
4. Headless launch files (`docker/launch/`): no gzclient, RViz or joystick; start pose and goal as arguments. Upstream they are commented lines in three files that must agree.
   The final heading of the GP node (`gl_yaw`, 0 in the file) is set to that of the mission.
5. A Gazebo plugin (`docker/gz_trial_logger/`) logs pose and contacts from the physics engine. The trees of `forest1.world` have `max_contacts` 0, so physics never reports
   them; there the evaluator tests the robot's rectangle (0.46 x 0.42 m) against the cross-sections of the 500 tree meshes.
6. **Criterion** (about 01:40, addition at 02:26 on 28 December, both before the first scored trial at 02:28; three development trials had been seen by the time of the addition):
   - success = within 0.35 m of the goal in 120 s, no contact before; trapped = stays 20 s inside a 0.5 m circle, or time over; n = 5;
   - **A** maze: GP-MPPI (each mode) succeeds in >= 80 % and each baseline is trapped in >= 80 % of the trials, in MU1 and in MU2;
   - **B** maze distances: GP-MPPI within 15 % of the paper in all four cells, baselines within 1.0 m;
   - **C** forest: GP-MPPI (each mode) succeeds in >= 80 %, distance and speed within 15 %. PASS = A and B and C.
7. **Validity rule** (02:48, after the first four scored trials, when trials began to share the GPU with other jobs): a trial is invalid if the control rate is below 27 Hz,
   if more than 1 % of the command intervals exceed 0.10 s (simulated time), or if it does not run to an end condition. It does not look at the outcome.
8. The scored series ran from 02:28 to 06:18.
   - **Invalid: 1 of 61** (MU1, recovery mode, trial 03). The controller crashed at the start: `'mppiControllerNode' object has no attribute 'desired_pose'`. It waits 2 s and then needs
     a subgoal that had not arrived yet. Repeated as trial 05, started on a free GPU.
   - One more trial (MU2, MPPI) was stopped during start-up to change the container's CPU limit, before any result; it was then run normally.

## Result

| Mission | Method | Success | Trapped | Contact | Distance [m] | Paper [m] | Speed [m/s] | Paper trapped (of 10) |
|---|---|---|---|---|---|---|---|---|
| MU1 | MPPI | 0/5 | 5 | 0 | 3.51 +- 0.10 | 3.58 | - | 10 |
| MU1 | log-MPPI | 0/5 | 5 | 0 | 3.49 +- 0.09 | 3.59 | - | 10 |
| MU1 | GP-MPPI, sample mode | 4/5 | 1 | 0 | 33.66 +- 1.77 | 34.48 | 1.10 | 0 |
| MU1 | GP-MPPI, recovery mode | 5/5 | 0 | 0 | **45.53 +- 15.88** | 32.74 | 1.22 | 0 |
| MU2 | MPPI | 0/5 | 5 | 0 | 8.82 +- 0.05 | 8.82 | - | 10 |
| MU2 | log-MPPI | 0/5 | 5 | 0 | 8.74 +- 0.04 | 8.86 | - | 10 |
| MU2 | GP-MPPI, sample mode | 4/5 | 0 | 1 | 40.99 +- 1.80 | 38.92 | 1.17 | 0 |
| MU2 | GP-MPPI, recovery mode | 5/5 | 0 | 0 | 41.35 +- 1.60 | 41.74 | 1.20 | 0 |
| Forest | MPPI | 1/5 | 4 | 0 | 30.76 +- 3.71 | 38.60 | 1.24 (paper 1.29) | 6 |
| Forest | log-MPPI | 0/5 | 5 | 0 | 29.15 +- 0.68 | 38.62 | 1.26 (1.18) | 2 |
| Forest | GP-MPPI, sample mode | 5/5 | 0 | 0 | 40.30 +- 0.47 | 40.19 | 1.30 (1.29) | 0 |
| Forest | GP-MPPI, recovery mode | 4/5 | 1 | 0 | 38.16 +- 0.04 | 39.16 | 1.31 (1.30) | 0 |

GP-MPPI rows: mean over the successful trials. Baseline rows: all trials, up to the point where the robot stays. Speed is the mean commanded speed as in the upstream code; the paper gives it only for the forest.

**Criterion: A PASS** (the sample mode exactly at the 80 % limit in both missions), **B FAIL** (MU1 recovery mode +39 %; the other cells -2.4 %, +5.3 %, -0.9 %), **C PASS** (recovery mode at the 80 % limit). Overall **FAIL**.

- **GP assistance** (share of control steps that follow the subgoal, until the goal; defined so after the first scored trials, not judged): MU1 58.8 % (paper 46.8), MU2 45.1 % (45.9), forest 7.5 % (11.0). Over the whole run, with the
  waiting time at the goal, it is 52.2, 41.9 and 7.4 %.
- **The two long MU1 runs** (66.2 and 63.7 m; the other three 32.0 to 32.9 m, median 32.9): at the corner near (7.6, 8.9) the goal is behind the wall. The robot hesitated there, the GP
  then proposed a subgoal behind it (for example (7.5, 4.0)), and the robot drove back and round once more.
- **The three GP-MPPI failures:** MU1 sample mode crept for 20 s beside the wall at (1.0, -7.4) with subgoals behind that wall; forest recovery mode stuck at (9.4, 5.9);
  MU2 sample mode reached the goal but one wheel touched a wall end once (0.02 mm deep). A visual check, as the paper may have used, would probably not notice that contact.
- **Baselines in the forest:** all five log-MPPI trials and three of the four trapped MPPI trials ended near (14.9, 13.3) or (13.6, 12.8). Three trapped trials also overlapped a tree, just before the end point.

**Rates (all 60 valid trials):** 30.0 Hz control in simulated time (30.01 to 30.04), no interval above 0.10 s, costmap 30.0 Hz. The mean solve time per trial was 10 to 47 ms of real time.
The simulation ran at 0.28 to 0.43 of real time in the maze (limit set to 0.5) and 0.11 to 0.19 in the forest, where the lidar rays against 500 tree meshes are the bottleneck. All nodes pace themselves on the simulated clock.

**Shared GPU:** the four MU1 trials 00, MU2 sample mode 02 and the repeated trial started with less than 600 MiB of the card in use by others; two of them (MU1 sample mode 00 and log-MPPI 00) kept the card to themselves throughout.
**All other 54 trials started while other jobs held 0.8 to 9.6 GiB.** The first four trials had 3 CPUs, the rest 2.

### Findings for the authors

- `gp_subgoal/CMakeLists.txt`: `add_dependencies(oc_srfc_proj ${PROJECT_NAME}_generate_messages_cpp)` is missing.
- `mppi_control_node.py:364`: with `gp_mppi:=true` the node should wait for the first `gp_subgoal` message (crash in 1 of 31 scored GP-MPPI trials).
- The subgoal rate in the maze is about 1 Hz (0.8 to 1.4), not the 10 Hz of `proj_lfrq`. `oc_srfc_proj` uses an exact `TimeSynchronizer`, and the stamps of the 60 Hz odometry (17 ms steps) and the 20 Hz lidar
  (50 ms) coincide only about every 0.85 s. The authors' recorded run shows the same rate, so this is also how it ran for them. In the forest world (10 ms steps) it is 6 Hz. Would a faster rate avoid the detours in MU1? Not tested.

### Demo (default command, final image, not part of the scored series)

```
mu1 mppi 00 {"outcome": "trapped", "distance": 3.44, ...}
mu1 sm 00 {"outcome": "success", "distance": 66.56, "contacts": 0, ...}
[demo] RESULT: PASS (maze MU1: GP-MPPI reaches the goal without contact, MPPI is trapped)
```

This sample-mode robot travelled 66.6 m, about as far as the two long recovery-mode runs. So the detour is not specific to the recovery mode, and the 33.7 m of the scored
sample-mode trials may be a favourable draw. The demo checks the claim, not the paper's numbers, and by chance it can fail (3 of the 30 scored GP-MPPI trials did).

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/IhabMohamed__GP-MPPI.git
cd IhabMohamed__GP-MPPI
docker build -t osrr/ihabmohamed__gp-mppi:demo .
docker run --rm --gpus all --cpus=3 osrr/ihabmohamed__gp-mppi:demo          # demo, 6 to 8 minutes

mkdir -p <out> && chmod 777 <out>                                           # whole table, about 4 hours
docker run --rm --gpus all --cpus=3 -v <out>:/out -e OUT_DIR=/out osrr/ihabmohamed__gp-mppi:demo \
    python3 /demo/run_trials.py --missions mu1 mu2 forest --methods mppi logmppi sm rm --trials 5
docker run --rm -v <out>:/out osrr/ihabmohamed__gp-mppi:demo python3 /demo/evaluate.py /out
```

An NVIDIA GPU is required (the rollouts are a CUDA kernel); the controller itself uses about 280 MiB.

## Limitations / notes

- 5 trials per cell instead of 10: with 4 of 5 successes, the true rate could be anywhere from 28 % to 99 % (95 % interval), so the trials neither confirm nor exclude the paper's 100 %.
- Slower than real time. The controller sees its nominal 30 Hz, but computing delays count less in simulated time than they did for the authors.
- All methods used the released lidar setting (500 samples, 20 Hz, 5 m). A comment in `VLP-16.urdf.xacro` lists another one for MPPI and log-MPPI (1875 samples, 50 Hz, 7 m). Does it explain why
  log-MPPI was trapped more often in the forest than in the paper? Not tested: on the CPU it would be about nine times slower.
- The trapped rule (20 s inside a 0.5 m circle) may stop a robot that would still have escaped: one successful MU1 trial crept for about 12 s before it went on.
- The first scoring code measured the baselines' distance up to the last entry into the 0.5 m circle; after one development trial (2.97 m, then 3.49 m) it was
  changed to the final position, before the scored trials.
- The real-robot experiment (Table II) was not attempted.

## Test of this branch

All with the image of this branch or, for the changes, with changed copies of single files mounted into it; nothing of this is applied in the image.
2 CPUs, a GPU shared with other jobs (2.6 to 4.9 GiB in use by them at the start of these runs), maze limited to 0.5 of real time (reached: about 0.3).

- **Build from a fresh clone and default demo:** PASS, exit code 0. (The layers with the packages and the catkin workspace came from the cache of the replication's build of the same day; only the layers
  with `docker/` were new.) MPPI was trapped after 3.5 m (paper 3.6). GP-MPPI in sample mode reached the goal without contact after **68.1 m** (paper 34.5). Control 30.0 Hz in both; 0.42 and 0.44 of real time.
  So the sample-mode robot drove the loop twice in both demo runs (66.6 and 68.1 m), but in none of the four successful scored trials (31.2 to 36.2 m). The launch files, the logger and the images are the same, so we
  think that this is chance. With the two demo runs the mean of the six successful sample-mode trials would be 44.9 m, not 33.7 m, and also outside our limit of 15 %.
  The demo now prints each check on its own line, with the distance and the control rate; the conditions are unchanged.
- **`add_dependencies`:** in a clean workspace, building only the target `oc_srfc_proj` stops with `gp_subgoal/PosePcl2.h: No such file or directory`; with
  `add_dependencies(oc_srfc_proj ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})` it works. A complete parallel build (`-j2`) of the released file is a race: it failed in the
  first build of the replication and passed here in a workspace with this package only. With the line, the complete build passed too.
- **Late first subgoal:** the subgoal node was started 20 s (real time) after the controller. Released code: `AttributeError: 'mppiControllerNode' object has no attribute 'desired_pose'`.
  With a wait for the first subgoal before the loop of `run_mppi()`: the controller waited, started when the subgoal came, and reached the goal
  after 30 s of simulated time and 32.5 m (recovery mode, one trial). A first run of this test was interrupted by our own time limit after 10 m of driving, so we repeated it.
- **Extra, subgoal rate (planned before the first run, not part of the scored series):** measured without the controller over 40 s of simulated time in the maze, the released exact
  synchroniser gives 0.97 subgoals per second. With `ApproximateTime` it is 7.9, and with the odometry at 200 Hz (the value in a comment of `jackal.gazebo`) only 2.9.
  Then 8 trials of MU1 in recovery mode with `ApproximateTime`, all valid (30.0 Hz control):

  | Trial | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 |
  |---|---|---|---|---|---|---|---|---|
  | Outcome | goal | goal | goal | trapped | trapped | goal | trapped | trapped |
  | Distance [m] | 27.4 | 31.7 | 27.5 | 17.7 | 17.9 | 27.1 | 17.5 | 17.9 |

  No robot drove the loop twice, and the four successful paths are shorter (28.4 m on average) than any recovery-mode path of the released code (32.0 m or more). But **4 of 8 were trapped**, all near (6.4, 3.0), with a contact
  at the end, against 0 of 5 with the released code. With so few trials both differences can be chance (0 detours in 8 against 2 in 5: p = 0.13; 4 trapped in 8 against 0 in 5: p = 0.10; Fisher, two-sided).
  So a faster rate is not simply better, and we do not propose this change. The parameters may be tuned for the slow rate.
- **The recorded run of the authors:** the mean speed in its summary (0.94 m/s) is the plain mean of the column `v` of `results.csv` (0.9373). The released code leaves out values below 0.08 m/s and gives 1.19, so the
  summary was probably written by an earlier version. For the successful GP-MPPI trials in the forest both formulas give the same 1.30 m/s here.
- **Lidar setting:** the README says that the samples were reduced from 1875 to 500 for the real-time performance of the GP node. It does not say which setting the baselines of Table I had.

## Reviewer note (2026-12-28)

- All 60 valid trials were judged again from the recorded poses, contacts and commands with separate code (goals taken from the end points): the same trials reach the goal (GP-MPPI 28 of 30, one of them with a contact; baselines
  1 of 30), and the distances agree within the difference of the two definitions of the end point. Control rate 30.0 Hz and longest gap 0.06 s of simulated time in every trial, so the shared computer did not slow the controller.
- The column "Contact" counts only trials that reach the goal after a contact. Some trapped trials also touched an obstacle (in MU1: one MPPI, two log-MPPI and one GP-MPPI sample-mode trial).
- Confirmed in the source: no active `add_dependencies` for `oc_srfc_proj`, and `desired_pose` is read without a check. The criterion is older than the first scored trial.
- `partial` stays: half of the paper's trials, and one distance misses the preset limit.
