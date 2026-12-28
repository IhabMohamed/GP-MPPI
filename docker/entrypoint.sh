#!/bin/bash
. /opt/ros/noetic/setup.bash
. /catkin_ws/devel/setup.bash
. /usr/share/gazebo/setup.sh
export GAZEBO_MODEL_DATABASE_URI=
export GAZEBO_PLUGIN_PATH="/demo/gz_trial_logger/build:${GAZEBO_PLUGIN_PATH}"
export PATH="/usr/local/cuda/bin:${PATH}"
exec "$@"
