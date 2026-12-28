# GP-MPPI (Mohamed, Ali, Liu, "GP-guided MPPI for Efficient Navigation in Complex Unknown Cluttered
# Environments", IROS 2023) on ROS 1 Noetic / Ubuntu 20.04 + CUDA 11.3, headless Gazebo.
#
# Build:   docker build -t gp-mppi-demo .
#
# Demo:    one trial of MPPI and one of GP-MPPI (sample mode) on the paper's maze mission MU1
#          (6 to 8 minutes); ends with "[demo] RESULT: PASS|FAIL".
#          docker run --rm --gpus all --cpus=3 gp-mppi-demo
#
# Table I: docker run --rm --gpus all --cpus=3 -v <out>:/out -e OUT_DIR=/out gp-mppi-demo \
#              python3 /demo/run_trials.py --missions forest mu1 mu2 --methods mppi logmppi sm rm --trials 10
#          docker run --rm -v <out>:/out gp-mppi-demo python3 /demo/evaluate.py /out
#
# An NVIDIA GPU is required: the MPPI rollouts are a CUDA kernel that PyCUDA compiles with nvcc when the
# controller starts. The sparse GP runs on the CPU (upstream setting), and so does the simulated lidar.
# env: OUT_DIR (results, default a new temporary directory), SPEED (wanted real-time factor, default 0.5).

FROM nvidia/cuda:11.3.1-devel-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive
RUN rm -f /etc/apt/sources.list.d/cuda*.list \
    && apt-get update && apt-get install -y --no-install-recommends curl ca-certificates gnupg \
    && curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
       -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros/ubuntu focal main" \
       > /etc/apt/sources.list.d/ros1-latest.list \
    && apt-get -o Acquire::Retries=5 update \
    && apt-get -o Acquire::Retries=5 install -y --no-install-recommends \
        build-essential cmake python3-dev python3-pip python3-pcl python3-opencv \
        python3-pandas python3-matplotlib python3-jinja2 python3-shapely \
        ros-noetic-ros-base ros-noetic-gazebo-ros ros-noetic-gazebo-plugins ros-noetic-gazebo-ros-control \
        ros-noetic-hector-gazebo-plugins ros-noetic-message-to-tf ros-noetic-move-base \
        ros-noetic-twist-mux ros-noetic-interactive-marker-twist-server ros-noetic-controller-manager \
        ros-noetic-diff-drive-controller ros-noetic-joint-state-controller \
        ros-noetic-robot-state-publisher ros-noetic-xacro ros-noetic-tf ros-noetic-pcl-ros \
        ros-noetic-pcl-conversions ros-noetic-cv-bridge ros-noetic-ros-numpy ros-noetic-lms1xx \
        ros-noetic-pointgrey-camera-description ros-noetic-robot-localization \
    && rm -rf /var/lib/apt/lists/*

# Versions of 2022-2023 for Python 3.8 (numpy < 1.24 because ros_numpy and the upstream code use np.float).
# gpflow with --no-deps: it asks for the package "tensorflow" by name, the CPU build is enough here.
RUN pip3 install --no-cache-dir --retries 10 --timeout 60 "pip<24" "setuptools<60" wheel \
    && pip3 install --no-cache-dir --retries 10 --timeout 60 \
        "pyopenssl==23.2.0" "cryptography==41.0.7" numpy==1.21.6 scipy==1.7.3 protobuf==3.19.6 tensorflow-cpu==2.8.4 \
        tensorflow-probability==0.16.0 pycollada==0.7.2 trimesh==3.23.5 \
        tabulate deprecated multipledispatch lark typing-extensions packaging \
    && pip3 install --no-cache-dir --retries 10 --no-deps gpflow==2.5.2 \
    && MAKEFLAGS=-j2 CUDA_ROOT=/usr/local/cuda pip3 install --no-cache-dir --retries 10 pycuda==2022.2.2 \
    && pip3 install --no-cache-dir --retries 10 jinja2==3.1.2 markupsafe==2.1.1

COPY gp_subgoal /catkin_ws/src/gp_subgoal
COPY mppi_control /catkin_ws/src/mppi_control
COPY velodyne_simulator /catkin_ws/src/velodyne_simulator
COPY jackal_ros/jackal/jackal_control /catkin_ws/src/jackal_control
COPY jackal_ros/jackal/jackal_description /catkin_ws/src/jackal_description
COPY jackal_ros/jackal_simulator/jackal_gazebo /catkin_ws/src/jackal_gazebo
# The messages first: gp_subgoal/CMakeLists.txt has no add_dependencies() between oc_srfc_proj and PosePcl2.h
RUN . /opt/ros/noetic/setup.sh && cd /catkin_ws \
    && catkin_make -DCMAKE_BUILD_TYPE=Release -DPYTHON_EXECUTABLE=/usr/bin/python3 -j2 gp_subgoal_generate_messages_cpp \
    && catkin_make -DCMAKE_BUILD_TYPE=Release -DPYTHON_EXECUTABLE=/usr/bin/python3 -j2

COPY docker /demo
RUN cmake -S /demo/gz_trial_logger -B /demo/gz_trial_logger/build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /demo/gz_trial_logger/build -j2 \
    && chmod +x /demo/*.py /demo/*.sh \
    && useradd -m -u 1000 demo
ENV PYTHONUNBUFFERED=1 ROSCONSOLE_STDOUT_LINE_BUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2
USER demo
ENTRYPOINT ["/demo/entrypoint.sh"]
CMD ["/demo/run_demo.sh"]
