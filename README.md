AI-Driven Autonomous Drone Chase System
High-Fidelity UAV Pursuit via YOLOv8 & Re-Identification

Overview
This project demonstrates an autonomous "Search and Follow" system developed within Microsoft AirSim. By leveraging the Unreal Engine 4 (UE4) environment, the system achieves near-real-world physics and visual fidelity. The core intelligence combines YOLOv8 for real-time detection and OSNet (Deep Re-Identification) to maintain a persistent lock on a specific target in complex urban settings.

System Architecture
The pipeline is designed for low-latency inference and high-precision control:
Environment (AirSim/UE4): Provides a high-fidelity 3D simulation and a multi-modal API for sensor data.
Perception (YOLOv8): Performs instance segmentation and bounding box detection on the 4K front-facing camera stream.
Intelligence (ReID): Extracts unique 512-dim feature vectors from detected persons to ensure the drone follows the correct subject, even after occlusions.
Actuation (AirSim API): Sends velocity and heading commands to the drone via the moveByVelocityAsync flight stack.


Key Features
Occlusion Handling: Uses Re-Identification to re-acquire the target if they are lost behind environmental objects (trees, buildings).
Autonomous Navigation: Real-time PID-based tracking to maintain a constant "Safe Distance" from the target.
Telemetry HUD: Visual feedback showing tracking status, ReID confidence, and flight vectors.

Prerequisites
Python 3.10+
Microsoft AirSim (Unreal Engine 4 Environment)
NVIDIA GPU with CUDA 11.8+
airsim, ultralytics, torchreid, opencv-python

How to Run
Launch AirSim: Start the Unreal Environment (e.g., Blocks or CityEnviron).
Initialize Python: ```bash
python sh.py
Engagement: The drone will automatically take off, scan for the designated target, and begin the pursuit.

Architecture
<img width="1696" height="2528" alt="System Architecture" src="https://github.com/user-attachments/assets/2a19d1dc-3411-4761-a811-1b876513c098" />

