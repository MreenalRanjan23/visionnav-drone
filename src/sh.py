import cv2
import numpy as np
import time
from collections import defaultdict
from ultralytics import YOLO
import airsim
import torch

# ---------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------

FRAME_WIDTH = 960
FRAME_HEIGHT = 720

ALTITUDE = -3
TARGET_ID = None

FOLLOW_AREA_MIN = 20000
FOLLOW_AREA_MAX = 45000

MAX_TRAJECTORY = 40

# ---------------------------------------------------
# DEVICE (CUDA)
# ---------------------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Running on:", device)

# ---------------------------------------------------
# CONNECT TO AIRSIM
# ---------------------------------------------------

print("Connecting to AirSim...")

client = airsim.MultirotorClient()
client.confirmConnection()

client.enableApiControl(True)
client.armDisarm(True)

print("Taking off...")

client.takeoffAsync().join()
client.moveToZAsync(ALTITUDE, 1).join()

# ---------------------------------------------------
# LOAD YOLO MODEL
# ---------------------------------------------------

print("Loading YOLO model...")

model = YOLO("yolov8n.pt")
model.to(device)

# ---------------------------------------------------
# STATE VARIABLES
# ---------------------------------------------------

track_history = defaultdict(lambda: [])

prev_time = time.time()

prev_vx = 0
prev_yaw = 0

# Stores latest bounding boxes for mouse click selection: {track_id: (x1, y1, x2, y2)}
current_detections = {}

# ---------------------------------------------------
# MOUSE CALLBACK — user clicks a box to select target
# ---------------------------------------------------

def on_mouse_click(event, x, y, flags, param):
    global TARGET_ID

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    # Already locked — ignore clicks
    if TARGET_ID is not None:
        return

    for track_id, (x1, y1, x2, y2) in current_detections.items():
        if x1 <= x <= x2 and y1 <= y <= y2:
            TARGET_ID = track_id
            print(f"[USER] Target selected: ID {TARGET_ID}")
            break


# ---------------------------------------------------
# GET FRAME FROM AIRSIM
# ---------------------------------------------------

def get_airsim_frame():

    response = client.simGetImages([
        airsim.ImageRequest("0", airsim.ImageType.Scene, False, False)
    ])[0]

    img1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)

    frame = img1d.reshape(response.height, response.width, 3)

    return frame


# ---------------------------------------------------
# DRONE FOLLOW CONTROLLER
# ---------------------------------------------------

def follow_target(cx, area, frame_center_x):

    global prev_vx, prev_yaw

    dx = cx - frame_center_x

    # yaw control
    yaw_rate = (dx / frame_center_x) * 30

    # distance control
    if area < FOLLOW_AREA_MIN:
        target_vx = 2.5
        command = "FOLLOW"

    elif area > FOLLOW_AREA_MAX:
        target_vx = -1.5
        command = "BACK"

    else:
        target_vx = 0
        command = "LOCKED"

    # smooth motion
    vx = 0.8 * prev_vx + 0.2 * target_vx
    yaw_rate = 0.7 * prev_yaw + 0.3 * yaw_rate

    prev_vx = vx
    prev_yaw = yaw_rate

    yaw_mode = airsim.YawMode(
        is_rate=True,
        yaw_or_rate=yaw_rate
    )

    client.moveByVelocityBodyFrameAsync(
        vx,
        0,
        0,
        duration=0.25,
        yaw_mode=yaw_mode
    )

    return command


# ---------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------

print("Starting tracking loop...")
print(">> Click on a person in the window to select them as the target.")

cv2.namedWindow("AirSim Target Tracking")
cv2.setMouseCallback("AirSim Target Tracking", on_mouse_click)

while True:

    frame = get_airsim_frame()

    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

    overlay = frame.copy()

    frame_center_x = FRAME_WIDTH // 2

    # FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time + 0.0001)
    prev_time = curr_time

    # ---------------------------------------------------
    # YOLO + BOT SORT TRACKING
    # ---------------------------------------------------

    results = model.track(
        frame,
        persist=True,
        tracker="botsort.yaml",
        conf=0.4,
        classes=[0],   # person only
        device=device
    )

    object_count = 0
    command = "SEARCHING"

    # Refresh detections each frame for mouse hit-testing
    current_detections.clear()

    for r in results:

        if r.boxes.id is None:
            continue

        boxes = r.boxes.xyxy.cpu().numpy()
        ids = r.boxes.id.int().cpu().tolist()

        for box, track_id in zip(boxes, ids):

            x1, y1, x2, y2 = map(int, box)

            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            area = (x2 - x1) * (y2 - y1)

            # Register box for mouse selection
            current_detections[track_id] = (x1, y1, x2, y2)

            # ---------------------------------------------------
            # TRACK HISTORY
            # ---------------------------------------------------

            track = track_history[track_id]
            track.append((cx, cy))

            if len(track) > MAX_TRAJECTORY:
                track.pop(0)

            # ---------------------------------------------------
            # DRAW + FOLLOW LOGIC
            # ---------------------------------------------------

            if TARGET_ID is None:
                # SELECTION MODE — highlight all with green, prompt to click
                command = "CLICK TO SELECT TARGET"

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Clickable label badge
                label = f"ID:{track_id}  [CLICK]"
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                cv2.rectangle(frame, (x1, y1 - lh - 10), (x1 + lw + 8, y1), (0, 200, 0), -1)
                cv2.putText(frame,
                            label,
                            (x1 + 4, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 0, 0),
                            1)

            elif track_id == TARGET_ID:
                # TARGET — red box + follow
                command = follow_target(cx, area, frame_center_x)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

                cv2.putText(frame,
                            f"TARGET  ID:{track_id}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 0, 255),
                            2)

            else:
                # Other detected persons — green box, no follow
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                cv2.putText(frame,
                            f"ID:{track_id}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (255, 255, 255),
                            2)

            # Trajectory trail
            for i in range(1, len(track)):
                cv2.line(frame, track[i - 1], track[i], (255, 0, 0), 2)

            cv2.circle(frame, (cx, cy), 6, (0, 0, 255), -1)

            object_count += 1

    # ---------------------------------------------------
    # HUD
    # ---------------------------------------------------

    cv2.rectangle(overlay, (10, 10), (420, 140), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)

    cv2.putText(frame,
                "AirSim Autonomous Target Tracking",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2)

    cv2.putText(frame,
                f"FPS:{int(fps)}  Objects:{object_count}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2)

    target_label = f"Target ID: {TARGET_ID}" if TARGET_ID is not None else "Target ID: NOT SET"
    cv2.putText(frame,
                target_label,
                (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 165, 255),
                2)

    cmd_color = (0, 255, 0) if TARGET_ID is not None else (0, 215, 255)
    cv2.putText(frame,
                f"CMD: {command}",
                (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                cmd_color,
                2)

    # Blinking prompt when no target selected
    if TARGET_ID is None and int(time.time() * 2) % 2 == 0:
        cv2.putText(frame,
                    ">> CLICK ON A PERSON TO LOCK TARGET <<",
                    (FRAME_WIDTH // 2 - 280, FRAME_HEIGHT - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 215, 255),
                    2)

    cv2.imshow("AirSim Target Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ---------------------------------------------------
# LAND
# ---------------------------------------------------

print("Landing...")

client.landAsync().join()
client.armDisarm(False)
client.enableApiControl(False)

cv2.destroyAllWindows()