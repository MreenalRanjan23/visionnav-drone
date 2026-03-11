import cv2
import numpy as np
import time
import torch
import torchreid
import math
from ultralytics import YOLO
from PIL import Image

VIDEO_PATH = "vid 2.mp4"

FRAME_WIDTH = 960
FRAME_HEIGHT = 720

SIMILARITY_THRESHOLD = 0.7

# Motion stabilization parameters
MIN_MOVEMENT_THRESHOLD = 8
SMOOTHING_FACTOR = 0.5

# Load YOLO segmentation model
model = YOLO("yolov8n-seg.pt")

# ------------------------------
# Ask user what object to detect
# ------------------------------
target_object = input("Enter object to detect (example: person, car, chair, laptop): ").lower()

class_names = model.names
target_class_id = None

for k, v in class_names.items():
    if v == target_object:
        target_class_id = k
        break

if target_class_id is None:
    print("⚠ Object not found in YOLO classes. Detecting all objects.")
else:
    print(f"Detecting only: {target_object}")

# ------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

reid_model = torchreid.models.build_model(
    name="osnet_x1_0",
    num_classes=1000,
    pretrained=True
)

reid_model.to(device)
reid_model.eval()

transform = torchreid.data.transforms.build_transforms(
    height=256,
    width=128
)[1]

feature_database = {}
next_global_id = 1

centroid_history = {}

cap = cv2.VideoCapture(1)

np.random.seed(42)
colors = np.random.randint(0,255,(1000,3))

prev_time = 0


def extract_features(img):

    img = cv2.resize(img,(128,256))
    img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)

    img = Image.fromarray(img)

    img = transform(img)
    img = img.unsqueeze(0).to(device)

    with torch.no_grad():
        feat = reid_model(img)

    return feat.cpu().numpy()[0]


def cosine_similarity(a,b):
    return np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))


while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.resize(frame,(FRAME_WIDTH,FRAME_HEIGHT))

    overlay = frame.copy()

    # FPS calculation
    curr_time = time.time()
    fps = 1/(curr_time-prev_time+0.0001)
    prev_time = curr_time

    # ------------------------------
    # YOLO detection
    # ------------------------------
    if target_class_id is not None:
        results = model.track(frame, persist=True, classes=[target_class_id])
    else:
        results = model.track(frame, persist=True)
    # ------------------------------

    object_count = 0

    for r in results:

        if r.boxes.id is None:
            continue

        boxes = r.boxes.xyxy.cpu().numpy()
        track_ids = r.boxes.id.int().cpu().tolist()
        classes = r.boxes.cls.int().cpu().tolist()

        names = model.names

        masks = None
        if r.masks is not None:
            masks = r.masks.data.cpu().numpy()

        for i,(box,track_id,cls) in enumerate(zip(boxes,track_ids,classes)):

            x1,y1,x2,y2 = map(int,box)

            crop = frame[y1:y2,x1:x2]

            if crop.size == 0:
                continue

            # ReID feature extraction
            features = extract_features(crop)

            global_id = None

            for gid, stored_feat in feature_database.items():

                sim = cosine_similarity(features,stored_feat)

                if sim > SIMILARITY_THRESHOLD:
                    global_id = gid
                    break

            if global_id is None:

                global_id = next_global_id
                feature_database[global_id] = features
                next_global_id += 1

            if masks is not None:

                mask = masks[i]

                mask = cv2.resize(mask,(FRAME_WIDTH,FRAME_HEIGHT))
                mask = (mask > 0.5).astype(np.uint8) * 255

                contours,_ = cv2.findContours(
                    mask,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )

                cv2.drawContours(frame,contours,-1,(0,255,0),2)

                ys,xs = np.where(mask==255)

                if len(xs)>0 and len(ys)>0:
                    cx = int(xs.mean())
                    cy = int(ys.mean())
                else:
                    cx = int((x1+x2)/2)
                    cy = int((y1+y2)/2)

            else:

                cx = int((x1+x2)/2)
                cy = int((y1+y2)/2)

            # ------------------------------
            # MOTION STABILIZATION
            # ------------------------------

            pred_cx, pred_cy = cx, cy
            speed = 0

            if global_id in centroid_history:

                prev_cx, prev_cy = centroid_history[global_id]

                dx = cx - prev_cx
                dy = cy - prev_cy

                distance = math.sqrt(dx*dx + dy*dy)

                # Ignore small camera jitter
                if distance < MIN_MOVEMENT_THRESHOLD:
                    vx = 0
                    vy = 0
                    speed = 0
                else:
                    vx = SMOOTHING_FACTOR * dx
                    vy = SMOOTHING_FACTOR * dy
                    speed = math.sqrt(vx*vx + vy*vy)

                pred_cx = int(cx + vx*2)
                pred_cy = int(cy + vy*2)

            centroid_history[global_id] = (cx, cy)

            # ------------------------------

            if speed == 0:
                motion_state = "STATIONARY"
            elif speed < 15:
                motion_state = "MOVING"
            else:
                motion_state = "FAST"

            label = f"{names[cls]} | ID:{global_id} | {motion_state}"

            cv2.putText(frame,label,(x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,(255,255,255),2)

            # Current centroid
            cv2.circle(frame,(cx,cy),7,(0,0,150),-1)
            cv2.circle(frame,(cx,cy),9,(255,255,255),1)

            # Predicted position
            cv2.circle(frame,(pred_cx,pred_cy),8,(255,0,0),2)

            # Motion direction
            cv2.line(frame,(cx,cy),(pred_cx,pred_cy),(255,0,0),2)

            object_count += 1

    # ------------------------------
    # HUD display
    # ------------------------------

    cv2.rectangle(overlay,(10,10),(350,120),(0,0,0),-1)

    frame = cv2.addWeighted(overlay,0.4,frame,0.6,0)

    cv2.putText(frame,"VisionNav Segmentation + ReID + Stabilized Motion Detection",
                (20,35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,(0,255,255),2)

    cv2.putText(frame,f"FPS: {int(fps)}",
                (20,70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,(0,255,0),2)

    cv2.putText(frame,f"Objects: {object_count}",
                (20,100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,(255,255,255),2)

    cv2.imshow("VisionNav Segmentation Tracking",frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
