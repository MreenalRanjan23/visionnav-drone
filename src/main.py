import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLOv8 segmentation model
model = YOLO("yolov8n-seg.pt")

# Start webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Run YOLO
    results = model(frame)[0]

    annotated_frame = results.plot()

    # If segmentation masks exist
    if results.masks is not None:

        masks = results.masks.data.cpu().numpy()

        for mask in masks:

            mask = mask.astype(np.uint8)

            ys, xs = np.where(mask == 1)

            if len(xs) > 0:

                cx = int(xs.mean())
                cy = int(ys.mean())

                # draw centroid
                cv2.circle(annotated_frame, (cx, cy), 6, (0, 0, 255), -1)

    cv2.imshow("VisionNav - Centroid Detection", annotated_frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()