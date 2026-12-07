# DIPT-WS-2
# YOLOv8 Object Detection Using Laptop Camera

## Aim

To access the **laptop camera**, capture an image, and detect objects using **YOLOv8**.

## Requirements

* Anaconda
* Jupyter Notebook
* Laptop Camera

## Steps

1. Open **Jupyter Notebook** using Anaconda.
2. Access your **laptop camera** using OpenCV.
3. Wait for **5 seconds** and capture an image.
4. Display the captured image.
5. Apply **YOLOv8 object detection**.
6. Display the detected image with **bounding boxes and labels**.

## Algorithm

```text
Laptop Camera
      ↓
Capture Image
      ↓
Display Image
      ↓
YOLOv8 Detection
      ↓
Display Detected Objects
```

## Student Task

* Capture your own image using the laptop camera.
* Detect the objects present in the image.
* Display the final output.
* Perform the experiment with **3 different scenes**.
## Program
### Step 1 – Install required libraries
```
!pip install ultralytics opencv-python matplotlib
```

### Step 2 – Access laptop camera and capture image after 5 seconds
```
import cv2
import time
import matplotlib.pyplot as plt

# Open laptop camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot access laptop camera!")

print("Camera opened successfully!")
print("Capturing image in 5 seconds...")

# Wait for 5 seconds while camera warms up
start_time = time.time()

while time.time() - start_time < 5:
    ret, frame = cap.read()

    if not ret:
        cap.release()
        raise RuntimeError("Cannot capture image!")

    time.sleep(0.05)

# Capture image
ret, img = cap.read()

# Release camera
cap.release()

if not ret:
    raise RuntimeError("Image capture failed!")

# Save captured image
cv2.imwrite("captured_image.jpg", img)

print("Image captured successfully!")


```

### Step 3 – Display captured image

```
# Convert BGR to RGB
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Display captured image
plt.figure(figsize=(7, 7))
plt.imshow(img_rgb)
plt.title("Step 1: Captured Image")
plt.axis("off")
plt.show()
```

### Step 4 – Load YOLOv8 model

```
from ultralytics import YOLO

# Load pretrained YOLOv8 nano model
model = YOLO("yolov8n.pt")

print("YOLOv8 model loaded successfully!")
```

### Step 5 – Apply YOLOv8 object detection

```
# Perform object detection
results = model.predict(
    source=img,
    conf=0.25,
    verbose=False
)

print("Object detection completed!")
```

### Step 6 – Display detected image with bounding boxes and labels

```
# Get detected image with bounding boxes
detected_img = results[0].plot()

# Convert BGR to RGB
detected_rgb = cv2.cvtColor(
    detected_img,
    cv2.COLOR_BGR2RGB
)

# Display original and detected images
plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
plt.imshow(img_rgb)
plt.title("Original Captured Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(detected_rgb)
plt.title("YOLOv8 Object Detection")
plt.axis("off")

plt.show()

# Save final detected image
cv2.imwrite("detected_image.jpg", detected_img)

# Display detected object names
print("Detected Objects:")

for box in results[0].boxes:
    class_id = int(box.cls[0])
    confidence = float(box.conf[0])

    print(
        model.names[class_id],
        "- Confidence:",
        round(confidence, 2)
    )

print("Final detected image saved successfully!")
```

## Output

<img width="886" height="615" alt="image" src="https://github.com/user-attachments/assets/1a079195-5838-4c96-a76f-b8a4f383f026" />



<img width="1173" height="810" alt="image" src="https://github.com/user-attachments/assets/7366fb6f-5c29-4e28-b38d-1058cfa887aa" />


## Result :

Thus the given YOLOv8 Object Detection Using Laptop Camera Run successfully.
