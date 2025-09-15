from ultralytics import YOLO
import cv2
import cvzone
import math

model = YOLO("../Yolo_weights/yolov8n.pt")

# COCO class labels used by the YOLO model
classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"
              ]

# #open cam(0 = default webcam)
# cap = cv2.VideoCapture(0)
# cap.set(3 ,1280)
# cap.set(4, 720)

# Check on videos
cap = cv2.VideoCapture("videos/bikes.mp4")

# Check if video loaded successfully
if not cap.isOpened():
    print("❌ Error: Could not open video file.")
    exit()

# Loop to continuously read frames from the webcam
while True:
    sucess, img = cap.read()
    # Run YOLOv8 inference on the frame (stream=True yields predictions faster for video)
    results = model(img, stream=True)
    # Loop through detection results
    for i in results:
        boxes = i.boxes
    # Loop through each box
        for box in boxes:
    # Extract box coordinates: (x1, y1) is top-left, (x2, y2) is bottom-right
            x1,y1,x2,y2 = box.xyxy[0]
            x1,y1,x2,y2 = int(x1),int(y1),int(x2),int(y2)
            print(x1,y1,x2,y2)
    #Drawing the box (x1,y1),(x2,y2) are the coordinate or Top-left corner and bottom-right corner and (255,0,255) color and 3 is the thickness
            cv2.rectangle(img , (x1,y1),(x2,y2), (255,0,255), 3)
            
    #confidence 'Using math function to round off confidence'
            conf = math.ceil((box.conf[0])*100)/100
            
            ## Get class ID and convert it to integer
            cls = int(box.cls[0])

            # Display class name and confidence using cvzone's styled box
            cvzone.putTextRect(
                img,
                f"{classNames[cls]} {conf}",          # e.g., "person 0.88"
                (max(0, x1), max(35, y1)),             # Ensure text stays within frame
                scale=1,
                thickness=2
            )
            


    cv2.imshow("Image", img)
    cv2.waitKey(1)