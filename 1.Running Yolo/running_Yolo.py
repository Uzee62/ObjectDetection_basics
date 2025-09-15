from ultralytics import YOLO
import cv2

model = YOLO("../Yolo_weights/yolov8n.pt")

results = model("1.Running yolo/images/1.jpg", show= True)

img = results[0].plot()
cv2.imshow("YOLO Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()