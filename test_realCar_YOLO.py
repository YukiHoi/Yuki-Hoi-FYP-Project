from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model("plate_dataset/images/car_2.jpeg")

results[0].show()