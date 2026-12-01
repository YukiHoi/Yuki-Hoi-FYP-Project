from ultralytics import YOLOWorld

model = YOLOWorld("yolov8s-worldv2.pt")

model.set_classes(["toy car", "Toy van", "Toy truck", "Top Down"])

results = model("plate_dataset/images/angleCars.jpeg") #carParkWithCar.jpg
results[0].show()
