from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model("plate_dataset/images/car_2.jpeg")

for result in results:
    result.show()






    #python -m venv .venv
    #.\.venv\Scripts\Activate.ps1
    #pip install ultralytics opencv-python easyocr torch torchvision
    #pip install -r requirements.txt