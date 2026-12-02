import cv2
from ultralytics import YOLO
import easyocr

licence_plate_detector = YOLO("models/license-plate-finetune-v1l.pt")

image = cv2.imread("plate_dataset/images/car_1.jpeg")
results = licence_plate_detector(image)
for result in results:
    result.show()
    
# read license plate text and display number using easyocr
reader = easyocr.Reader(['en'])
for result in results:
    if len(result.boxes) > 0:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            plate_image = image[y1:y2, x1:x2]
            ocr_result = reader.readtext(plate_image)
            for (_, text, _) in ocr_result:
                print("License Plate Number:", text)