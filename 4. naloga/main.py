import cv2
from ultralytics import YOLO
from google.colab.patches import cv2_imshow

# 1. Naložimo vnaprej naučen model (YOLOv8 nano - hiter in lahek)
model = YOLO('yolov8n.pt')

# 2. Pot do tvoje slike (spremeni ime, če je potrebno)
img_path = 'images/carspeople.jpg'

# 3. Izvedba detekcije
# classes=[0, 2] pomeni: 0 = oseba, 2 = avtomobil
results = model.predict(source=img_path, classes=[0, 2], conf=0.5)

# 4. Obdelava rezultatov in risanje okvirjev
img = cv2.imread(img_path)

for result in results:
    for box in result.boxes:
        # Pridobimo koordinate, ID razreda in stopnjo zaupanja
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls = int(box.cls[0])
        conf = float(box.conf[0])

        # Določimo barvo: Oseba (0) = Zelena, Avto (2) = Modra
        if cls == 0:
            color = (0, 255, 0)  # Zelena (BGR)
            label = f"Oseba {conf:.2f}"
        else:
            color = (255, 0, 0)  # Modra (BGR)
            label = f"Avto {conf:.2f}"

        # Narišemo pravokotnik in napis
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

# 6. Prikaz končne slike
cv2_imshow(img)