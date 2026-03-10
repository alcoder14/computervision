import face_recognition
import cv2
from google.colab.patches import cv2_imshow
import matplotlib.pyplot as plt

# 2. Naloži sliko
img_path = 'before/face2.jpg'
image = face_recognition.load_image_file(img_path)

# 3. Zaznaj lokacije obrazov
# 'hog' je hitrejši
face_locations = face_recognition.face_locations(image, model="hog")

print(f"Na sliki sem našel {len(face_locations)} obraz(ov).")

# 4. Pretvorba za izris z OpenCV (OpenCV uporablja BGR, face_recognition pa RGB)
out_img = cv2.imread(img_path)

for top, right, bottom, left in face_locations:
    # Nariši kvadrat okoli obraza
    cv2.rectangle(out_img, (left, top), (right, bottom), (0, 255, 0), 3)

    # Dodaj napis
    cv2.putText(out_img, "Obraz", (left, top - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

# 5. Prikaži rezultat
cv2_imshow(out_img)