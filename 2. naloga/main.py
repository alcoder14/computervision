import cv2
from deepface import DeepFace
import matplotlib.pyplot as plt

# Pot do tvoje slike
img_path = 'images/emotion4.jpg'

# Analiza slike
try:
    results = DeepFace.analyze(img_path, actions=['emotion'])

    # Izpis prevladujočega čustva
    # DeepFace vrne seznam, zato vzamemo prvi element [0]
    dominant_emotion = results[0]['dominant_emotion']
    print(f"Zaznano čustvo: {dominant_emotion}")

    # Prikaz slike z rezultatom
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.imshow(img_rgb)
    plt.title(f"Čustvo: {dominant_emotion}")
    plt.axis('off')
    plt.show()

except Exception as e:
    print(f"Prišlo je do napake: {e}")