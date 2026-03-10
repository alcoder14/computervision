import cv2
import numpy as np
from google.colab.patches import cv2_imshow
import matplotlib.pyplot as plt

def izostri_sliko(path):
    # 1. Naložimo sliko
    img = cv2.imread(path)
    if img is None:
        print("Slike ni mogoče najti!")
        return

    # 2. Gaussian Blur (ustvarimo zamegljeno različico za primerjavo)
    # To nam pomaga določiti, kaj so nizke frekvence na sliki
    gaussian_blur = cv2.GaussianBlur(img, (9, 9), 10.0)

    # 3. Unsharp Masking formula:
    # izostrena_slika = original + (original - zamegljena) * utež
    izostrena = cv2.addWeighted(img, 1.5, gaussian_blur, -0.5, 0)

    # 4. Alternativa: Uporaba jedra (Kernel) za neposredno izostritev
    # To jedro poudari sredinsko piko glede na sosednje piksle
    kernel = np.array([[-1,-1,-1],
                       [-1, 9,-1],
                       [-1,-1,-1]])
    zelo_ostra = cv2.filter2D(izostrena, -1, kernel)

    # Prikaz rezultatov
    plt.figure(figsize=(15, 10))

    plt.subplot(1, 3, 1)
    plt.title("Original")
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.title("Izostrena (Unsharp)")
    plt.imshow(cv2.cvtColor(izostrena, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.title("Zelo ostra (Kernel)")
    plt.imshow(cv2.cvtColor(zelo_ostra, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    plt.show()

# Poženi funkcijo
izostri_sliko('images/blurred2.jpg')