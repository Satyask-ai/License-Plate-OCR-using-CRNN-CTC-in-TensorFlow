import os
import cv2
import re

DATASET_PATH = r"openalpr_extracted/benchmarks-master/endtoend/br"

def load_dataset():
    images = []
    labels = []

    for file in os.listdir(DATASET_PATH):
        if file.endswith(".jpg"):
            img_path = os.path.join(DATASET_PATH, file)
            txt_path = img_path.replace(".jpg", ".txt")

            if not os.path.exists(txt_path):
                continue

            # Read and preprocess image
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # ⭐ FIX: resize to correct width expected by the model
            img = cv2.resize(img, (256, 64))

            img = img.astype("float32") / 255.0

            # Read label
            with open(txt_path, "r") as f:
                raw_label = f.read().strip().upper()

            # Remove unwanted characters but keep letters and numbers
            label = re.sub(r"[^A-Z0-9\- ]", "", raw_label)

            images.append(img)
            labels.append(label)

    print("Total images loaded:", len(images))
    return images, labels

if __name__ == "__main__":
    load_dataset()
