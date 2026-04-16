import cv2
import os
import numpy as np

DATASET_PATH = "dataset"

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

faces = []
labels = []
label_map = {}
label_id = 0

print("[INFO] Loading dataset...")

for person_name in os.listdir(DATASET_PATH):
    person_path = os.path.join(DATASET_PATH, person_name)

    if not os.path.isdir(person_path):
        continue

    label_map[label_id] = person_name
    print(f"[INFO] Processing: {person_name}")

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces_detected = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces_detected) == 0:
            continue

        (x, y, w, h) = faces_detected[0]
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        faces.append(face)
        labels.append(label_id)

    label_id += 1

if len(faces) == 0:
    print("[ERROR] No faces found in dataset!")
    exit()

print(f"[INFO] Training on {len(faces)} faces...")

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(labels))

recognizer.save("model.yml")
np.save("labels.npy", label_map)

print("[DONE] Model saved as model.yml")
print("[DONE] Labels saved as labels.npy")