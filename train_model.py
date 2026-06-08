import cv2
import numpy as np
from pathlib import Path
import json

FACE_DIR = Path("faces")
MODEL_FILE = "trainer.yml"
LABEL_FILE = "labels.json"

def main():
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    faces = []
    labels = []
    label_map = {}

    if not FACE_DIR.exists():
        print("No faces folder found. Run register_face.py first.")
        return

    for folder in FACE_DIR.iterdir():
        if not folder.is_dir():
            continue

        parts = folder.name.split("_", 1)
        if len(parts) != 2:
            continue

        student_id = int(parts[0])
        student_name = parts[1].replace("_", " ")
        label_map[str(student_id)] = student_name

        for image_path in folder.glob("*.jpg"):
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is not None:
                image = cv2.resize(image, (200, 200))
                faces.append(image)
                labels.append(student_id)

    if not faces:
        print("No face images found.")
        return

    recognizer.train(faces, np.array(labels))
    recognizer.save(MODEL_FILE)

    with open(LABEL_FILE, "w", encoding="utf-8") as file:
        json.dump(label_map, file, indent=2)

    print("Model trained successfully.")
    print(f"Saved model: {MODEL_FILE}")

if __name__ == "__main__":
    main()
