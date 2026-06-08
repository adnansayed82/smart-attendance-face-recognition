import cv2
import csv
import json
from datetime import datetime
from pathlib import Path

MODEL_FILE = "trainer.yml"
LABEL_FILE = "labels.json"
ATTENDANCE_FILE = "attendance.csv"

def mark_attendance(student_id, student_name):
    today = datetime.now().strftime("%Y-%m-%d")

    already_marked = False
    file_path = Path(ATTENDANCE_FILE)

    if file_path.exists():
        with open(file_path, "r", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            for row in reader:
                if row["student_id"] == str(student_id) and row["date"] == today:
                    already_marked = True
                    break

    if already_marked:
        print(f"Attendance already marked for {student_name}.")
        return

    file_exists = file_path.exists()

    with open(file_path, "a", newline="", encoding="utf-8") as file:
        fieldnames = ["student_id", "student_name", "date", "time"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        now = datetime.now()
        writer.writerow({
            "student_id": student_id,
            "student_name": student_name,
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S")
        })

    print(f"Attendance marked for {student_name}.")

def main():
    if not Path(MODEL_FILE).exists() or not Path(LABEL_FILE).exists():
        print("Model not found. Run train_model.py first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_FILE)

    with open(LABEL_FILE, "r", encoding="utf-8") as file:
        labels = json.load(file)

    camera = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    print("Press Q to quit.")

    while True:
        ret, frame = camera.read()
        if not ret:
            print("Camera not found.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face_img = gray[y:y + h, x:x + w]
            face_img = cv2.resize(face_img, (200, 200))

            student_id, confidence = recognizer.predict(face_img)
            name = labels.get(str(student_id), "Unknown")

            if confidence < 80:
                text = f"{name} ({round(confidence, 2)})"
                mark_attendance(student_id, name)
            else:
                text = "Unknown"

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Smart Attendance System", frame)

        if cv2.waitKey(1) == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
