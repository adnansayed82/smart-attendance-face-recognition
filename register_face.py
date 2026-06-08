import cv2
from pathlib import Path

DATA_DIR = Path("faces")
DATA_DIR.mkdir(exist_ok=True)

student_id = input("Enter numeric student ID: ").strip()
student_name = input("Enter student name: ").strip().replace(" ", "_")

save_dir = DATA_DIR / f"{student_id}_{student_name}"
save_dir.mkdir(exist_ok=True)

camera = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

count = 0
print("Press SPACE to save face image. Save 20 images. Press Q to quit.")

while True:
    ret, frame = camera.read()
    if not ret:
        print("Camera not found.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.putText(frame, f"Saved: {count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Register Face", frame)

    key = cv2.waitKey(1)

    if key == ord(" "):
        for (x, y, w, h) in faces:
            face_img = gray[y:y + h, x:x + w]
            face_img = cv2.resize(face_img, (200, 200))
            count += 1
            cv2.imwrite(str(save_dir / f"face_{count}.jpg"), face_img)
            print(f"Saved image {count}")
            break

    if key == ord("q") or count >= 20:
        break

camera.release()
cv2.destroyAllWindows()
print("Face registration completed.")
