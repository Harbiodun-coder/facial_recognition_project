import cv2
import os
import time
import numpy as np

# =========================
# CONFIGURATION
# =========================
CASCADE_PATH = "haarcascade_frontalface_default.xml"
TRAINER_PATH = "trainer.xml"
CONFIDENCE_THRESHOLD = 60   # lower = more strict
LOCK_DELAY = 3              # seconds unknown face must stay

# =========================
# LOAD MODELS
# =========================
if not os.path.exists(TRAINER_PATH):
    print("❌ trainer.xml not found. Train the model first.")
    exit()

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(TRAINER_PATH)

# =========================
# CAMERA SETUP
# =========================
cam = cv2.VideoCapture(0)

print("Scanning for face... Press 'Q' to quit.")

unknown_start_time = None
locked = False

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = cam.read()
    if not ret:
        print("❌ Camera not detected")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(100, 100)
    )

    face_detected = False

    for (x, y, w, h) in faces:
        face_detected = True
        face_img = gray[y:y+h, x:x+w]

        user_id, confidence = recognizer.predict(face_img)
        confidence = int(confidence)

        if confidence < CONFIDENCE_THRESHOLD:
            label = "Authorized"
            color = (0, 255, 0)
            unknown_start_time = None
        else:
            label = "Unknown"
            color = (0, 0, 255)

            if unknown_start_time is None:
                unknown_start_time = time.time()
            elif time.time() - unknown_start_time >= LOCK_DELAY:
                print("🚨 Unknown face detected! Locking PC...")
                cam.release()
                cv2.destroyAllWindows()
                time.sleep(1)
                os.system(r"C:\Windows\System32\rundll32.exe user32.dll,LockWorkStation")
                locked = True
                break

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(
            frame,
            f"{label}",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2
        )

    if not face_detected:
        unknown_start_time = None

    cv2.imshow("Facial Recognition Security", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    if locked:
        break

# =========================
# CLEANUP
# =========================
cam.release()
cv2.destroyAllWindows()
