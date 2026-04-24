import cv2
import os

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cam = cv2.VideoCapture(0)

user_id = input("Enter numeric user ID (e.g. 1): ")

dataset_path = "dataset"
if not os.path.exists(dataset_path):
    os.makedirs(dataset_path)

count = 0

print("Look at the camera. Capturing 30 images...")

while True:
    ret, frame = cam.read()
    if not ret:
        print("Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1
        face_img = gray[y:y+h, x:x+w]

        file_name = f"{dataset_path}/User.{user_id}.{count}.jpg"
        cv2.imwrite(file_name, face_img)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

    cv2.imshow("Face Capture", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    if count >= 30:
        break

cam.release()
cv2.destroyAllWindows()

print("Face capture completed.")
