import cv2
import numpy as np
import os

# Create LBPH face recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Load Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

dataset_path = "dataset"

faces = []
labels = []

# Go through each image in dataset
for file in os.listdir(dataset_path):
    if file.endswith(".jpg"):
        path = os.path.join(dataset_path, file)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        # Extract user ID from filename
        label = int(file.split(".")[1])

        faces.append(img)
        labels.append(label)

# Train the recognizer
recognizer.train(faces, np.array(labels))

# Save the trained model
recognizer.save("trainer.xml")

print("Training completed. trainer.xml created successfully!")
