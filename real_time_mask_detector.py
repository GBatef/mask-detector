# real_time_mask_detector.py
"""
python real_time_mask_detector.py
"""

import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import time

MODEL_PATH = "mask_detector_final.h5"  
IMAGE_SIZE = (224, 224)

print("[INFO] Loading model...")
model = load_model(MODEL_PATH)


face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
if face_cascade.empty():
    raise IOError("verifier openCV install ..Haarcascade XML file not found.")

# OPEN CAMERA  
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise IOError("impossible d'ovrir la camera test sur autre index ")

font = cv2.FONT_HERSHEY_SIMPLEX
#building



while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # 
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    for (x, y, w, h) in faces:
        # extrait la zone de visage
        face = frame[y:y+h, x:x+w]
        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face_resized = cv2.resize(face_rgb, IMAGE_SIZE)
        face_array = img_to_array(face_resized) / 255.0
        face_array = np.expand_dims(face_array, axis=0)

        # Prediction
        preds = model.predict(face_array)
        
        label_idx = np.argmax(preds, axis=1)[0]
        confidence = preds[0][label_idx]

        # 
        if label_idx == 0:
            label = "Mask"
            color = (0, 255, 0)  # green
        else:
            label = "No Mask"
            color = (0, 0, 255)  # red

        
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        text = f"{label}: {confidence*100:.1f}%"
        cv2.putText(frame, text, (x, y-10), font, 0.7, color, 2)

    # afficher le contour
    cv2.imshow("Mask Detector - Real Time", frame)

    # tapez q pour sortie
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
