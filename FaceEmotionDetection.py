import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import tkinter as tk
from tkinter import messagebox
import pyttsx3
import csv
from datetime import datetime

# Load model & cascade
model = load_model("emotion_model.h5")
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

engine = pyttsx3.init()

# Log function
def log_emotion(emotion):
    with open("emotion_log.csv", "a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([emotion, datetime.now().strftime("%Y-%m-%d %H:%M:%S")])

# Speak
def speak(emotion):
    engine.say(f"You look {emotion}")
    engine.runAndWait()

# Start detection
def start_camera():
    cap = cv2.VideoCapture(0)

    emotion_count = {e: 0 for e in emotion_labels}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            roi = gray[y:y+h, x:x+w]
            roi = cv2.resize(roi, (48,48))
            roi = roi.astype("float") / 255.0
            roi = img_to_array(roi)
            roi = np.expand_dims(roi, axis=0)

            predictions = model.predict(roi)[0]
            max_index = np.argmax(predictions)
            emotion = emotion_labels[max_index]

            emotion_count[emotion] += 1

            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            cv2.putText(frame, emotion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)

            # Emotion % bar
            for i, (emo, value) in enumerate(emotion_count.items()):
                percentage = int(value / (sum(emotion_count.values())+1) * 100)
                cv2.putText(frame, f"{emo}: {percentage}%", (10, 20 + i * 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            speak(emotion)
            log_emotion(emotion)

        cv2.imshow("Face Emotion Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# GUI
root = tk.Tk()
root.title("AI Face Emotion Detector")
root.geometry("350x250")

tk.Label(root, text="AI Emotion Detector", font=("Arial", 18)).pack(pady=15)

tk.Button(root, text="Start Emotion Detector", command=start_camera, width=25, bg="green", fg="white").pack(pady=10)
tk.Button(root, text="Quit", command=root.quit, width=25, bg="red", fg="white").pack(pady=10)

root.mainloop()