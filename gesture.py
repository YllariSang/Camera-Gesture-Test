import cv2
import numpy as np
import subprocess
import time
import os
from sklearn.neighbors import KNeighborsClassifier

os.environ["QT_QPA_PLATFORM"] = "xcb"

cap = cv2.VideoCapture(0)

X_data = []  # Features (Images)
Y_labels = []  # Labels (0 for Fist, 1 for Palm)
knn = None
is_trained = False

current_state = "UNKNOWN"
last_action_time = 0
cooldown_seconds = 1.3

print("Start")
print("--------------------------------------------------")
print("1. Hold a CLOSED FIST in front of the camera and hold down 'F' to capture data.")
print("2. Hold an OPEN PALM in front of the camera and hold down 'P' to capture data.")
print("3. Once you have captured both, press 'T' to instantly train your model.")
print("4. Press 'Q' to quit anytime.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64)) 
    flattened = resized.flatten()  # Convert 2D image into a 1D feature array

    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('f'):
        X_data.append(flattened)
        Y_labels.append(0)
        print(f"Captured Fist Sample #{len(Y_labels)}")
        
    elif key == ord('p'):
        X_data.append(flattened)
        Y_labels.append(1)
        print(f"Captured Palm Sample #{len(Y_labels)}")
        
    elif key == ord('t'):
        if len(set(Y_labels)) < 2:
            print("Error: You must capture at least one Fist (F) and one Palm (P) sample before training!")
        else:
            print("Training AI Model locally...")
            knn = KNeighborsClassifier(n_neighbors=3)
            knn.fit(X_data, Y_labels)
            is_trained = True
            print("Training complete! Running live predictions now.")
            
    elif key == ord('q'):
        break

    detected_gesture = "NONE"

    if is_trained and knn is not None:
        prediction = knn.predict([flattened])[0]
        detected_gesture = "PALM" if prediction == 1 else "FIST"

        now = time.time()
        if now - last_action_time > cooldown_seconds:
            if detected_gesture == "PALM" and current_state != "PAUSED":
                print("Model Match: PALM -> Pausing Music")
                subprocess.run(["playerctl", "pause"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                current_state = "PAUSED"
                last_action_time = now
            elif detected_gesture == "FIST" and current_state != "PLAYING":
                print("Model Match: FIST -> Playing Music")
                subprocess.run(["playerctl", "play"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                current_state = "PLAYING"
                last_action_time = now

    status_text = f"State: {current_state} | AI: {detected_gesture}" if is_trained else "STATUS: NEED DATA (Hold F and P, then tap T)"
    cv2.putText(frame, status_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("CamGest Custom AI Trainer", frame)

cap.release()
cv2.destroyAllWindows()
