import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp

# --- CONFIGURATION ---
MODEL_PATH = 'isl_cnn_model.h5'
CLASS_NAMES_PATH = 'class_names.npy'
IMG_SIZE = 64

# Load the trained model and class names
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
class_names = np.load(CLASS_NAMES_PATH, allow_pickle=True)
print(f"Loaded classes: {class_names}")

# --- INITIALIZE MEDIAPIPE HAND DETECTION ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, 
                       max_num_hands=1, 
                       min_detection_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

# --- VARIABLES FOR SENTENCE FORMATION ---
current_sentence = ""
last_pred_label = ""
stable_counter = 0
STABILITY_THRESHOLD = 15 # Frames to wait before confirming a letter

# --- WEBCAM SETUP ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Webcam started. Show your hand sign.")
print("Press 'q' to quit, 'c' to clear sentence.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Flip for mirror view
    frame = cv2.flip(frame, 1)
    
    # Convert BGR image to RGB for MediaPipe
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process the image to find hands
    results = hands.process(img_rgb)
    
    hand_found = False
    pred_label = ""
    confidence = 0.0
    
    # If a hand is detected
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            hand_found = True
            
            # --- 1. CALCULATE BOUNDING BOX COORDINATES ---
            # Get coordinates of all landmarks
            h, w, c = frame.shape
            x_coords = [lm.x for lm in hand_landmarks.landmark]
            y_coords = [lm.y for lm in hand_landmarks.landmark]
            
            # Find min and max coordinates to form a box
            x_min = int(min(x_coords) * w) - 20
            y_min = int(min(y_coords) * h) - 20
            x_max = int(max(x_coords) * w) + 20
            y_max = int(max(y_coords) * h) + 20
            
            # Ensure box stays within screen limits
            x_min = max(0, x_min)
            y_min = max(0, y_min)
            x_max = min(w, x_max)
            y_max = min(h, y_max)
            
            # Draw the bounding box
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            
            # --- 2. CROP AND PREPROCESS ---
            # Crop only the hand region
            try:
                crop_img = frame[y_min:y_max, x_min:x_max]
                
                if crop_img.size > 0:
                    # Preprocess for CNN
                    crop_rgb = cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB)
                    crop_resized = cv2.resize(crop_rgb, (IMG_SIZE, IMG_SIZE))
                    crop_norm = crop_resized / 255.0
                    input_data = np.expand_dims(crop_norm, axis=0)
                    
                    # --- 3. PREDICTION ---
                    prediction = model.predict(input_data, verbose=0)
                    pred_index = np.argmax(prediction)
                    confidence = np.max(prediction)
                    pred_label = class_names[pred_index]
                    
                    # Draw landmarks on the hand
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            except Exception as e:
                print(f"Error processing crop: {e}")
    
    # --- TEXT GENERATION LOGIC ---
    if hand_found and confidence > 0.7:
        # Stability logic to prevent flickering
        if pred_label == last_pred_label:
            stable_counter += 1
        else:
            stable_counter = 0
            last_pred_label = pred_label
        
        # If the sign is held steady, add to sentence
        if stable_counter == STABILITY_THRESHOLD:
            current_sentence += str(pred_label)
            stable_counter = 0 # Reset counter
    
    # --- DISPLAY OUTPUT ---
    # Show current detected sign
    if hand_found and confidence > 0.7:
        cv2.putText(frame, f"Detected: {pred_label} ({confidence:.2f})", (10, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    else:
        cv2.putText(frame, "Show hand sign...", (10, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    
    # Show generated sentence
    cv2.putText(frame, f"Sentence: {current_sentence}", (10, frame.shape[0] - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    
    cv2.imshow('Sign Language Recognition', frame)
    
    # --- KEYBOARD CONTROLS ---
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        current_sentence = "" # Clear sentence

cap.release()
cv2.destroyAllWindows()