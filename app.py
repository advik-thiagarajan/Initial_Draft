import cv2
import base64
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
import mediapipe as mp
import math

app = Flask(__name__)
CORS(app)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.5
)

def get_dist(p1, p2):
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

def analyze_gesture(landmarks):
    # FINGER STATES (Vertical Y-axis check)
    index_open = landmarks[8].y < landmarks[6].y
    middle_open = landmarks[12].y < landmarks[10].y
    ring_open = landmarks[16].y < landmarks[14].y
    pinky_open = landmarks[20].y < landmarks[18].y
    
    # Thumb check: Distance between thumb tip and index base
    thumb_open = get_dist(landmarks[4], landmarks[5]) > 0.06

    # --- EXCLUSIVE PHRASE LOGIC ---

    # 1. I NEED ASSISTANCE: Thumbs Up
    if thumb_open and not index_open and not middle_open and not ring_open and not pinky_open:
        return "I NEED ASSISTANCE"

    # 2. HOW ARE YOU?: Open Flat Hand
    if index_open and middle_open and ring_open and pinky_open and thumb_open:
        return "HOW ARE YOU?"

    # 3. HOPE YOU ARE WELL: Rock On (Thumb, Index, Pinky)
    if thumb_open and index_open and pinky_open and not middle_open and not ring_open:
        return "HOPE YOU ARE WELL"

    return "LISTENING..."

@app.route('/process_frame', methods=['POST'])
def process_frame():
    try:
        data = request.json['image']
        encoded_data = data.split(',')[1]
        nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        
        prediction = "LISTENING..."
        if results.multi_hand_landmarks:
            prediction = analyze_gesture(results.multi_hand_landmarks[0].landmark)
            
        return jsonify({"prediction": prediction})
    except Exception:
        return jsonify({"prediction": "Error"})

if __name__ == '__main__':
    app.run(port=5000, debug=True)