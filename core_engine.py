import cv2
import mediapipe as mp
import numpy as np
from collections import deque

# -------------------- Setup --------------------

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

position_buffer = deque(maxlen=20)
volume_mode = False


# Smoothing factor
alpha = 0.7


# -------------------- Finger State Function --------------------

def get_finger_states(hand_landmarks, handedness):
    landmarks = hand_landmarks.landmark
    fingers = []

    # Thumb logic depends on hand
    if handedness == "Right":
        fingers.append(1 if landmarks[4].x < landmarks[3].x else 0)
    else:  # Left hand
        fingers.append(1 if landmarks[4].x > landmarks[3].x else 0)

    # Other fingers
    fingers.append(1 if landmarks[8].y < landmarks[6].y else 0)
    fingers.append(1 if landmarks[12].y < landmarks[10].y else 0)
    fingers.append(1 if landmarks[16].y < landmarks[14].y else 0)
    fingers.append(1 if landmarks[20].y < landmarks[18].y else 0)

    return fingers


# -------------------- Main Loop --------------------

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    h, w, _ = frame.shape

    if result.multi_hand_landmarks:
        for idx, hand_landmarks in enumerate(result.multi_hand_landmarks):

            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

            handedness = result.multi_handedness[idx].classification[0].label

            # Finger states
            fingers = get_finger_states(hand_landmarks, handedness)

            # -------------------- Stable Palm Center --------------------
            palm_indices = [0, 5, 9, 13, 17]

            cx = int(np.mean([hand_landmarks.landmark[i].x for i in palm_indices]) * w)
            cy = int(np.mean([hand_landmarks.landmark[i].y for i in palm_indices]) * h)

            # Exponential smoothing
            if len(position_buffer) > 0:
                prev_x, prev_y = position_buffer[-1]
                cx = int(alpha * prev_x + (1 - alpha) * cx)
                cy = int(alpha * prev_y + (1 - alpha) * cy)

            position_buffer.append((cx, cy))

            # Draw center
            cv2.circle(frame, (cx, cy), 8, (0, 0, 255), -1)

            # -------------------- Velocity --------------------
            dx, dy = 0, 0
            if len(position_buffer) >= 2:
                dx = position_buffer[-1][0] - position_buffer[-2][0]
                dy = position_buffer[-1][1] - position_buffer[-2][1]
            # -------------------- Pinch Activation --------------------

            # -------------------- Pinch Activation --------------------

            thumb_tip = hand_landmarks.landmark[4]
            index_tip = hand_landmarks.landmark[8]

            thumb_x, thumb_y = int(thumb_tip.x * w), int(thumb_tip.y * h)
            index_x, index_y = int(index_tip.x * w), int(index_tip.y * h)

            distance = np.sqrt((thumb_x - index_x) ** 2 + (thumb_y - index_y) ** 2)

            thumb_up = fingers[0]
            index_up = fingers[1]
            middle_up = fingers[2]          
            ring_up = fingers[3]
            pinky_up = fingers[4]

            pinch_condition = thumb_up and index_up and not middle_up and not ring_up and not pinky_up

# Enter volume mode
            if pinch_condition and not volume_mode:
                volume_mode = True

# Exit volume mode
            if not pinch_condition and volume_mode:
                volume_mode = False

# Update volume ONLY when in mode
            if volume_mode:
                cv2.line(frame, (thumb_x, thumb_y), (index_x, index_y), (255, 0, 255), 2)

                vol_percent = np.interp(distance, [20, 200], [0, 100])
                vol_percent = int(vol_percent)

                cv2.putText(
                    frame,
                    f"Volume: {vol_percent}%",
                    (10, 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 0),
                    2
                )
            
    

            # -------------------- Display Info --------------------
            cv2.putText(
                frame,
                f"Hand: {handedness}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Fingers: {fingers}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2
            )

            cv2.putText(
                frame,
                f"Velocity dx:{dx} dy:{dy}",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

    cv2.imshow("Gesture Core Engine", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
