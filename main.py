import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import os
import time
from collections import deque

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Gesture Modules
from gestures.circular_undo_redo import compute_circular_command
from gestures.volume_control import VolumeControl
from gestures.two_hand_zoom import TwoHandZoom
from gestures.swipe_tabs import SwipeTabs
from gestures.Pro_snap import ProSnap
from gestures.copy_paste import CopyPaste
from gestures.screenshot import Screenshot
from gestures.text_joystick import compute_text_joystick


# -------------------- Setup --------------------

pyautogui.PAUSE = 0.01
pyautogui.FAILSAFE = False

dominant_hand = "Right"

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]

# Load Model
script_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(script_dir, 'hand_landmarker.task')

base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)

detector = vision.HandLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)


# -------------------- Initialize Modules --------------------

copy_paste = CopyPaste()
screenshot = Screenshot()
pro_snap = ProSnap()
volume_control = VolumeControl()
two_hand_zoom = TwoHandZoom()
swipe_tabs = SwipeTabs()


# -------------------- State Variables --------------------

position_buffer = deque(maxlen=20)
alpha = 0.7

text_mode = False
peace_counter = 0
PEACE_HOLD_FRAMES = 15

circular_display_text = None
circular_display_timer = 0
DISPLAY_FRAMES = 20

last_joystick_time = 0
JOYSTICK_COOLDOWN = 0.15


# -------------------- Helpers --------------------

class LandmarkWrapper:
    def __init__(self, landmarks):
        self.landmark = landmarks


def draw_hand(image, landmarks):
    h, w, _ = image.shape
    for connection in HAND_CONNECTIONS:
        start, end = connection
        start_pt = (int(landmarks[start].x * w),
                    int(landmarks[start].y * h))
        end_pt = (int(landmarks[end].x * w),
                  int(landmarks[end].y * h))
        cv2.line(image, start_pt, end_pt, (255,255,255), 2)

    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(image, (cx,cy), 4, (0,0,255), -1)


def get_finger_states(landmarks, handedness):
    fingers = []

    if handedness == "Right":
        fingers.append(1 if landmarks[4].x < landmarks[3].x else 0)
    else:
        fingers.append(1 if landmarks[4].x > landmarks[3].x else 0)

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

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    h, w, _ = frame.shape
    hands_data = []
    handedness_list = []
    velocity_x = 0
    velocity_y = 0


    # -------------------- Hand Detection --------------------

    if result.hand_landmarks:

        for idx, lm_list in enumerate(result.hand_landmarks):

            draw_hand(frame, lm_list)

            raw_label = result.handedness[idx][0].category_name
            handedness = "Right" if raw_label == "Left" else "Left"
            handedness_list.append(handedness)

            wrapped = LandmarkWrapper(lm_list)
            fingers = get_finger_states(lm_list, handedness)

            hands_data.append((wrapped, fingers))

            palm_ids = [0,5,9,13,17]
            raw_cx = int(np.mean([lm_list[i].x for i in palm_ids]) * w)
            raw_cy = int(np.mean([lm_list[i].y for i in palm_ids]) * h)

            if len(position_buffer) > 0:
                prev_x, prev_y = position_buffer[-1]
                cx = int(alpha * prev_x + (1-alpha) * raw_cx)
                cy = int(alpha * prev_y + (1-alpha) * raw_cy)
            else:
                cx, cy = raw_cx, raw_cy

            position_buffer.append((cx,cy))

            if len(position_buffer) >= 2:
                velocity_x = position_buffer[-1][0] - position_buffer[-2][0]
                velocity_y = position_buffer[-1][1] - position_buffer[-2][1]

            cv2.putText(frame, f"Hand: {handedness}",
                        (10,30 + idx*40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,(0,255,255),2)
    else:
        position_buffer.clear()


    # ==================== GESTURE PRIORITY ====================

    # 1️⃣ Two-Hand Zoom
    if len(hands_data) == 2:
        position_buffer.clear()
        frame, _ = two_hand_zoom.process(frame, hands_data, w, h)

    # 2️⃣ Single Hand
    elif len(hands_data) == 1:

        hand_landmarks, fingers = hands_data[0]
        current_hand = handedness_list[0]

        # -------- NON DOMINANT --------
        if current_hand != dominant_hand:

            frame, snap_action = pro_snap.process(frame, hands_data)

            if snap_action is None:
                frame, _ = volume_control.process(frame,
                                                  hand_landmarks,
                                                  fingers,
                                                  w, h)

        # -------- DOMINANT --------
        else:

            # Peace toggle
            if fingers == [0,1,1,0,0]:
                peace_counter += 1
            else:
                peace_counter = 0

            if peace_counter == PEACE_HOLD_FRAMES:
                text_mode = not text_mode
                peace_counter = 0

            joystick_active = False

            # TEXT MODE
            # TEXT MODE
            if text_mode:
                index_tip = hand_landmarks.landmark[8]
                hx, hy = int(index_tip.x * w), int(index_tip.y * h)
                center = (w//2, h//2)

                direction, speed = compute_text_joystick(hx, hy, center)

                cv2.putText(frame, "TEXT MODE",
                    (w-200,40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,(0,255,0),2)

                if direction != "NONE":
                    now = time.time()
                    if now - last_joystick_time > JOYSTICK_COOLDOWN:

                        key_map = {
                        'UP': 'up',
                        'DOWN': 'down',
                        'LEFT': 'left',
                        'RIGHT': 'right'
                        }

                        arrow_key = key_map[direction]

            # 🔥 Proper selection method for Notepad
                        pyautogui.keyDown('shift')
                        time.sleep(0.03)
                        pyautogui.press(arrow_key)
                        time.sleep(0.03)
                        pyautogui.keyUp('shift')

                        last_joystick_time = now
                        joystick_active = True


            # NORMAL MODE
            if not joystick_active and not text_mode:

                frame, cp_action = copy_paste.process(frame, hands_data)

                if cp_action is None:

                    frame, ss_action = screenshot.process(frame,
                                                          hands_data,
                                                          velocity_y)

                    if ss_action is None:

                        index_tip = hand_landmarks.landmark[8]
                        hx, hy = int(index_tip.x * w), int(index_tip.y * h)
                        center = (w//2, h//2)

                        circular_cmd = compute_circular_command(hx, hy, center)

                        if circular_cmd in ["UNDO","REDO"]:
                            circular_display_text = circular_cmd
                            circular_display_timer = DISPLAY_FRAMES

                        elif circular_display_timer <= 0:
                            frame, _ = swipe_tabs.process(frame,
                                                          hands_data,
                                                          velocity_x)


    # -------------------- Overlay --------------------

    if circular_display_timer > 0 and circular_display_text:
        color = (0,0,255) if circular_display_text == "UNDO" else (0,255,0)
        cv2.putText(frame, circular_display_text,
                    (w//2 - 100,100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5,color,4)
        circular_display_timer -= 1

    cv2.imshow("Gesture Core Engine", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break


cap.release()
cv2.destroyAllWindows()
