import cv2
import mediapipe as mp
import numpy as np

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
print("Camera opened:", cap.isOpened())

cv2.namedWindow("Air Drawing AR", cv2.WINDOW_NORMAL)

canvas = None
prev_x, prev_y = 0, 0

# Drawing settings
color = (0, 255, 255)  # default yellow
brush_thickness = 5
eraser_thickness = 50
smoothening = 7

def fingers_up(hand):
    tips = [8, 12]
    fingers = []

    for tip in tips:
        if hand.landmark[tip].y < hand.landmark[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)
    return fingers  # [index, middle]

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)

    # Create canvas
    if canvas is None:
        canvas = np.zeros_like(img)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    # Top color bar
    cv2.rectangle(img, (0, 0), (640, 80), (50, 50, 50), -1)
    cv2.rectangle(img, (10, 10), (110, 70), (0, 0, 255), -1)     # Red
    cv2.rectangle(img, (130, 10), (230, 70), (0, 255, 0), -1)    # Green
    cv2.rectangle(img, (250, 10), (350, 70), (255, 0, 0), -1)    # Blue
    cv2.rectangle(img, (370, 10), (470, 70), (0, 0, 0), -1)      # Eraser

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

            h, w, _ = img.shape

            x = int(handLms.landmark[8].x * w)
            y = int(handLms.landmark[8].y * h)

            # Smooth movement
            curr_x = prev_x + (x - prev_x) // smoothening
            curr_y = prev_y + (y - prev_y) // smoothening

            fingers = fingers_up(handLms)

            # ✌️ Selection Mode
            if fingers[0] == 1 and fingers[1] == 1:
                prev_x, prev_y = 0, 0

                if y < 80:
                    if 10 < x < 110:
                        color = (0, 0, 255)
                    elif 130 < x < 230:
                        color = (0, 255, 0)
                    elif 250 < x < 350:
                        color = (255, 0, 0)
                    elif 370 < x < 470:
                        color = (0, 0, 0)

            # ☝️ Drawing Mode
            elif fingers[0] == 1 and fingers[1] == 0:

                # Reset if starting new line
                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = curr_x, curr_y

                # Prevent long unwanted lines
                if abs(curr_x - prev_x) > 50 or abs(curr_y - prev_y) > 50:
                    prev_x, prev_y = curr_x, curr_y

                thickness = eraser_thickness if color == (0, 0, 0) else brush_thickness

                cv2.line(canvas, (prev_x, prev_y), (curr_x, curr_y), color, thickness)
                prev_x, prev_y = curr_x, curr_y

    else:
        # Reset when hand disappears
        prev_x, prev_y = 0, 0

    # Merge canvas
    img = cv2.add(img, canvas)

    cv2.imshow("Air Drawing AR", img)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()