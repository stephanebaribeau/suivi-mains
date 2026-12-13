import time
import math
import cv2
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from collections import deque

INDEX_CAMERA = 0
CAMERA_BACKEND = cv2.CAP_DSHOW
MAX_FAILED_READS = 30 # consecutive failed reads before reconnectings
MAX_RECONNECTS = 3 # consecutive failed reconnections before stop

MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"
LANDMARK_COLOR = (0,0,255) #RED
LANDMARK_RADIUS = 5
BONE_COLOR = (0,255,0)
BONE_THICKNESS = 2
LABEL_COLOR = (255, 255,255)
LINK_COLOR = (255, 255, 255)
DASH_LENGTH = 10
GAP_LENGTH = 8
SHOW_LANDMARK_IDS = False
WRIST = 0
INDEX_TIP = 8
SPEED_SMOOTHING = 0.2 
TRAIL_TIMEOUT = 0.5
TRAIL_MAX_THICKNESS = 8
TRAIL_COLOR = (255, 200, 0)
TRAIL_LENGTH = 30
TRACKED_POINT = INDEX_TIP

HAND_CONNECTIONS = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index finger
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle finger
    (9, 10), (10, 11), (11, 12),
    # Ring finger
    (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm
    (5, 9), (9, 13), (13, 17),
]

TRAIL_LENGTH = 30
trail = deque(maxlen=TRAIL_LENGTH)

def update_trail(trails, speeds, label, point, now):
    trail = trails.setdefault(label, deque(maxlen=TRAIL_LENGTH))

    if not trail:
        speeds[label] = 0.0
    else:
        last_x, last_y, last_time = trail[-1]
        elapsed = now-last_time
        if elapsed > 0:
            instant_speed = math.hypot(point[0] - last_x, point[1] - last_y) / elapsed
            speeds[label] += SPEED_SMOOTHING * (instant_speed - speeds[label])

    trail.append((point[0], point[1], now))


def remove_stale_trails(trails, speeds, now):
    for label in list(trails):
        last_time = trails[label][-1][2]
        if now-last_time > TRAIL_TIMEOUT:
            del trails[label]
            speeds.pop(label, None)

def draw_trail(frame, trail):
    count = len(trail)
    for i in range(1, count):
        thickness = max(1, int(TRAIL_MAX_THICKNESS * i / count))
        start = trail[i-1][:2]
        end = trail[i][:2]
        cv2.line(frame, start, end, TRAIL_COLOR, thickness, cv2.LINE_AA)


def to_pixels(frame, hand_landmarks):
    """ Convert normalized landmark coordinates (0-1) to pixel coordinates. """
    height, width = frame.shape[:2]
    return [(int(lm.x * width), int(lm.y * height)) for lm in hand_landmarks]

def create_hand_landmarker():
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    return vision.HandLandmarker.create_from_options(options)

def draw_hand(frame, points):
    #Draw bones first...
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], BONE_COLOR, BONE_THICKNESS, cv2.LINE_AA)

    # ... then joints on top
    for point in points:
        cv2.circle(frame, point, LANDMARK_RADIUS, LANDMARK_COLOR, -1, cv2.LINE_AA)

    if SHOW_LANDMARK_IDS:
        for index, (x,y) in enumerate(points):
            cv2.putText(frame, str(index), (x+6, y-6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1, cv2.LINE_AA)


def draw_hand_label(frame, points, label):
    x, y = points[WRIST]
    cv2.putText(frame, label, (x-20, y+25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, LABEL_COLOR, 2, cv2.LINE_AA)

def draw_dashed_line(frame, start, end, color, thickness=2):
    x1, y1 = start
    x2, y2 = end
    length = math.hypot(x2-x1, y2-y1)
    if length == 0:
        return

    # Walk along the line and draw a short segment every (dash + gap) pixels
    for offset in range(0, int(length), DASH_LENGTH + GAP_LENGTH):
        t1 = offset / length
        t2 = min(offset + DASH_LENGTH, length) / length
        p1 = (int(x1 + (x2-x1) * t1), int(y1 + (y2-y1) * t1))
        p2 = (int(x1 + (x2-x1) * t2), int(y1 + (y2-y1) * t2))
        cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)

def draw_hands_link(frame, points_a, points_b):
    tip_a = points_a[INDEX_TIP]
    tip_b = points_b[INDEX_TIP]
    draw_dashed_line(frame, tip_a, tip_b, LINK_COLOR)

    distance = math.hypot(tip_b[0] - tip_a[0], tip_b[1] - tip_a[1])
    middle = ((tip_a[0] + tip_b[0]) // 2, (tip_a[1] + tip_b[1]) // 2-10)
    cv2.putText(frame, f"{distance:.0f} px", middle, cv2.FONT_HERSHEY_SIMPLEX, 0.6, LINK_COLOR, 2, cv2.LINE_AA)



def open_camera():
    camera = cv2.VideoCapture(INDEX_CAMERA, CAMERA_BACKEND)
    if not camera.isOpened():
        camera.release()
        return None
    return camera

def main():
    if not MODEL_PATH.exists():
        print(f"Model not found: {MODEL_PATH}")
        print("See the README for download instructions.")
        return


    # Ouvrir la Webcam
    camera = open_camera()
    if camera is None:
        print("Impossible d'ouvrir la Webcam")
        return

    landmarker = create_hand_landmarker()
    start_time = time.time()
    temps_precedent = time.time()
    failed_reads = 0
    reconnects = 0
    trails = {}
    speeds = {}

    # Boucle principal
    while True:
        ok, image = camera.read()
        if not ok:
            failed_reads += 1
            if failed_reads < MAX_FAILED_READS:
                time.sleep(0.01)
                continue

            # Too many failures in a row
            if reconnects >= MAX_RECONNECTS:
                print("Impossible de lire une image de la Webcam.")
                break

            reconnects += 1
            print(f"Webcam stopped responding, reconnectings ({reconnects} / {MAX_RECONNECTS}),,,")
            camera.release()
            time.sleep(1)
            camera = open_camera()
            if camera is None:
                print("Count not reopen the webcam. Existing.")
                break
            failed_reads = 0
            continue

        failed_reads = 0
        reconnects = 0

        # Effet miroir
        image = cv2.flip(image, 1)

        # Detect hand landmarks
        rgb_frame = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int((time.time() - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        maintenant = time.time()
        hands = []

        for hand_landmarks, handedness in zip(result.hand_landmarks, result.handedness):
            label = handedness[0].category_name
            points = to_pixels(image, hand_landmarks)
            update_trail(trails, speeds, label, points[TRACKED_POINT], maintenant)
            hands.append((label, points))

        remove_stale_trails(trails, speeds, maintenant)

        for trail in trails.values():
            draw_trail(image, trail)

        for label, points in hands:
            draw_hand(image, points)
            draw_hand_label(image, points, f"{label} | {speeds.get(label, 0):.0f} px/s")

        if len(hands) == 2:
               draw_hands_link(image, hands[0][1], hands[1][1])

        # Calcul des FPS
        
        fps = 1 / max(maintenant - temps_precedent, 1e-6)
        temps_precedent = maintenant
        cv2.putText(image, f"FPS: {fps:.0f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        #5 Afficher l'image
        cv2.imshow("Suivi des mains", image)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    
    # Libérer la Webcam et fermer la fenêtre
    landmarker.close()
    if camera is not None:
        camera.release()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
