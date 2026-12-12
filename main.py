import time
import cv2
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

INDEX_CAMERA = 0
CAMERA_BACKEND = cv2.CAP_DSHOW
MAX_FAILED_READS = 30 # consecutive failed reads before reconnectings
MAX_RECONNECTS = 3 # consecutive failed reconnections before stop

MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"
LANDMARK_COLOR = (0,0,255) #RED
LANDMARK_RADIUS = 5
BONE_COLOR = (0,255,0)
BONE_THICKNESS = 2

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
def create_hand_landmarker():
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    return vision.HandLandmarker.create_from_options(options)

def draw_hand(frame, hand_landmarks):
    height, width = frame.shape[:2]

    points = [(int(lm.x * width), int(lm.y * height)) for lm in hand_landmarks]

    # Draw bones first...
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], BONE_COLOR, BONE_THICKNESS, cv2.LINE_AA)

        # then joints on top
        for point in points:
            cv2.circle(frame, point, LANDMARK_RADIUS, LANDMARK_COLOR, -1, cv2.LINE_AA)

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

        for hand_landmarks in result.hand_landmarks:
            draw_hand(image, hand_landmarks)

        # Calcul des FPS
        maintenant = time.time()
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
