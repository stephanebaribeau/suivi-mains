import time
import cv2


INDEX_CAMERA = 0

def main():
    # Ouvrir la Webcam
    camera = cv2.VideoCapture(INDEX_CAMERA)
    if not camera.isOpened():
        print("Impossible d'ouvrir la Webcam")
        return

    temps_precedent = time.time()

    # Boucle principal
    while True:
        ok, image = camera.read()
        if not ok:
            print("Impossible de lire une image de la Webcom.")
            break

        # Effet miroir
        image = cv2.flip(image, 1)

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
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
