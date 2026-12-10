import os
import cv2
from face_effects import ZONES, appliquer_filtre


def main():
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    dossier = "filtres"
    fichiers = sorted(f for f in os.listdir(dossier) if f.endswith(".png"))
    if not fichiers:
        return

    filtres = [cv2.imread(os.path.join(dossier, f), cv2.IMREAD_UNCHANGED) for f in fichiers]
    idx = 0

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)  # image en miroir
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))

        nom = fichiers[idx]
        filtre = filtres[idx]
        zone = ZONES.get(nom, "visage")

        for (x, y, w, h) in faces:
            if filtre is not None:
                appliquer_filtre(frame, filtre, zone, x, y, w, h)

        cv2.putText(
            frame,
            f"[{idx + 1}/{len(fichiers)}] {nom} ({zone})",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

        cv2.imshow("Test des filtres", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break
        elif key == ord(" ") or key == ord("n"):
            idx = (idx + 1) % len(fichiers)
        elif key == ord("p"):
            idx = (idx - 1) % len(fichiers)

        cv2.imshow("Masques", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
