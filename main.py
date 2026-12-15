import cv2
from menu import Menu
from background_effects import BackgroundEffect
import face_effects as fe

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return
    menu = Menu()
    bg = BackgroundEffect()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if menu.is_on("1"):
            frame = fe.apply_filter(frame)
        if menu.is_on("2"):
            frame = fe.apply_face_overlay(frame, faces)
        if menu.is_on("3"):
            frame = fe.apply_features_overlay(frame, faces, gray)
        if menu.is_on("4"):
            frame = bg.apply(frame, faces, gray)

        frame = menu.draw(frame)
        cv2.imshow("Masques", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        menu.handle_key(key)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
