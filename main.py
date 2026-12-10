import cv2


def main():
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    sunglasses = cv2.imread('filtres/sunglasses.png', cv2.IMREAD_UNCHANGED)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)  # image en miroir
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            x_g = x + int(w * 0.075)
            y_g = y + int(h * 0.28)
            w_g = int(w * 0.8)
            h_g = int(w_g * sunglasses.shape[0] / sunglasses.shape[1])

            resized = cv2.resize(sunglasses, (w_g, h_g))

            alpha = resized[:, :, 3] / 255.0
            for c in range(3):
                        frame[y_g:y_g + h_g, x_g:x_g + w_g, c] = (
                            alpha * resized[:, :, c]
                            + (1 - alpha) * frame[y_g:y_g + h_g, x_g:x_g + w_g, c]
                        )
            cv2.imshow("Detection de visage", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                        break

        cv2.imshow("Masques", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
