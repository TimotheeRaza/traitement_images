import cv2


class Menu:
    def __init__(self):
        self.options = {
            ord("1"): ["1: Filtre", False],
            ord("2"): ["2: Image visage", False],
            ord("3"): ["3: Yeux/bouche/nez", False],
            ord("4"): ["4: Fond interactif", False],
        }

    def is_on(self, key_char):
        return self.options[ord(key_char)][1]

    def handle_key(self, key):
        if key in self.options:
            self.options[key][1] = not self.options[key][1]

    def draw(self, frame):
        y = 25
        for label, on in self.options.values():
            color = (0, 255, 0) if on else (0, 0, 255)
            cv2.putText(frame, f"{label} [{'ON' if on else 'OFF'}]",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            y += 25
        cv2.putText(frame, "q: quitter", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return frame