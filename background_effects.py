import random
import cv2
import numpy as np
from PIL import Image, ImageSequence

smile_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_smile.xml")


def overlay_png(frame, sprite, x, y):
    h, w = sprite.shape[:2]
    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + w, frame.shape[1]), min(y + h, frame.shape[0])
    if x1 >= x2 or y1 >= y2:
        return
    s = sprite[y1 - y:y2 - y, x1 - x:x2 - x]
    roi = frame[y1:y2, x1:x2]
    if s.shape[2] == 4:
        a = s[:, :, 3:4] / 255.0
        roi[:] = (a * s[:, :, :3] + (1 - a) * roi).astype(np.uint8)
    else:
        roi[:] = s


class BackgroundEffect:
    """Neige qui tombe + papillons animés qui traversent de droite à gauche."""

    def __init__(self, sprite_path="filtres/papillon.gif", n_flakes=120):
        self.sprites = self._load_sprites(sprite_path)
        self.flakes = []
        self.crossers = []
        self.n_flakes = n_flakes
        self.prev_center = None
        self.active_frames = 0

    def _load_sprites(self, path, size=(80, 60)):
        """Charge toutes les frames d'un GIF animé en BGRA."""
        sprites = []
        try:
            img = Image.open(path)
            for frame in ImageSequence.Iterator(img):
                rgba = frame.convert("RGBA").resize(size, Image.LANCZOS)
                bgra = cv2.cvtColor(np.array(rgba), cv2.COLOR_RGBA2BGRA)
                sprites.append(bgra)
        except (OSError, IOError):
            pass
        return sprites

    def detect_trigger(self, frame, gray, faces):
        triggered = False
        for (x, y, w, h) in faces:
            roi = gray[y + h // 2:y + h, x:x + w]
            smiles = smile_cascade.detectMultiScale(roi, 1.7, 25)
            if len(smiles) > 0:
                triggered = True
            c = (x + w // 2, y + h // 2)
            if self.prev_center is not None:
                dx = abs(c[0] - self.prev_center[0])
                dy = abs(c[1] - self.prev_center[1])
                if dx + dy > 25:
                    triggered = True
            self.prev_center = c
        if triggered:
            self.active_frames = 60
        return self.active_frames > 0

    def _spawn(self, w, h):
        while len(self.flakes) < self.n_flakes:
            self.flakes.append([random.randint(0, w), random.randint(-h, 0),
                                random.randint(2, 5), random.randint(2, 6)])
        if self.sprites and random.random() < 0.02:
            # [x, y, vitesse, index de frame GIF propre au papillon]
            self.crossers.append([w, random.randint(0, h - 60),
                                  random.randint(4, 9),
                                  random.randint(0, len(self.sprites) - 1)])

    def apply(self, frame, faces, gray=None):
        """Met à jour et dessine la neige et les papillons.

        L'effet ne dure que tant que self.active_frames > 0 : quand il
        s'arrête, la neige et les papillons disparaissent (listes vidées).
        Le paramètre gray est optionnel (compatibilité avec main.py).
        """
        h, w = frame.shape[:2]
        if gray is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.detect_trigger(frame, gray, faces)

        if self.active_frames > 0:
            self.active_frames -= 1
            self._spawn(w, h)

            # --- Neige : mise à jour puis dessin ---
            for f in self.flakes:
                f[1] += f[3]
                f[0] += random.randint(-1, 1)
                if f[1] > h:
                    f[0], f[1] = random.randint(0, w), 0
                cv2.circle(frame, (f[0], f[1]), f[2], (255, 255, 255), -1)

            # --- Papillons : seulement si le GIF a pu être chargé ---
            if self.sprites:
                for c in self.crossers[:]:
                    c[0] -= c[2]
                    if c[0] < -80:
                        self.crossers.remove(c)
                    else:
                        # chaque papillon avance SA propre frame du GIF
                        sprite = self.sprites[c[3]]
                        c[3] = (c[3] + 1) % len(self.sprites)
                        overlay_png(frame, sprite, c[0], c[1])
        else:
            # Effet terminé : la neige et les papillons disparaissent
            self.flakes.clear()
            self.crossers.clear()

        return frame
