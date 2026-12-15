from pathlib import Path

import cv2
import numpy as np


ZONES = {
    # Tête (chapeaux et oreilles sur la tête)
    "chapeau_cowboy_bandana.png": "tete",
    "chapeau_cowboy_marron.png": "tete",
    "chapeau_fedora_marron.png": "tete",
    "chapeau_haut_de_forme_noir.png": "tete",
    "chapeau_leprechaun_vert.png": "tete",
    "chapeau_paille_cowboy.png": "tete",
    "oreilles_chat_marron.png": "tete",
    "oreilles_chat_noir_clochette.png": "tete",
    # Yeux
    "sunglasses.png": "yeux",
    # Nez
    "nez_clown_rouge.png": "nez",
    # Bouche
    "bouche_pop_art_1.png": "bouche",
    "bouche_pop_art_2.png": "bouche",
    "bouche_rouge_ouverte.png": "bouche",
    "bouche_sourire_cartoon.png": "bouche",
    "bouche_sourire_dents.png": "bouche",
    # Moustache
    "moustache_longue.png": "moustache",
    "moustache_vintage.png": "moustache",
    # Menton / Barbe
    "barbe_moustache_realiste.png": "menton",
    # Oreilles
    "boucles_oreilles_dorees.png": "oreilles_paire",
    "oreille_humaine.png": "oreilles",
    # Visage complet
    "lapin_oreilles_nez.png": "visage",
    "lunettes_nez_moustache.png": "visage",
    "masque_chien.png": "visage",
    "visage_chat.png": "visage",
}


def overlay_image(frame, img, x, y, w, h):
    if w <= 0 or h <= 0:
        return

    resized = cv2.resize(img, (w, h))

    fh, fw = frame.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(fw, x + w), min(fh, y + h)
    if x1 >= x2 or y1 >= y2:
        return

    crop = resized[y1 - y:y2 - y, x1 - x:x2 - x]

    if crop.shape[2] == 4:
        alpha = crop[:, :, 3] / 255.0
        for c in range(3):
            frame[y1:y2, x1:x2, c] = (
                alpha * crop[:, :, c] + (1 - alpha) * frame[y1:y2, x1:x2, c]
            )
    else:
        frame[y1:y2, x1:x2] = crop


def appliquer_filtre(frame, img, zone, x, y, w, h):
    ih, iw = img.shape[:2]
    ratio = ih / iw

    if zone == "tete":
        wf = int(w * 1.1)
        hf = int(wf * ratio)
        xf = x - int(w * 0.05)
        yf = y - int(hf * 0.75)
        overlay_image(frame, img, xf, yf, wf, hf)

    elif zone == "yeux":
        wf = int(w * 0.8)
        hf = int(wf * ratio)
        xf = x + int(w * 0.1)
        yf = y + int(h * 0.25)
        overlay_image(frame, img, xf, yf, wf, hf)

    elif zone == "nez":
        wf = int(w * 0.28)
        hf = int(wf * ratio)
        xf = x + int(w * 0.36)
        yf = y + int(h * 0.42)
        overlay_image(frame, img, xf, yf, wf, hf)

    elif zone == "moustache":
        wf = int(w * 0.5)
        hf = int(wf * ratio)
        xf = x + int(w * 0.25)
        yf = y + int(h * 0.58)
        overlay_image(frame, img, xf, yf, wf, hf)

    elif zone == "bouche":
        wf = int(w * 0.44)
        hf = int(wf * ratio)
        xf = x + int(w * 0.28)
        yf = y + int(h * 0.68)
        overlay_image(frame, img, xf, yf, wf, hf)

    elif zone == "menton":
        wf = int(w * 0.85)
        hf = int(wf * ratio)
        xf = x + int(w * 0.075)
        yf = y + int(h * 0.55)
        overlay_image(frame, img, xf, yf, wf, hf)

    elif zone == "oreilles":
        wf = int(w * 0.2)
        hf = int(wf * ratio)
        overlay_image(frame, img, x - int(wf * 0.7), y + int(h * 0.3), wf, hf)
        overlay_image(frame, cv2.flip(img, 1), x + w - int(wf * 0.3), y + int(h * 0.3), wf, hf)

    elif zone == "oreilles_paire":
        wf = int(w * 1.15)
        hf = int(wf * ratio)
        xf = x - int(w * 0.075)
        yf = y + int(h * 0.45)
        overlay_image(frame, img, xf, yf, wf, hf)

    else:  # visage
        wf = w
        hf = int(wf * ratio)
        overlay_image(frame, img, x, y, wf, hf)


# ---------------------------------------------------------------------------
# Partie B : fonctions appelées par main.py (menu) pour le traitement du visage
# ---------------------------------------------------------------------------

FILTRES_DIR = Path(__file__).resolve().parent / "filtres"

# Cascades Haar utilisées pour trouver les éléments du visage
# (cherchées DANS la zone de chaque visage détecté)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml")
smile_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_smile.xml")

# Matrice de transformation pour le filtre sépia (ordre B,G,R)
SEPIA = np.array([
    [0.272, 0.534, 0.131],
    [0.349, 0.686, 0.168],
    [0.393, 0.769, 0.189],
], dtype=np.float32)

# Masques entiers du visage pour l'incrustation (touche 2)
MASQUES_VISAGE = ["masque_chien.png", "visage_chat.png",
                  "lapin_oreilles_nez.png"]
_MASQUE_CACHE = {}


def charger_image(nom):
    """Charge un PNG (avec canal alpha) depuis filtres/, avec cache."""
    if nom not in _MASQUE_CACHE:
        chemin = FILTRES_DIR / nom
        _MASQUE_CACHE[nom] = cv2.imread(str(chemin), cv2.IMREAD_UNCHANGED)
        if _MASQUE_CACHE[nom] is None:
            print(f"[avertissement] image introuvable : {chemin}")
    return _MASQUE_CACHE[nom]


def apply_filter(frame):
    """Touche 1 : filtre sépia + léger renforcement du contraste."""

    sepia = cv2.transform(frame, SEPIA)
    # convertScaleAbs resature et applique contraste (+vive) et luminosité
    return cv2.convertScaleAbs(sepia, alpha=1.1, beta=5)


_idx_masque = 0  # compteur pour changer de masque toutes les ~30 frames


def apply_face_overlay(frame, faces):
    """Touche 2 : incruste un masque sur le visage, redimensionné à sa taille.
    Le masque change toutes les 30 frames pour en montrer plusieurs."""

    global _idx_masque
    if len(faces) == 0:
        return frame

    img = charger_image(MASQUES_VISAGE[(_idx_masque // 30) % len(MASQUES_VISAGE)])
    if img is None:
        return frame

    for (x, y, w, h) in faces:
        appliquer_filtre(frame, img, "visage", x, y, w, h)

    _idx_masque += 1
    return frame


def apply_features_overlay(frame, faces, gray=None):
    """Touche 3 : incruste lunettes et moustache sur les yeux et la bouche.
    Les cascades Haar eye et smile sont cherchées dans la zone du visage."""

    if len(faces) == 0:
        return frame

    if gray is None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lunettes = charger_image("sunglasses.png")
    moustache = charger_image("moustache_longue.png")

    for (x, y, w, h) in faces:
        rx, ry, rw, rh = x, y, w, h  # zone du visage courant

        # --- Yeux : cascade cherchée dans la moitié haute du visage ---
        roi_yeux = gray[ry:ry + rh // 2, rx:rx + rw]
        yeux = eye_cascade.detectMultiScale(
            roi_yeux, 1.1, 5, minSize=(max(rw // 12, 4), max(rw // 12, 4)))
        if lunettes is not None and len(yeux) >= 2:
            gauche = min(yeux, key=lambda e: e[0])
            droite = max(yeux, key=lambda e: e[0])
            # centre entre les deux yeux, dans les coordonnées du frame
            gx = rx + gauche[0]
            dx = rx + droite[0] + droite[2]
            cy = ry + (gauche[1] + gauche[3] // 2)
            centre = (gx + dx) // 2
            w_lunettes = int((dx - gx) * 1.8)
            h_lunettes = int(w_lunettes * lunettes.shape[0] / lunettes.shape[1])
            overlay_image(frame, lunettes,
                          centre - w_lunettes // 2, cy - h_lunettes // 2,
                          w_lunettes, h_lunettes)

        # --- Bouche : cascade smile cherchée dans la moitié basse ---
        roi_bouche = gray[ry + rh // 2:ry + rh, rx:rx + rw]
        sourires = smile_cascade.detectMultiScale(
            roi_bouche, 1.7, 15, minSize=(max(rw // 10, 4), max(rh // 20, 4)))
        if moustache is not None and len(sourires) > 0:
            sx, sy, sw, sh = sourires[0]
            cx = rx + sx + sw // 2
            cy2 = ry + rh // 2 + sy + int(sh * 0.3)
            w_mou = int(sw * 2.2)
            h_mou = int(w_mou * moustache.shape[0] / moustache.shape[1])
            overlay_image(frame, moustache,
                          cx - w_mou // 2, cy2 - h_mou // 2,
                          w_mou, h_mou)

    return frame
