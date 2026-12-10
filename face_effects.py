import cv2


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
