import ctypes
import math
import os
import threading
import time
import urllib.request
from ctypes import wintypes

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from pynput.keyboard import Controller, Key


MODE = "tap"
# urutan: jempol, telunjuk, tengah, manis, kelingking (hijau, merah, kuning, biru, oranye)
KEYS = list("asjkl") if MODE == "tap" else list("12345")
COLORS = [(0, 160, 0), (0, 0, 255), (0, 220, 255), (255, 140, 0), (0, 110, 255)]  # BGR
STRUM_KEY = Key.enter
CHORD_WINDOW = 0.03                # detik, menunggu jari lain agar chord dihitung 1 strum
CURL_RATIO = 0.95                  # makin kecil = jari harus makin menekuk
THUMB_RATIO = 1.28                 # ambang jempol (naikkan kalau jempol susah terdeteksi)
STRUM_SPEED = 1.6                  # hanya untuk MODE = "manual"
CAM_W, CAM_H, CAM_FPS = 640, 480, 60
WINDOW = "Guitar Flash Fingers (q = keluar)"

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")

kb = Controller()


class Cam:
    """Thread kamera agar selalu dapat frame terbaru (latensi rendah)."""

    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Kamera tidak bisa dibuka (cek koneksi / izin kamera).")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        self.cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame, self.on = None, True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.on:
            ok, f = self.cap.read()
            if ok:
                self.frame = f
            else:
                time.sleep(0.005)

    def stop(self):
        self.on = False
        self.thread.join(timeout=1)   # tunggu read() selesai sebelum release
        self.cap.release()


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def curled(lm):

    out = [dist(lm[4], lm[9]) < THUMB_RATIO * dist(lm[5], lm[9])]
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        out.append(dist(lm[tip], lm[0]) < CURL_RATIO * dist(lm[pip], lm[0]))
    return out


def tap(key):
    kb.press(key)
    kb.release(key)


def release_all(held):
    for i in range(5):
        if held[i]:
            kb.release(KEYS[i])
            held[i] = False


def draw_keys(frame, lm, held):
 
    h, w = frame.shape[:2]
    for i, (key, color) in enumerate(zip(KEYS, COLORS)):
        x0, x1 = i * w // 5 + 6, (i + 1) * w // 5 - 6
        cv2.rectangle(frame, (x0, h - 60), (x1, h - 8), color, -1 if held[i] else 3)
        cv2.putText(frame, key.upper(), ((x0 + x1) // 2 - 12, h - 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
        if lm is not None:
            tip = lm[4 * (i + 1)]
            x, y = int(tip.x * w), int(tip.y * h)
            cv2.circle(frame, (x, y), 17, color, -1)
            cv2.putText(frame, key.upper(), (x - 9, y + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def open_window():
    """Jendela kamera di setengah kanan layar; bisa di-resize / Windows Snap."""
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    if os.name == "nt":
        area = wintypes.RECT()
        ctypes.windll.user32.SystemParametersInfoW(0x30, 0, ctypes.byref(area), 0)
        half = (area.right - area.left) // 2
        cv2.resizeWindow(WINDOW, half, half * CAM_H // CAM_W)
        cv2.moveWindow(WINDOW, area.left + half, area.top)


def ensure_model():
    """Unduh model deteksi tangan sekali saja."""
    if os.path.exists(MODEL_PATH):
        return
    print("Mengunduh model hand_landmarker.task ...")
    tmp = MODEL_PATH + ".part"
    urllib.request.urlretrieve(MODEL_URL, tmp)
    os.replace(tmp, MODEL_PATH)


def draw_hand(frame, lm):
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
    for c in vision.HandLandmarksConnections.HAND_CONNECTIONS:
        cv2.line(frame, pts[c.start], pts[c.end], (255, 255, 255), 2)
    for pt in pts:
        cv2.circle(frame, pt, 4, (0, 0, 255), -1)


def main():
    ensure_model()
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.5)

    cam = Cam()
    open_window()
    held = [False] * 5
    strum_at = None            # waktu strum terjadwal (MODE = "auto")
    prev_y = prev_t = None
    last_strum = 0.0
    last_frame = None
    last_ts = -1

    try:
        with vision.HandLandmarker.create_from_options(options) as hands:
            while True:
                # kirim strum setelah jendela chord lewat
                if strum_at is not None and time.perf_counter() >= strum_at:
                    tap(STRUM_KEY)
                    strum_at = None

                raw = cam.frame
                if raw is None or raw is last_frame:   # tunggu frame baru
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    continue
                last_frame = raw
                frame = cv2.flip(raw, 1)
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                now = time.perf_counter()
                last_ts = max(int(now * 1000), last_ts + 1)   # timestamp harus naik
                res = hands.detect_for_video(image, last_ts)
                fret_seen = strum_seen = False
                fret_lm = None

                for lm, hd in zip(res.hand_landmarks, res.handedness):
                    label = hd[0].category_name
                    draw_hand(frame, lm)

                    if MODE != "manual" or label == "Left":
                        if fret_seen:      # pakai satu tangan saja untuk fret
                            continue
                        fret_seen = True
                        fret_lm = lm
                        states = curled(lm)
                        for i, s in enumerate(states):
                            if s and not held[i]:
                                kb.press(KEYS[i])
                                held[i] = True
                                if MODE == "auto" and strum_at is None:
                                    strum_at = now + CHORD_WINDOW
                            elif not s and held[i]:
                                kb.release(KEYS[i])
                                held[i] = False
                    else:                  # tangan kanan: strum manual
                        strum_seen = True
                        y, size = lm[9].y, max(dist(lm[0], lm[9]), 1e-3)
                        if prev_y is not None:
                            vy = (y - prev_y) / (now - prev_t) / size
                            if abs(vy) > STRUM_SPEED and now - last_strum > 0.08:
                                tap(Key.down if vy > 0 else Key.up)
                                last_strum = now
                        prev_y, prev_t = y, now

                if not strum_seen:
                    prev_y = prev_t = None

                if not fret_seen:          # tangan hilang -> lepas semua tombol
                    release_all(held)

                draw_keys(frame, fret_lm, held)
                cv2.imshow(WINDOW, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:                               # jangan sampai tombol tertinggal ditekan
        release_all(held)
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()