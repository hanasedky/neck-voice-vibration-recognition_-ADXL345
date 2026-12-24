"""
Real-time phrase prediction with the version 2 model (made by train_classifier_v2.py).

Needs in the same folder: model_3words.joblib, train_classifier_v2.py
Arduino must run adxl345_stream.ino. Close the Arduino Serial Monitor first.
Install: pip install pyserial numpy scipy scikit-learn joblib pandas matplotlib
Stop with Ctrl+C.
"""

import time
from collections import deque

import joblib
import numpy as np
import serial
from scipy.signal import butter, sosfilt

from train_classifier_v2 import seg_features, FS, SEG_N, WINDOW, SEG_SECONDS   # same features as training

# ===== Edit these =====
PORT = "COM4"
BAUD = 250000
MODEL_FILE = "model_3words.joblib"
MIN_CONFIDENCE = 0.50      # below this the answer is shown as "unsure" (random forest only)
MIN_CONTRAST = 2.0         # weaker events are ignored (movement, small noises)
# ======================

COUNTS_PER_G = 256.0
CAL_FRAMES = 80            # 2 s of silence for calibration
SKIP_FRAMES = 20           # ignore the first 0.5 s (filter start-up)
QUIET_FRAMES = 32          # 0.8 s of quiet ends a phrase (long enough for the pauses in "one two three")
BUF_N = FS * 6             # keep the last 6 seconds

sos = butter(4, 20, btype="highpass", fs=FS, output="sos")


def open_arduino():
    ser = serial.Serial(PORT, BAUD, timeout=0.05)
    t0 = time.time()
    while time.time() - t0 < 6:
        line = ser.readline().strip()
        if line == b"READY":
            return ser
        if line.startswith(b"ADXL345 not found"):
            raise SystemExit("Sensor not found: check wiring.")
        parts = line.split(b",")
        if len(parts) == 3:
            try:
                [int(p) for p in parts]
                return ser
            except ValueError:
                pass
    raise SystemExit("Nothing received from the Arduino: check the port, baud rate and upload.")


def frame_env(arr):
    mag = np.linalg.norm(arr, axis=1)
    nfr = len(mag) // WINDOW
    return mag[: nfr * WINDOW].reshape(nfr, WINDOW).mean(axis=1)


class Live:
    def __init__(self, model):
        self.model = model
        self.buf = deque(maxlen=BUF_N)
        self.total = 0
        self.zi = np.zeros((sos.shape[0], 2, 3))
        self.raw = []
        self.cal = []
        self.thr = None
        self.active = False
        self.quiet = 0
        self.last_end = 0
        self.bytes = b""

    def feed(self, data):
        self.bytes += data
        *lines, self.bytes = self.bytes.split(b"\n")
        for line in lines:
            parts = line.strip().split(b",")
            if len(parts) != 3:
                continue
            try:
                g = np.array([int(p) for p in parts]) / COUNTS_PER_G
            except ValueError:
                continue
            self.raw.append(g)
            if len(self.raw) == WINDOW:
                frame = np.array(self.raw)
                self.raw = []
                ac, self.zi = sosfilt(sos, frame, axis=0, zi=self.zi)   # remove gravity and slow motion
                self.buf.extend(ac)
                self.total += WINDOW
                self.on_frame(ac)

    def on_frame(self, ac):
        amp = float(np.mean(np.linalg.norm(ac, axis=1)))
        if self.thr is None:                         # calibration
            self.cal.append(amp)
            if len(self.cal) == 1:
                print("Calibrating... stay silent for 2 seconds")
            if len(self.cal) >= CAL_FRAMES:
                self.thr = max(self.cal[SKIP_FRAMES:]) * 1.5 + 0.003
                self.last_end = self.total
                print("Ready (threshold %.4f g). Say yes, no or one two three." % self.thr)
            return

        if amp > self.thr:
            self.quiet = 0
            self.active = True
        elif self.active:
            self.quiet += 1
            if self.quiet >= QUIET_FRAMES:
                self.classify()

    def classify(self):
        self.active = False
        self.quiet = 0
        arr = np.array(self.buf)
        base = self.total - len(arr)
        noise = float(np.median(frame_env(arr)))                 # background level over the buffer
        sub = arr[max(0, self.last_end - base):]                 # only data after the previous phrase
        if len(sub) < SEG_N:
            sub = arr[-SEG_N:] if len(arr) >= SEG_N else np.vstack([np.zeros((SEG_N - len(arr), 3)), arr])

        env = frame_env(sub)
        wf = SEG_N // WINDOW
        scores = np.convolve(env, np.ones(wf), mode="valid")
        s = int(np.argmax(scores))
        seg = sub[s * WINDOW: s * WINDOW + SEG_N]
        contrast = env[s:s + wf].mean() / (noise + 1e-9)
        self.last_end = self.total

        if contrast < MIN_CONTRAST:
            print("(ignored: weak vibration, contrast %.1f)" % contrast)
            return

        x = [seg_features(seg, noise)]
        word = self.model.predict(x)[0]
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(x)[0]
            conf = float(proba.max())
            if conf < MIN_CONFIDENCE:
                print("(unsure: best guess %s, confidence %.0f%%)" % (word, conf * 100))
            else:
                print(">>> %s   (confidence %.0f%%, contrast %.1f)" % (word.upper(), conf * 100, contrast))
        else:
            print(">>> %s   (contrast %.1f)" % (word.upper(), contrast))


def main():
    bundle = joblib.load(MODEL_FILE)
    if bundle.get("feature_version") != 2:
        raise SystemExit("This model was not made by train_classifier_v2.py.")
    if bundle["fs"] != FS or abs(bundle["seg_seconds"] - SEG_SECONDS) > 1e-9:
        raise SystemExit("Model settings (fs / seg_seconds) do not match train_classifier_v2.py.")
    print("Model knows:", ", ".join(bundle["labels"]))

    ser = open_arduino()
    live = Live(bundle["model"])
    try:
        while True:
            data = ser.read(ser.in_waiting or 1)
            if data:
                live.feed(data)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        ser.close()


if __name__ == "__main__":
    main()
