"""
Guided recording session for four test phrases:
    one two three | hello | yes | no
Each round records every phrase once, in random order (this avoids recording all of one word and
then all of the next, which can let the model learn the session instead of the word).

Saves recordings/<label>_01.csv, <label>_02.csv, ... with columns x_g, y_g, z_g.
Needs adxl345_stream.ino on the Arduino. Close the Arduino Serial Monitor first.
Install: pip install pyserial

Stop at any time with Ctrl+C (everything recorded so far is already saved).
"""

import csv
import os
import random
import time
from datetime import datetime

import serial

try:
    import winsound                     # beeps on Windows
except ImportError:
    winsound = None

# ===== Edit these =====
PORT = "COM4"                           # your Arduino port
BAUD = 250000                           # must match the Arduino sketch
FS = 800                                # samples per second (must match the sketch)
DURATION = 4.0                          # seconds recorded each time
ROUNDS = 10                             # recordings per phrase in this session
OUT_DIR = "recordings_4words"           # new folder, so it stays separate from your old data
RECORD_SILENCE = False                  # True = also record one silent clip per round
# ======================

# file label -> what you say
PHRASES = {
    "onetwothree": "one two three",
    "hello": "hello",
    "yes": "yes",
    "no": "no",
}

COUNTS_PER_G = 256.0


def beep(freq=1000, ms=150):
    if winsound:
        winsound.Beep(freq, ms)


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


def record(ser, seconds):
    ser.reset_input_buffer()
    buf = b""
    end = time.time() + seconds
    while time.time() < end:
        buf += ser.read(ser.in_waiting or 1)
    rows = []
    for line in buf.split(b"\n")[1:-1]:
        parts = line.strip().split(b",")
        if len(parts) != 3:
            continue
        try:
            rows.append(tuple(int(p) for p in parts))
        except ValueError:
            continue
    return rows


def save_csv(label, rows):
    os.makedirs(OUT_DIR, exist_ok=True)
    n = 1
    while os.path.exists(os.path.join(OUT_DIR, "%s_%02d.csv" % (label, n))):
        n += 1
    path = os.path.join(OUT_DIR, "%s_%02d.csv" % (label, n))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x_g", "y_g", "z_g"])
        for x, y, z in rows:
            w.writerow(["%.5f" % (x / COUNTS_PER_G), "%.5f" % (y / COUNTS_PER_G), "%.5f" % (z / COUNTS_PER_G)])
    with open(os.path.join(OUT_DIR, "session_log.txt"), "a") as log:
        log.write("%s,%s\n" % (datetime.now().isoformat(timespec="seconds"), os.path.basename(path)))
    return path


def main():
    ser = open_arduino()
    labels = list(PHRASES)
    if RECORD_SILENCE:
        labels.append("silence")
    total = ROUNDS * len(labels)
    print("Connected. Saving to '%s'. %d recordings in %d rounds.\n" % (OUT_DIR, total, ROUNDS))
    print("Tips: keep the sensor in the same place, sit still, start speaking about half a second")
    print("after GO, and say each phrase at the same speed and loudness every time.\n")

    done = 0
    try:
        for r in range(1, ROUNDS + 1):
            input("Round %d of %d: press Enter when ready..." % (r, ROUNDS))
            order = labels[:]
            random.shuffle(order)
            for label in order:
                phrase = PHRASES.get(label, "(stay silent)")
                print("\nNext: %s" % phrase.upper())
                time.sleep(1.5)
                for s in (2, 1):
                    print("  %d..." % s)
                    time.sleep(1)
                beep()
                print("  GO: %s" % phrase)
                rows = record(ser, DURATION)
                beep(600, 150)
                if len(rows) < 0.9 * FS * DURATION:
                    print("  WARNING: only %d samples (expected about %d). Some data was lost."
                          % (len(rows), FS * DURATION))
                path = save_csv(label, rows)
                done += 1
                print("  Saved %s (%d of %d)" % (path, done, total))
        print("\nSession finished.")
    except KeyboardInterrupt:
        print("\nStopped early. %d recordings were saved." % done)
    finally:
        ser.close()


if __name__ == "__main__":
    main()
