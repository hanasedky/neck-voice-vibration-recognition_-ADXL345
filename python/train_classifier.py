"""
Final version of the word classifier trainer.

Differences from train_classifier.py:
  - Sturdier features: envelope shape, duration, loudness contrast, spectral centroid,
    zero-crossing rate and band energies over time (46 numbers instead of 324)
  - Augmentation: each training recording also contributes copies of its word window shifted by +/-100 ms
    (augmentation is only applied to training folds, never to the recordings being tested)
  - Balanced class weights, three models compared, balanced accuracy reported
  - Lists every missed recording and every suspicious (weak) recording so you can clean the data

Files must be named <label>_<number>.csv with columns x_g, y_g, z_g at FS.
Install: pip install numpy pandas scipy scikit-learn matplotlib joblib
"""

import glob
import os
import re

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, medfilt, sosfiltfilt, spectrogram
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ===== Edit these =====
REC_DIR = "recordings_4words"
FS = 800
SEG_SECONDS = 2.0                    # long enough to hold "one two three"
MODEL_FILE = "model_3words.joblib"
AUG_OFFSETS = [0, -4, -2, 2, 4]      # window shifts in 25 ms frames (0 must stay first)
LOW_CONTRAST = 2.0                   # recordings of words below this are flagged as suspicious
EXCLUDE_LABELS = ["hello"]           # labels to leave out, for example ["silence"]
SKIP_FILES = []                      # bad recordings to leave out, for example ["yes_07.csv", "yes_13.csv"]
DESPIKE = False                      # True = median-filter the envelope to remove one-frame spikes
HOLDOUT_FROM = 21                 # e.g. 11 = train on files numbered 1-10, test on files numbered 11 and up
                                     # (use it so that a whole later session is the test set)
# ======================

WINDOW = 20                          # samples per envelope frame (25 ms)
SEG_N = int(SEG_SECONDS * FS)
NPERSEG, NOVERLAP = 128, 96
F_LOW, F_HIGH = 60, 350
N_BANDS, N_CHUNKS = 6, 4

_sos = butter(4, 20, btype="highpass", fs=FS, output="sos")


def seg_features(seg, noise):
    """46 numbers describing one word window."""
    mag = np.linalg.norm(seg, axis=1)
    nfr = SEG_N // WINDOW
    env = mag[: nfr * WINDOW].reshape(nfr, WINDOW).mean(axis=1)
    if DESPIKE:
        env = medfilt(env, 3)            # removes one-frame spikes (taps, cable tugs)
    peak = env.max() + 1e-9

    shape = np.interp(np.linspace(0, nfr - 1, 16), np.arange(nfr), env / peak)   # envelope shape
    dur_half = np.mean(env > 0.5 * peak)                                          # duration (fraction of window)
    dur_third = np.mean(env > 0.3 * peak)
    level = np.log10(env.mean() / (noise + 1e-9) + 1e-9)                          # loudness vs background

    power = None
    for a in range(3):
        f, t, S = spectrogram(seg[:, a], fs=FS, nperseg=NPERSEG, noverlap=NOVERLAP)
        power = S if power is None else power + S
    keep = (f >= F_LOW) & (f <= F_HIGH)
    P, fk = power[keep], f[keep]

    cen = (P * fk[:, None]).sum(axis=0) / (P.sum(axis=0) + 1e-12)                 # spectral centroid per column
    w = P.sum(axis=0)
    w = w / (w.sum() + 1e-12)
    cmean = (cen * w).sum()
    cstd = np.sqrt((((cen - cmean) ** 2) * w).sum())

    bands = np.array([b.sum(axis=0) for b in np.array_split(P, N_BANDS)])         # (bands, time)
    chunks = np.array_split(np.arange(bands.shape[1]), N_CHUNKS)
    bt = np.array([[bands[b, c].mean() for c in chunks] for b in range(N_BANDS)])
    bt = bt / (bt.sum(axis=0, keepdims=True) + 1e-12)                             # spectral shape per time chunk

    axis = int(np.argmax(seg.std(axis=0)))
    x = seg[:, axis]
    active = np.repeat(env > 0.3 * peak, WINDOW)[: len(x)]
    xa = x[: len(active)][active]
    zcr = np.mean(np.diff(np.sign(xa)) != 0) if len(xa) > 2 else 0.0              # rough pitch indicator

    return np.concatenate([shape, [dur_half, dur_third, level, cmean / 100.0, cstd / 100.0, zcr], bt.flatten()])


def load_recording(path):
    sig = pd.read_csv(path)[["x_g", "y_g", "z_g"]].to_numpy()
    if len(sig) < SEG_N + 200:
        return None
    ac = sosfiltfilt(_sos, sig, axis=0)
    mag = np.linalg.norm(ac, axis=1)
    nfr = len(mag) // WINDOW
    env = mag[: nfr * WINDOW].reshape(nfr, WINDOW).mean(axis=1)
    if DESPIKE:
        env = medfilt(env, 3)            # removes one-frame spikes (taps, cable tugs)
    wf = SEG_N // WINDOW
    best = int(np.argmax(np.convolve(env, np.ones(wf), mode="valid")))
    noise = float(np.median(env))
    contrast = env[best:best + wf].mean() / (noise + 1e-9)
    feats = []
    for o in AUG_OFFSETS:
        s = best + o
        if s < 0 or s + wf > nfr:
            continue
        feats.append(seg_features(ac[s * WINDOW: s * WINDOW + SEG_N], noise))
    return {"feats": np.array(feats), "contrast": contrast}


def cv_predict(make_model, recs, y, cv):
    pred = np.empty(len(recs), dtype=object)
    for tr, te in cv.split(np.zeros(len(y)), y):
        Xtr = np.vstack([recs[i]["feats"] for i in tr])
        ytr = np.concatenate([[y[i]] * len(recs[i]["feats"]) for i in tr])
        model = make_model()
        model.fit(Xtr, ytr)
        pred[te] = model.predict(np.array([recs[i]["feats"][0] for i in te]))   # test on the unshifted window only
    return pred


def main():
    paths = sorted(glob.glob(os.path.join(REC_DIR, "*.csv")))
    if not paths:
        raise SystemExit("No CSV files found in '%s'." % REC_DIR)

    recs, y, names = [], [], []
    for p in paths:
        fname = os.path.basename(p)
        label = re.sub(r"_\d+$", "", os.path.splitext(fname)[0])
        if label in EXCLUDE_LABELS or fname in SKIP_FILES:
            continue
        r = load_recording(p)
        if r is None:
            print("Skipping %s (too short)" % p)
            continue
        recs.append(r)
        y.append(label)
        names.append(fname)
    y = np.array(y)
    labels = sorted(set(y))

    print("\nLoaded %d recordings" % len(y))
    print("%-12s %6s %s" % ("label", "count", "avg contrast"))
    for lab in labels:
        c = [r["contrast"] for r, l in zip(recs, y) if l == lab]
        print("%-12s %6d %.1f" % (lab, len(c), np.mean(c)))

    suspects = [(n, l, r["contrast"]) for n, l, r in zip(names, y, recs)
                if l != "silence" and r["contrast"] < LOW_CONTRAST]
    if suspects:
        print("\nSuspicious recordings (weak vibration, probably bad; re-record or delete):")
        for n, l, c in suspects:
            print("  %s  (%s, contrast %.1f)" % (n, l, c))

    min_count = min(np.sum(y == lab) for lab in labels)
    if len(labels) < 2 or min_count < 2:
        raise SystemExit("Need at least 2 labels with at least 2 recordings each.")
    n_splits = min(5, min_count)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)

    makers = {
        "kNN (k=5)": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "SVM (rbf)": lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced")),
        "Random forest": lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=0),
    }

    if HOLDOUT_FROM is not None:
        nums = np.array([int(re.search(r"_(\d+)\.csv$", n).group(1)) for n in names])
        tr, te = np.where(nums < HOLDOUT_FROM)[0], np.where(nums >= HOLDOUT_FROM)[0]
        if len(tr) == 0 or len(te) == 0:
            raise SystemExit("HOLDOUT_FROM = %d leaves no training or no test recordings." % HOLDOUT_FROM)
        Xtr = np.vstack([recs[i]["feats"] for i in tr])
        ytr = np.concatenate([[y[i]] * len(recs[i]["feats"]) for i in tr])
        Xte = np.array([recs[i]["feats"][0] for i in te])
        print("\nHold-out test: train on files numbered below %d (%d recordings), test on the rest (%d recordings)"
              % (HOLDOUT_FROM, len(tr), len(te)))
        best_acc, best_pred, best_name = -1, None, None
        for name, mk in makers.items():
            model = mk()
            model.fit(Xtr, ytr)
            pred_te = model.predict(Xte)
            acc = accuracy_score(y[te], pred_te)
            print("  %-14s accuracy %.1f%%   balanced accuracy %.1f%%"
                  % (name, acc * 100, balanced_accuracy_score(y[te], pred_te) * 100))
            if acc > best_acc:
                best_acc, best_pred, best_name = acc, pred_te, name
        print("\nBest model on the hold-out: %s" % best_name)
        print(classification_report(y[te], best_pred, zero_division=0))
        for i, pr in zip(te, best_pred):
            if y[i] != pr:
                print("  %s  actual %s, predicted %s" % (names[i], y[i], pr))
        return

    print("\nCross-validation (%d folds, training data augmented, test data not):" % n_splits)
    results = {}
    for name, mk in makers.items():
        pred = cv_predict(mk, recs, y, cv)
        acc, bacc = accuracy_score(y, pred), balanced_accuracy_score(y, pred)
        results[name] = (bacc, pred)
        print("  %-14s accuracy %.1f%%   balanced accuracy %.1f%%" % (name, acc * 100, bacc * 100))

    best_name = max(results, key=lambda k: results[k][0])
    pred = results[best_name][1]
    print("\nBest model: %s" % best_name)
    print(classification_report(y, pred, zero_division=0))

    print("Missed recordings:")
    for n, a, b, r in zip(names, y, pred, recs):
        if a != b:
            print("  %s  actual %s, predicted %s, contrast %.1f" % (n, a, b, r["contrast"]))

    cm = confusion_matrix(y, pred, labels=labels)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.xticks(range(len(labels)), labels, rotation=45)
    plt.yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion matrix (%s)" % best_name)
    plt.tight_layout()
    plt.show()

    Xall = np.vstack([r["feats"] for r in recs])
    yall = np.concatenate([[l] * len(r["feats"]) for r, l in zip(recs, y)])
    final = makers[best_name]()
    final.fit(Xall, yall)
    joblib.dump({"model": final, "labels": labels, "fs": FS, "seg_seconds": SEG_SECONDS,
                 "feature_version": 2}, MODEL_FILE)
    print("Saved model to %s" % MODEL_FILE)


if __name__ == "__main__":
    main()
