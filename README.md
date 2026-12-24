# neck-voice-vibration-recognition_-ADXL345
Recognising spoken phrases from throat vibration using an ADXL345, Arduino and Python
# Neck-Worn Voice Vibration Recognition

Recognising spoken phrases **without a microphone**: an ADXL345 accelerometer worn on the neck measures throat vibration, an Arduino streams the data to a computer, and Python (scikit-learn) classifies it live.

![Prototype](docs/prototype.jpg)

## What it does

- Streams 3-axis acceleration at 800 samples per second from an ADXL345 (SPI) via an Arduino Uno clone.
- Records labeled recordings to CSV files with a guided recording script.
- Analyses the vibration signal (filtering, envelope, spectrogram, event detection).
- Trains a classifier (k-nearest neighbors, SVM, random forest) on handcrafted features.
- Predicts the spoken phrase live and prints it.

Current vocabulary: **"yes"**, **"no"**, **"one two three"**.

## Results

| Test | Data | Best result |
|---|---|---|
| 5-fold cross-validation | 90 recordings (30 per phrase) | Random forest 92.2%, SVM 85.6%, kNN 81.1% |
| Hold-out (train on files 1-20, test on files 21-30 of each phrase) | 60 train / 30 test | SVM 90.0%, random forest 86.7%, kNN 73.3% |

Chance level is 33%. These numbers come from a **small dataset: one speaker, one sensor placement**, so the true accuracy could differ by several points, and day-to-day robustness is still untested.

What worked and what did not:

- Rhythm and duration are captured very well ("one two three" is recognised almost perfectly).
- Short words that sound alike ("yes", "no", "hello") are hard to separate at an 800 Hz sample rate (the sensor only sees up to 400 Hz). "hello" was removed from the vocabulary because it was confused with "no".
- Dominant vibration frequency (about 220 to 235 Hz) is the speaker's pitch and does not identify the phrase.

## Hardware

- Arduino Uno (clone)
- ADXL345 accelerometer breakout
- USB data cable, band or tape to hold the sensor against the side of the throat

### Wiring (SPI)

| ADXL345 | Arduino |
|---|---|
| VCC | 3.3V |
| GND | GND |
| SCL | D13 |
| SDO | D12 |
| SDA | D11 |
| CS | D10 |

INT1 and INT2 are not used. Tip: keep the smooth side of the board against the skin and cover or trim the solder joints.

## Repository structure

```
arduino/
  adxl345_xyz_test/        wiring test (prints X, Y, Z in g)
  adxl345_stream/          final streaming sketch (800 Hz, 250000 baud)
  neck_voice_words/        early on-Arduino recognizer using DTW templates
python/
  record_session.py        guided recording session (saves CSV files)
  record_data.py           simple labeled recorder
  analyze_recording.py     analyse one recording
  analyze_words.py         compare phrases (tables and plots)
  train_classifier_v2.py   train and evaluate the classifier
  realtime_predict_v2.py   live prediction
docs/
  project_report.pdf       full report (optional)
```

## Quick start

1. Wire the sensor as above and upload `arduino/adxl345_stream/adxl345_stream.ino`. Close the Arduino Serial Monitor afterwards (only one program can use the port).
2. Install the Python packages:
   ```
   pip install pyserial numpy pandas scipy scikit-learn matplotlib joblib
   ```
3. Edit `PORT` (for example `COM7`) in `python/record_session.py` and run it. Say each phrase after the countdown. Recordings are saved to `recordings_4words/` as `label_NN.csv`.
4. Optionally run `python/analyze_words.py` to check that the phrases look different.
5. Edit `REC_DIR` and `EXCLUDE_LABELS` in `python/train_classifier_v2.py` and run it. It prints accuracy, the misclassified files and a confusion matrix, and saves `model_3words.joblib`.
6. Put `train_classifier_v2.py`, `realtime_predict_v2.py` and the model file in the same folder, edit `PORT`, and run `realtime_predict_v2.py`. Stay silent for 2 seconds while it calibrates, then say a phrase and pause.

## How it works

1. **Acquisition:** ADXL345 at 800 Hz, plus or minus 2 g, full resolution (256 counts per g). The Arduino prints one `x,y,z` line per sample.
2. **Pre-processing:** 20 Hz high-pass filter to remove gravity and slow movement, 25 ms vibration envelope, threshold-based event detection.
3. **Features (46 per recording):** envelope shape, duration, loudness against background, spectral centroid, zero-crossing rate, band energies over time.
4. **Model:** kNN, SVM and random forest compared with cross-validation; training data is augmented with shifted windows (test data never is).
5. **Live:** the same features are computed from a rolling buffer, and the predicted phrase is printed with a confidence value.

## Limitations

- Small dataset, one speaker, one sensor placement.
- Closed vocabulary: any other sound is forced into the nearest phrase unless the confidence or contrast checks reject it.
- Breadboard-level prototype; the enclosure is only sketched.
- Related work: bone-conduction accelerometer speech recognition is described in patent US20230045064A1. This repository is an independent hobby/educational project and is not legal advice about patents.

## Next steps

- Record more sessions on different days and test across sessions.
- Try 1600 to 3200 Hz sampling (needs a binary data format).
- Add phrases that differ in length and rhythm.
- Compare against a small neural network or pretrained embeddings once there is much more data.

## License

MIT License. See the `LICENSE` file.
