# Centrifuge Slurry & Vibration Anomaly Detection

Edge-oriented anomaly detection pipeline for industrial centrifuge monitoring using 3-axis accelerometer data (`x_axis`, `y_axis`, `z_axis`) from a `WT901BLECL` sensor collected via ESP32 and a lightweight autoencoder converted to TensorFlow Lite.

## Overview
- **Data Collection (`main.cpp`):** ESP32 connects to a `WT901BLECL` BLE IMU, parses `0x55 0x51` acceleration packets (`±16g`), and logs session rows (`startup_no,timestamp_ms,x_axis,y_axis,z_axis,label`) to an SD card.
- **Model & Edge Export (`autoencoder.ipynb`):** Trains a symmetric dense autoencoder (`3 -> 8 -> 4 -> 2 -> 4 -> 8 -> 3`, 157 parameters) on normal (`label = 0`) vibration data, computes reconstruction MSE, applies a sample-level anomaly-fraction rule, and exports `autoencoder_model.tflite` along with C header parameters (`scaler_params.h`, `thresholds.h`).

## Results & Metrics
- **Sample-Level Accuracy:** 98.50% (`TP=100`, `TN=97`, `FP=3`, `FN=0`)
- **Precision / Recall / F1:** `0.971` / `1.000` / `0.985`
- **Reconstruction Error Threshold:** `2.46177500` (MSE)
- **Sample Anomaly-Fraction Cutoff:** `0.10`
- **Exported TFLite Model Size:** `3.82 KB` (157 trainable parameters)
- **Avg. Row Inference Time:** `0.0043 ms` (Python TFLite evaluation)

## Visuals
- `results/01_training_loss_curve.png` — Training and validation MSE convergence over 100 epochs.
- `results/02_reconstruction_error_dist.png` — Row-level reconstruction error distribution for clean vs. slurry data against the threshold.
- `results/03_sample_anomaly_fraction.png` — Session-level anomaly fraction across test runs relative to the `0.10` decision cutoff.
