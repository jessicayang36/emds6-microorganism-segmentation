# Microorganism Image Segmentation (EMDS-6)

Semantic segmentation of environmental microorganisms on the **EMDS-6** dataset using deep learning architectures in TensorFlow/Keras.

## Dataset
* **Source:** EMDS-6 (`EMDS5-Original` & `EMDS5-Ground-Truth`)
* **Scale:** 840 RGB images across 21 microorganism classes (40 images per class) with binary ground-truth masks (`256x256`).
* **Splits:** Stratified 80% / 10% / 10% split (`672` train / `84` val / `84` test) ensuring balanced class representation across all sets (`SEED = 0`).

## Models
1. **Baseline Encoder-Decoder:** Symmetric 3-stage convolutional encoder (`32 → 64 → 128` filters) with `MaxPool2D`, a `256`-filter bottleneck, and a `UpSampling2D` decoder (`1.75M` parameters).
2. **U-Net:** Extends the encoder-decoder architecture with skip connections (`Concatenate`) linking encoder feature maps directly to corresponding decoder layers to preserve fine spatial and boundary details.

## Training & Evaluation
* **Hyperparameters:** Adam optimizer (`lr = 1e-4`), Binary Cross-Entropy loss, batch size `8`, up to `40` epochs with Early Stopping (`patience = 5`, restoring best validation loss weights).
* **Metrics:** Binary Cross-Entropy Loss, **Dice Coefficient**, and **Intersection over Union (IoU)**.
* **Experiment Tracking:** Model weights (`.weights.h5`), training histories, and metrics are automatically versioned and logged to `saved_models/experiments.json`.

## Usage
1. Place the `EMDS-6` dataset folder in the project root directory.
2. Configure model flags (`TRAIN_ENCODER_DECODER`, `TRAIN_UNET`) and hyperparameters in the second notebook cell.
3. Run the Jupyter Notebook end-to-end to train, log metrics, and generate side-by-side segmentation overlay comparisons.