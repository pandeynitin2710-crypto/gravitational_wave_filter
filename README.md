# LIGO Gravitational-Wave Denoising Pipeline

This repository implements a complete, production-quality gravitational-wave strain denoising pipeline. The core model is a **1-D Convolutional U-Net with a Transformer Bottleneck** built in PyTorch. The pipeline uses real LIGO noise data, injects synthetic Binary Black Hole (BBH) chirp signals at controlled matched-filter signal-to-noise ratios (SNR), and evaluates reconstruction performance on held-out GWTC-3 events.

---

## 1. Architecture Diagram

The model uses a symmetric 1-D Encoder-Decoder (U-Net) structure. Skip connections carry fine-grained local temporal features from the encoder directly to the decoder. The Transformer Bottleneck operates on the compressed latent representation to capture global, long-range dependencies across the entire 2-second signal window.

```
                           1-D CONVOLUTIONAL U-NET WITH TRANSFORMER BOTTLENECK
                           ===================================================

       Input Waveform: (B, 1, 4096)  [2 s window at 2048 Hz]
             |
             v
       [ Conv1D (k=15, s=1) ]  -------------------------------\             (Skip 1)
             |                                                |          (B, 16, 4096)
             v                                                |
       [ Conv1D (k=9,  s=2) ]  --------------------\          |             (Skip 2)
             |                                     |          |          (B, 32, 2048)
             v                                     |          |
       [ Conv1D (k=7,  s=2) ]  -------------\      |          |             (Skip 3)
             |                              |      |          |          (B, 64, 1024)
             v                              |      |          |
       [ Conv1D (k=5,  s=2) ]  -----\       |      |          |             (Skip 4)
             |                      |       |      |          |          (B, 128, 512)
             v                      |       |      |          |
       [ Conv1D (k=3,  s=2) ]       |       |      |          |          (B, 256, 256)
             |                      |       |      |          |
             v                      |       |      |          |
       +-----------------------+    |       |      |          |
       |  Reshape & Transpose  |    |       |      |          |
       |     (B, 256, 256)     |    |       |      |          |
       +-----------------------+    |       |      |          |
             |                      |       |      |          |
             v                      |       |      |          |
       +-----------------------+    |       |      |          |
       |   2x Transformer      |    |       |      |          |
       |   Encoder Layers      |    |       |      |          |
       |   (d_model=256,       |    |       |      |          |
       |    nhead=8)           |    |       |      |          |
       +-----------------------+    |       |      |          |
             |                      |       |      |          |
             v                      |       |      |          |
       +-----------------------+    |       |      |          |
       |    Transpose Back     |    |       |      |          |
       |     (B, 256, 256)     |    |       |      |          |
       +-----------------------+    |       |      |          |
             |                      |       |      |          |
             v                      |       |      |          |
       [ ConvTrans1D (k=4, s=2) ]   |       |      |          |          (B, 128, 512)
             |                      |       |      |          |
             +<---------------------/       |      |          |          Concat: (B, 256, 512)
       [ Conv1D (k=3, s=1) ]                |      |          |          Output: (B, 128, 512)
             |                              |      |          |
             v                              |      |          |
       [ ConvTrans1D (k=4, s=2) ]           |      |          |          (B, 64, 1024)
             |                              |      |          |
             +<-----------------------------/      |          |          Concat: (B, 128, 1024)
       [ Conv1D (k=3, s=1) ]                       |      |          |          Output: (B, 64, 1024)
             |                                     |      |          |
             v                                     |      |          |
       [ ConvTrans1D (k=4, s=2) ]                  |      |          |          (B, 32, 2048)
             |                                     |      |          |
             +<------------------------------------/      |          |          Concat: (B, 64, 2048)
       [ Conv1D (k=3, s=1) ]                              |          |          Output: (B, 32, 2048)
             |                                            |          |
             v                                            |          |
       [ ConvTrans1D (k=4, s=2) ]                         |          |          (B, 16, 4096)
             |                                            |          |
             +<-------------------------------------------/          |          Concat: (B, 32, 4096)
       [ Conv1D (k=3, s=1) ]                                         |          Output: (B, 16, 4096)
             |                                                       |
             v                                                       v
       [ Conv1D (k=1, s=1) ] -----------------------------------------> Output: (B, 1, 4096)
```

---

## 2. Preprocessing Flowchart

To prevent **SNR collapse**, **over-whitening**, and **spectral recolouring**, the preprocessing and injection pipeline must be executed in a strict chronological sequence:

```
+------------------------------------+
| 1. Load LIGO noise strain (4096Hz) |
+------------------------------------+
                  |
                  v
+------------------------------------+      +------------------------------------+
| 2. Extract 10s Injection Noise      |      | 3. Extract adjacent 16s Noise Ref  |
|    segment (t_mid - 5 to t_mid + 5)|      |    (t_mid - 21 to t_mid - 5)       |
+------------------------------------+      +------------------------------------+
                  |                                           |
                  v                                           v
+------------------------------------+      +------------------------------------+
| 4. Generate IMRPhenomPv2 waveform  |      | 5. Estimate PSD via Welch (seg_len|
|    at 4096 Hz                      |      |    = 4s) + Spectrum Truncation     |
+------------------------------------+      +------------------------------------+
                  |                                           |
                  v                                           |
+------------------------------------+                        |
| 6. Apply H1/L1 antenna projection  |<-----------------------+
|    and shift merger time to t_mid  |                        |
+------------------------------------+                        |
                  |                                           |
                  v                                           |
+------------------------------------+                        |
| 7. Scale Waveform to target SNR    |<-----------------------/
|    (Uniform[8, 20]) using PSD      |
+------------------------------------+
                  |
                  v
+------------------------------------+
| 8. Inject: Noisy = Noise + Signal  |
+------------------------------------+
                  |
                  v
+------------------------------------+
| 9. Whiten both Noisy and Signal    |
|    using the SAME reference PSD    |
+------------------------------------+
                  |
                  v
+------------------------------------+
| 10. Apply zero-phase Bandpass      |
|     (30-800 Hz) to both series     |
+------------------------------------+
                  |
                  v
+------------------------------------+
| 11. Downsample from 4096 Hz        |
|     to 2048 Hz                     |
+------------------------------------+
                  |
                  v
+------------------------------------+
| 12. Crop middle 2s (4096 samples)  |
|     to discard edge artifacts      |
+------------------------------------+
                  |
                  v
+------------------------------------+
| 13. Normalise per-window by        |
|     dividing both by std(noisy)    |
+------------------------------------+
```

---

## 3. Hyperparameter Specification & Justification

| Hyperparameter | Value | Justification |
| :--- | :--- | :--- |
| **Sample Rate** | 2048 Hz | The physical frequency content of BBH chirps is concentrated below 800 Hz. Downsampling to 2048 Hz (Nyquist limit = 1024 Hz) satisfies sampling theory while halving computational and memory requirements. |
| **Window size** | 4096 samples (2s) | 2 seconds is long enough to fully capture the late inspiral, merger, and ringdown phases of BBH systems with total masses in the 20-160 $M_\odot$ range. |
| **Initial Conv Kernel** | 15 samples (~7.3 ms) | A larger receptive field in the first layer helps capture initial low-frequency chirp oscillations. |
| **Bottleneck Layers** | 2x Transformer | Two layers of multi-head self-attention allow the model to learn long-range phase relationships across different segments of the chirp. |
| **Optimizer** | AdamW | Incorporates decoupled weight decay ($10^{-4}$), promoting regularization and preventing overfitting of high-frequency noise. |
| **LR Scheduler** | OneCycleLR | Warm-up phase prevents early training instability (gradient blowups), while cosine annealing helps converge smoothly to high-quality local minima. |
| **Gradient Clipping** | Max norm = 0.5 | Extremely strict threshold prevents the massive gradients caused by sharp merger transitions from destabilizing the optimizer. |
| **Loss Weights** | $1.0 \times \text{MSE} + 0.3 \times \text{SpecMSE} + 0.1 \times \text{EnvLoss}$ | Spectral MSE focuses attention on the 30-600 Hz chirp band, and Hilbert envelope loss prevents phase-locking shortcuts. |

---

## 4. Evaluation Methodology & Metric Definitions

### 4.1 Optimal Matched-Filter SNR
The optimal matched-filter SNR ($\rho_{\text{optimal}}$) measures the maximum possible signal-to-noise ratio achievable by a template matched filter. It is defined in the frequency domain as:

$$\rho_{\text{optimal}} = \sqrt{4 \int_{0}^{\infty} \frac{|\tilde{h}(f)|^2}{S_n(f)} df}$$

where $\tilde{h}(f)$ is the Fourier transform of the signal and $S_n(f)$ is the one-sided power spectral density (PSD) of the noise. Waveform scaling is performed using this value:

$$h_{\text{scaled}}(t) = h(t) \times \frac{\text{target\_snr}}{\rho_{\text{optimal}}}$$

### 4.2 SNR Definitions (Whitened & Filtered Domain)
- **Input SNR (SNR_in):**

$$\text{SNR}_{\text{in}} = 10 \log_{10} \left( \frac{\text{Var}(h_{\text{clean}})}{\text{Var}(x_{\text{noisy}} - h_{\text{clean}})} \right)$$

- **Output SNR (SNR_out):**

$$\text{SNR}_{\text{out}} = 10 \log_{10} \left( \frac{\text{Var}(h_{\text{clean}})}{\text{Var}(x_{\text{predicted}} - h_{\text{clean}})} \right)$$

- **SNR Improvement:**

$$\Delta \text{SNR} = \text{SNR}_{\text{out}} - \text{SNR}_{\text{in}}$$

### 4.3 Waveform Overlap
The overlap measures the phase and amplitude correlation between the predicted and target clean waveforms:

$$\text{Overlap} = \frac{\langle x_{\text{predicted}}, h_{\text{clean}} \rangle}{||x_{\text{predicted}}|| \times ||h_{\text{clean}}||}$$

### 4.4 Noise Power Reduction
Measures the percentage reduction in noise variance after denoising:

$$\text{Noise Power Reduction} = 1 - \frac{\text{Var}(x_{\text{predicted}} - h_{\text{clean}})}{\text{Var}(x_{\text{noisy}} - h_{\text{clean}})}$$

---

## 5. Reproduction Instructions

To reproduce the results and evaluate the pipeline locally or in Google Colab, follow these instructions:

### 5.1 Local Execution
1. Clone the repository and navigate to the project directory.
2. Install the dependencies:
   ```bash
   pip install numpy torch scipy matplotlib gwosc pycbc gwpy ligo-common torchaudio
   ```
3. Run the verification script:
   ```bash
   python verify_pipeline.py
   ```
   This script runs checks on the model architecture, verifies loss differentiability, trains a mini-model, and downloads and evaluates `GW150914` strain data.

### 5.2 Google Colab Execution
1. Upload the `ligo_denoising_pipeline.ipynb` file to Google Drive.
2. Open the notebook in Google Colab.
3. Set the runtime type to **GPU** (T4 or A100).
4. Run all cells. The notebook will automatically download the noise segments, generate the dataset, train the model, verify the metrics, and plot the reconstructions and spectrograms for all 5 events.
