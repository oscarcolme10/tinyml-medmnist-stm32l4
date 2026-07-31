# TinyML at the Edge — Blood Cell Classification on STM32L476 (Cortex-M4)

Training a compact CNN on **BloodMNIST**, quantizing it to **INT8** with TFLite, deploying it on a
**NUCLEO-L476RG** (Cortex-M4 @ 80 MHz, no AI accelerator) via **X-CUBE-AI**, and measuring the
float32 → INT8 trade-off **on the real silicon**.

> **Educational TinyML demonstrator — not a diagnostic device.**
> The goal is to show a complete, honest edge-deployment workflow (train → quantize → deploy →
> measure on target), not to build a clinical classifier.

Completed as the capstone of **ArmEducationX ML101 — Machine Learning at the Edge** (edX).

---

## Results

The core message is the **quantization trade-off**: what INT8 costs in accuracy versus what it buys
in latency and memory, measured on-device.

![Float32 vs INT8 comparison](figures/comparison_chart.png)

| Metric | Float32 | INT8 | INT8 gain |
|---|---|---|---|
| Test accuracy | 92.58 % | 92.08 % | −0.50 pts |
| Latency (ms/img, @ 80 MHz) | 811.99 | 173.98 | **4.67× faster** |
| Flash — total (weights + AI runtime) | 374.23 KiB | 120.79 KiB | ×3.10 |
| RAM — total (activations + runtime) | 61.18 KiB | 26.04 KiB | ×2.35 |
| cycles / MACC | 8.49 | 1.83 | — |
| L476 flash used (of 1 MB) | 36.5 % | 11.8 % | — |
| L476 RAM used (of 128 KB) | 47.8 % | 20.3 % | — |

A few honest notes behind the numbers:

- **Both models fit the L476.** Quantization is *not* required to fit — it buys roughly 3× more free
  flash and 2.3× more free RAM, i.e. headroom for application code and future channels/features.
- **The ~4× applies to the weights, not the total.** Weights shrink ~4× (INT8), but total flash only
  drops ×3.10 because the INT8 runtime library is larger than the float32 one.
- **The L476 has an FPU**, yet the integer path (CMSIS-NN, SIMD) is still 4.67× faster: 1.83 vs 8.49
  cycles/MACC.
- **Deployment is faithful.** On-target validation shows the INT8 C-model is **bit-identical** to the
  desktop reference (RMSE = 0); float32 differs by ~2e-7. Because INT8 is bit-exact, the 92.08 %
  desktop accuracy transfers to the board by construction.

---

## Dataset

**BloodMNIST** — 8 peripheral blood-cell types, 28×28 RGB, 11 959 / 1 712 / 3 421 train/val/test
(part of the [MedMNIST v2](https://medmnist.com/) benchmark).

![One sample per class](figures/bloodmnist_classes.png)

Images are shown at native 28×28 — the actual model input. The hardest pair for the model is
**monocyte ↔ immature granulocytes (IG)**: both are large mononuclear cells that overlap in
morphology at this resolution.

---

## Pipeline

```mermaid
flowchart LR
    A[BloodMNIST<br/>28x28 RGB] --> B[CNN training<br/>Keras]
    B --> C[Float32 .tflite]
    B --> D[INT8 quantization<br/>TFLite + representative set]
    C --> E[X-CUBE-AI]
    D --> E[X-CUBE-AI<br/>code generation]
    E --> F[Cortex-M4<br/>STM32L476 @ 80 MHz]
```

**Model.** A compact 3-block CNN (conv → BatchNorm → ReLU pairs, max-pooling, dropout), adapted from
the course's final-lab architecture with the input reshaped to `(28,28,3)` and an 8-class head.

**Training.** 50 epochs, Adam. The **best-`val_loss` epoch is checkpointed and reloaded** before
evaluation and quantization, so the reported baseline is stable and reproducible rather than a
last-epoch draw.

**Quantization.** Full-integer post-training quantization (INT8 in/out) with a representative dataset
calibrated on the same `[0,1]` range used for training. A float32 `.tflite` is also emitted so the
X-CUBE-AI footprint comparison is apples-to-apples.

---

## Per-class performance

![INT8 confusion matrix](figures/confusion_matrix_int8.png)

Overall accuracy hides where the model struggles, so the per-class view is reported explicitly. The
errors are hematologically coherent — concentrated on the monocyte ↔ IG pair — not random, and they
survive quantization without a fragile class collapsing.

---

## On-target validation

![NUCLEO-L476RG running the model](figures/board_stm32l476.jpg)

Latency was measured on the board itself (X-CUBE-AI *Validation on target*), with the ART accelerator
and caches enabled — a realistic configuration, not flash-unaccelerated timing. Raw analysis and
validation logs for both models are in [`reports/`](reports/).

---

## Repository structure

```
.
├── notebooks/
│   └── bloodmnist_tinyml.ipynb        # training → quantization → evaluation (Colab-ready)
├── models/
│   ├── bloodmnist_int8.tflite         # deployed model (INT8)
│   └── bloodmnist_float32.tflite      # float32 reference
├── figures/                           # figures used in the write-up
├── reports/                           # X-CUBE-AI analyze + on-target validation logs
└── firmware/
    └── bloodmnist_l476_xcubeai/       # STM32CubeIDE / X-CUBE-AI project
        ├── bloodmnist_l476_xcubeai.ioc
        ├── Core/                      # application sources
        └── X-CUBE-AI/                 # generated network integration
```

**Note on the firmware folder.** The vendored HAL / CMSIS drivers and IDE build state are
intentionally excluded from version control (they are auto-generated ST/ARM code, not part of this
work). The folder is included as a **reference for the deployment** — the `.ioc` configuration, the
application sources, and the X-CUBE-AI–generated network — rather than as a self-contained,
build-on-clone project.

---

## Reproduce the model

The full training and quantization flow is in the notebook and runs on Colab:

```bash
pip install medmnist
# open notebooks/bloodmnist_tinyml.ipynb and Run All
```

It downloads BloodMNIST, trains the CNN, quantizes to INT8, evaluates both models on the full test
set, and writes the `.tflite` files and figures.

---

## Hardware & tools

- **Board:** ST NUCLEO-L476RG (STM32L476RG, Cortex-M4F @ 80 MHz, 1 MB flash, 128 KB RAM)
- **Toolchain:** STM32CubeIDE + STM32CubeMX + X-CUBE-AI
- **ML:** TensorFlow / Keras, TFLite (INT8 post-training quantization)

---

## License & attribution

Original code (notebook, scripts, figures) is released under the **MIT License** — see `LICENSE`.

The `firmware/…/` project contains code generated by STMicroelectronics' X-CUBE-AI, governed by
`firmware/bloodmnist_l476_xcubeai/LICENSE_X-CUBE-AI.txt`. The training notebook is an independent
clean reimplementation and does not reuse ST's course lab code.