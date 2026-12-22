# WaveGate-CP: Orthonormal Wavelet-Spectral Adaptive Gating & Shift-Stratified Conformal Prediction

[![Journal Status](https://img.shields.io/badge/Springer%20SIVP-Under%20Review-orange)](https://submission.springernature.com/)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0002--1525--2879-green)](https://orcid.org/0009-0002-1525-2879)

Official PyTorch implementation, LaTeX source, figures, and GPU benchmark results for:

> **WaveGate-CP: Orthonormal Wavelet-Spectral Adaptive Gating and Shift-Stratified Conformal Prediction for Reliable Remote Sensing Scene Classification Under Atmospheric and Sensor Corruptions**  
> **Author:** MD Matiur Rahman (`matiurrahman1353@gmail.com`)  
> **Affiliation:** Department of Artificial Intelligence and Computer Science, Nantong University, Jiangsu, China  
> **Status:** Under Review at *Signal, Image and Video Processing* (Springer Nature, SCIE)

---

## Overview

**WaveGate-CP** is a lightweight plug-in architecture (`≤ 2.7%` parameter overhead, `≤ 0.27 ms/image` GPU latency) and uncertainty quantification framework for satellite and aerial scene classification under **40 physical Earth observation corruption regimes** (8 corruptions × 5 severities; 7 strictly unseen during training and calibration):

1. **Exact Orthonormal 2D Haar DWT/IDWT + Factorized WaveGate:** Decomposes stage-3/4 features into `{LL, LH, HL, HH}` sub-bands with verified Parseval energy conservation (`rec_err = 2.98×10⁻⁷`, `rel_err = 7.98×10⁻⁸`) and applies input-adaptive multi-band gating.
2. **Controlled Spectral Augmentation (`SpecAug`):** Trains solely with Gaussian noise and mild photometric jitter, keeping 7 physical corruptions strictly unseen.
3. **Wavelet-Stratified Conformal Prediction (`WS-CP`):** Computes an 8-D label-free Ledoit-Wolf Mahalanobis shift score `ψ(x)` to detect corruptions without labels and adapt conformal prediction sets across severity strata.

### Key Results
- **EuroSAT 3-Seed Benchmark (120 Paired Blocks):** Ranks **#1 overall** (Friedman `χ² = 376.63`, `p = 2.44×10⁻⁷⁷`), lifting mCA from `41.26%` to **`67.28% ± 0.62%`** (`+26.02 pp`; Holm-Wilcoxon `p = 0.0063` vs. `Vanilla+SpecAug`, `p < 2×10⁻¹⁹` vs. SE/CBAM/FcaNet/APR) and cutting corrupted ECE by **60.4%** (`0.3157 → 0.1250`).
- **Cross-Dataset & Multi-Backbone (12/12 Positive Gains):** Consistent `+7.42` to `+28.36 pp` mCA gains across `EuroSAT`, `UC Merced` (reaching **`90.92%` mCA** / `99.37%` clean on Swin-Tiny), and `NWPU-RESISC45` (`ResNet-50`, `MobileNetV3-Large`, `ConvNeXt-Tiny`, `Swin-Tiny`).
- **WS-CP & Shift Detection:** Lowest severity coverage error on `UC Merced` (`0.0584`) and `NWPU-RESISC45` (`0.0826`), halves Vanilla EuroSAT coverage error vs. RAPS (`0.1554` vs. `0.3111`), and outperforms MSP/Entropy by `+6.8` to `+10.4 pp` OOD AUROC on UCM/RESISC45.

---

## Visual Results from the Paper

### 1. WaveGate-CP Architecture Overview
![Architecture](figures/fig0_wavegate_cp_architecture.png)

### 2. Physical EO Corruptions & 2D Haar Sub-Band Signatures
![Spectral Corruption Physics](figures/fig1_spectral_corruption_physics.png)

### 3. EuroSAT 3-Seed Robustness & Per-Corruption Breakdown
![Main Robustness](figures/fig2_main_robustness_and_cd.png)

### 4. Multi-Dataset & Multi-Backbone Generalization (12/12 Gains)
![Multi-Dataset Multi-Backbone](figures/fig3_multidataset_multibackbone.png)

### 5. Learned Sub-Band Gate Dynamics Under Noise vs. Haze
![WaveGate Dynamics](figures/fig4_wavegate_dynamics.png)

### 6. Conformal Prediction Coverage & Efficiency Under Shift
![Conformal Coverage](figures/fig5_conformal_coverage_efficiency.png)

### 7. Label-Free Shift Detection, Ablations & Latency Pareto Frontier
![OOD Ablation Pareto](figures/fig6_ood_ablation_pareto.png)

### 8. Qualitative Grad-CAM & Conformal Prediction Sets (Including Failure Case)
![Qualitative Sets and Grad-CAM](figures/fig7_qualitative_sets_and_gradcam.png)

---

## Repository Structure

```text
├── Kaggle_WaveGate_CP_Resume_Fast.ipynb   # Full reproducible PyTorch GPU pipeline
├── sn-article.tex                         # Springer Nature LaTeX manuscript
├── references.bib                         # 50 Crossref-verified BibTeX entries
├── figures/                               # All 8 publication figures (PNG, 300 DPI)
├── results/                               # paper4_wavegate_cp_results.json
└── Rahman_2026_WaveGate_CP_Remote_Sensing.pdf
```
