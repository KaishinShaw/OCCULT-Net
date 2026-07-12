# OCCULT-Net

### *Objective Coronary Occlusion Captured Unseen Latent Trait Neural Network*

An explainable, dual-modality deep learning model that detects **Acute Complete Occlusive Myocardial Infarction (ACOMI)** directly from the 12-lead ECG — trained and validated against **coronary angiography**, the diagnostic gold standard, instead of subjective ECG labels.

---

## Application Demo

The following video demonstrates the OCCULT-Net web application and its primary inference workflow on a desktop device.

### Desktop Demo

https://github.com/user-attachments/assets/46ed2861-c108-486a-99eb-9a7b633fde49

### Mobile Demo

A separate mobile demonstration is available for download:

[Download the OCCULT-Net mobile demo video](https://github.com/user-attachments/assets/1df90d76-a473-4b17-ab11-9f593518be5c)

---

## Overview

Emergency triage for acute myocardial infarction (AMI) still leans on ST-segment-elevation (STEMI) criteria to flag acute coronary occlusion. In practice, this rule is a poor proxy for the thing it's supposed to detect:

* Pooled sensitivity of ST-elevation for angiographically confirmed coronary occlusion is only **~43.6%** across meta-analyses.
* **25–30%** of patients with a fully occluded culprit artery are read as NSTEMI and miss timely reperfusion.
* **15–35%** of "STEMI" calls turn out to be false positives, triggering avoidable cath-lab activations.

Prior AI-ECG work includes large multicenter rule-in/rule-out models for general AMI — e.g. the ROMIAE study, which reported an AUROC of 0.878 (coincidentally the same headline number as OCCULT-Net's internal result, though for a broader task and a different cohort) and outperformed emergency-physician assessment — plus automated STEMI/NSTEMI differentiation models. Few target complete occlusion specifically, and most still train on ECG-derived rather than angiographic labels.

**OCCULT-Net is trained end-to-end on coronary angiography findings — specifically TIMI (Thrombolysis in Myocardial Infarction) flow grade** — so it learns the electrical signature of a truly occluded artery, including the substantial share of cases that never produce a classic STEMI pattern. It was developed on retrospective, dual-center emergency chest-pain data with paired pre-procedure ECG and angiography, and evaluated with a full clinical-validity workflow: discrimination, calibration, decision-curve analysis, and outcome-based risk stratification.

## Model Architecture

OCCULT-Net is a two-branch, four-head network trained with deep supervision:

| Branch                    | Backbone                             | Input                                                                | Output                |
| ------------------------- | ------------------------------------ | -------------------------------------------------------------------- | --------------------- |
| Signal                    | 1D ResNet-18 + learnable lead-gating | Raw 12-lead ECG, 10 s @ 500 Hz                                       | 512-d embedding       |
| Image ×3 (shared weights) | ConvNeXtV2-Large (~197M params)      | Blank-grid / lead-labeled / full clinical-layout renderings, 150 DPI | 1536-d embedding each |

The signal embedding and the three image embeddings are concatenated into a 5120-d joint vector and passed through a fusion head (linear → ReLU → dropout → linear) to produce the ACOMI logit. Each branch also carries its own auxiliary head, used for deep supervision during training and for isolating modality contribution during interpretability analysis.

**Lead gating.** Before the signal reaches the ResNet encoder, a small gating MLP scores each lead from three descriptors — RMS amplitude, peak-to-peak range, mean absolute amplitude — and rescales it accordingly.

**Loss.** Class-weighted binary cross-entropy on the fused logit, plus the mean auxiliary BCE across the four branch heads (λ = 0.3), with label smoothing (α = 0.1) to discourage overconfident logits. Optimized with AdamW and a cosine learning-rate schedule; class imbalance is further addressed with a weighted random sampler over the training set, plus light stochastic signal augmentation.

### ACOMI detection (primary endpoint)

| Test set           | Method         | Sensitivity             | Specificity             | PPV   | NPV   | AUPRC                   | AUROC                   |
| ------------------ | -------------- | ----------------------- | ----------------------- | ----- | ----- | ----------------------- | ----------------------- |
| Internal (n=1,344) | **OCCULT-Net** | **0.779** (0.741–0.814) | **0.833** (0.806–0.857) | 0.731 | 0.867 | **0.825** (0.793–0.855) | **0.878** (0.858–0.897) |
| Internal (n=1,344) | STEMI criteria | 0.312 †                 | 0.845                   | 0.538 | 0.679 | –                       | –                       |
| Internal (n=1,344) | ECG experts    | 0.385 †                 | 0.825                   | 0.560 | 0.698 | –                       | –                       |
| External (n=889)   | **OCCULT-Net** | **0.741** (0.683–0.791) | **0.812** (0.780–0.840) | 0.608 | 0.889 | **0.701** (0.642–0.759) | **0.841** (0.811–0.870) |
| External (n=889)   | STEMI criteria | 0.203 †                 | 0.848                   | 0.345 | 0.730 | –                       | –                       |

*AUROC = area under the ROC curve · AUPRC = area under the precision–recall curve · PPV/NPV = positive/negative predictive value.*

Optimal operating thresholds (max Youden index): **0.385** internal · **0.340** external.

† P < 0.001 vs. OCCULT-Net. "–" = not reported at that granularity in the source study.

---

*OCCULT-Net targets the sensitivity gap left by ST-segment-based STEMI screening, aiming to give emergency clinicians a non-invasive, interpretable signal for triage and reperfusion decisions in acute coronary syndrome.*
