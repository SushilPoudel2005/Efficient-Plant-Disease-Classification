
# Efficient Plant Disease Classification: ResNet-18 vs. LoRA Fine-Tuned Vision Transformer

**Course:** CS 5715 / CS 4715 — Deep Learning (University of Idaho)  
**Team Members:**
* **Pramil Shrestha** (`shre9940@vandals.uidaho.edu`) — Section CS 5715-01
* **Sushil Poudel** (`poud7992@vandals.uidaho.edu`) — Section CS 4715-01

---

## Research Question

> **Would an ImageNet-pretrained `ViT-Tiny` network adapted using Low-Rank Adaptation (LoRA) achieve comparable plant leaf disease classification performance to a fully fine-tuned ImageNet-pretrained `ResNet-18` baseline, while requiring substantially fewer trainable parameters and updates?**

We evaluate both models under a controlled dataset split, preprocessing pipeline, and training budget across **prediction quality**, **training cost**, and **inference efficiency**.

---

## Dataset & Preprocessing

* **Source:** *Identification of Plant Leaf Diseases Using a 9-layer Deep Convolutional Neural Network* (Arun Pandian & Geetharamani, 2019 — Mendeley Data; 61,486 images across 39 categories).
* **Filtering:** We retain **only non-augmented images** and exclude the `Background_without_leaves` class, leaving **38 leaf condition categories**.
* **Deduplication & Splitting:** Exact (`SHA256`) and perceptual (`pHash`/`dHash`) duplicate detection is run prior to splitting so near-identical images remain grouped in the same partition. Splits are stratified at the duplicate-cluster level:
  * **70%** Training
  * **15%** Validation
  * **15%** Held-out Test (evaluated **only once** after final hyperparameter selection)
* **Input & Augmentations:** `224 × 224` RGB images with model-specific ImageNet normalization; identical random rotations and color jitter applied during training only.

---

## Model Architectures & Training Setup

| Component | Baseline: `ResNet-18` (Full Fine-Tuning) | Proposed: `ViT-Tiny` + LoRA |
| :--- | :--- | :--- |
| **Backbone** | ImageNet-pretrained `resnet18` | ImageNet-pretrained `vit_tiny_patch16_224` (~5.7M params) |
| **Adaptation Strategy** | All backbone + head layers unfrozen | Backbone frozen; LoRA adapters on attention projections + trainable 38-class head |
| **LoRA Hyperparameters** | N/A | `rank (r) = 8`, `alpha = 16`, `dropout = 0.05` |
| **Loss & Optimizer** | Cross-Entropy Loss, AdamW | Cross-Entropy Loss, AdamW |
| **LR Schedule & Precision** | Cosine decay, FP16 mixed precision | Cosine decay, FP16 mixed precision |
| **Batch Size & Duration** | Batch size `64` (with grad accum if needed), `10–15` epochs | Batch size `64` (with grad accum if needed), `10–15` epochs |
| **Tuning & Final Runs** | 2 LR trials → best config run across **3 seeds** (`42, 123, 456`) | 2 LR trials → best config run across **3 seeds** (`42, 123, 456`) |

---

## Evaluation & Statistical Uncertainty

* **Primary Metrics:** Held-out Top-1 Accuracy and **Macro F1** (primary checkpoint selection metric to account for class imbalance), plus per-class F1 scores and confusion matrices.
* **Efficiency Metrics:** Trainable parameter count and percentage, checkpoint/adapter footprint (MB), wall-clock training time, peak GPU VRAM (MB), and single-image (`batch_size=1`) GPU inference latency with standardized warm-up.
* **Uncertainty Estimation:**
  * **Between-seed variance:** Mean ± SD across 3 independent random seeds (controlling weight initialization, data shuffling, and augmentation randomness).
  * **Test-set sampling uncertainty:** Paired bootstrap resampling (`1,000` resamples using identical test indices across both models) to report 95% confidence intervals for individual model scores and paired differences ($\Delta\text{Accuracy}$ and $\Delta\text{Macro F1}$).

---

## Repository Structure

```text
plant-disease-vit-vs-resnet/
├── data/
│   ├── raw/                  # Raw downloaded dataset (ignored in git)
│   └── splits/               # Static train.csv, val.csv, test.csv manifests
├── src/
│   ├── data/
│   │   ├── deduplicate.py    # Exact & perceptual hash duplicate clustering
│   │   ├── make_splits.py    # Stratified group 70/15/15 split generator
│   │   └── dataset.py        # Shared PyTorch Dataset & model-specific transforms
│   ├── models/
│   │   ├── resnet18.py       # Full fine-tuning ResNet-18 builder
│   │   └── vit_lora.py       # ViT-Tiny + PEFT LoRA wrapper & param counter
│   ├── train_resnet.py       # ResNet-18 training loop with Drive checkpointing
│   ├── train_vit_lora.py     # ViT-Tiny + LoRA training loop with Drive checkpointing
│   └── evaluate.py           # Test metrics, paired bootstrap CIs, confusion matrix & latency
├── configs/                  # YAML/JSON hyperparameter & seed configs
├── results/
│   ├── logs/                 # Per-epoch training metrics, VRAM, and environment logs
│   └── figures/              # Confusion matrices, F1 comparisons, efficiency plots
├── requirements.txt
└── README.md
