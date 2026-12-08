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

## Evaluation Metrics

* **Prediction Quality:** `Macro-F1` (primary), `Top-1 Accuracy`, per-class recall, and confusion matrix error analysis.
* **Statistical Rigor:** Paired bootstrap resampling (**1,000 resamples**) on the held-out test set for 95% confidence intervals on `ΔMacro-F1` and `ΔAccuracy`.
* **Efficiency:** Trainable vs. total parameter count, peak GPU memory (`VRAM`), wall-clock training time, and single-image inference latency (`batch size = 1`, CPU/GPU).

---

## Repository Structure

```
plant-disease-vit-vs-resnet/
├── app/                          # Demo UI files
│   ├── main.py
│   └── home_page.jpeg
├── notebooks/                    # Colab notebooks
│   ├── Train_plant_disease.ipynb
│   └── Test_plant_disease.ipynb
├── src/                          # Shared data, model & bootstrap evaluation code
│   ├── dataset.py                # Deduplication, 70/15/15 splits & transforms
│   ├── models.py                 # ResNet-18 & ViT-Tiny + LoRA definitions
│   └── evaluate.py               # Paired bootstrap CIs, confusion matrix & latency
├── results/
│   └── training_hist.json        # Training logs and histories
├── .gitignore
├── requirements.txt
└── README.md
```
