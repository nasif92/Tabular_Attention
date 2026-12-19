# Tabular_Attention
# Ghost-filtered nucleus classification: session log

**Project:** Tumor vs Non-Tumor nucleus classification in Ki67, ER and PR IHC slides
**Repo:** `/mnt/NAS/MAGEE/MLP_ANN/LEMON` (LEMON_QuPath), machine *gilbert* (2 × RTX A6000, GPU 0 and GPU 1)
**Date of write-up:** 2026-12-15

---

## 0. TL;DR (updated 2026-12-17)

Slide-mean accuracy. "Annotated" = pathologist-annotated nuclei on the 18 reference slides. "All detections" = every non-ghost reference detection, labelled by the existing classifier, so it measures agreement.

1. **Centring per slide is the main result.** Subtracting each slide's mean (from a random sample of its non-ghost detections) after the z-score gives the per-stain MLP +7 on Ki67 annotated and +10 on all detections. That is more than any architecture or encoder. A 17k-parameter MLP with centring and a stain input remains the model to beat.
2. **One pooled model with a stain one-hot** beats per-stain models: 88.44 / 96.49 / 93.13 annotated and **84.38 / 92.93 / 90.11 on all detections** (centred, no Delaunay). This is the best model for whole slides.
3. **Whole slides are harder than annotated regions, mostly at tumour–stroma borders.** Accuracy within 20 µm of a nucleus of the other class is 75.6 / 84.4 / 76.7, against 95.2 / 97.2 / 89.2 further away. 36–41% of detections are near a border, against 1–2% of annotated nuclei. Gains on annotated nuclei often shrink or reverse on whole slides:
   - Delaunay: best annotated (89.15 / 96.31 / 93.87) but −0.6 to −0.9 on all detections.
   - Fusion with image embeddings: see 4.
4. **Self-supervised encoders (10 µm crops):**
   - Our MoCo v3 ViT-S/8, pretrained on our IHC nuclei, beats LEMON once both are centred: about +1 alone, +0.1 to +0.4 in fusion. Uncentred, they tie.
   - 10× more pretraining slides (913 against 90) gave no gain. LoRA fine-tuning of LEMON overfit (ER −0.9, PR −2.5).
   - Centred fusion (our encoder + 108 QuPath features) gives the best annotated PR, 95.5, and Ki67 89.0. On all detections, QuPath alone still wins Ki67 and ER, and PR gains only +0.4.
5. **Attention and set models do not beat the centred MLP** (one seed each, preliminary):
   - Set transformer: level on Ki67 and ER annotated, 2–3 below on PR. Best ER on all detections (93.11).
   - `hier` and pairwise attention: 0.5–4 points below the per-stain MLP, mostly on whole slides.
   - Set transformer + LEMON (PCA 64), Ki67: +0.4 over the set transformer alone, still below the QuPath MLP on all detections. Centring the embedding makes no clear difference there.
   - Before centring, attention beat the MLP, so it was mostly compensating for slide shifts.

**In one line:** normalising each slide matters more than model capacity. The next gains are more likely to come from better labels at tissue borders and IHC-aware pretraining (keeping DAB colour) than from bigger classifiers.

Presentation: Slides artifact "Tumour nucleus classification in breast IHC" (24 slides, 2026-12-17).

---

## 1. How the session started

1. **Before the new data**, we were re-running earlier experiments with the QuPath (paquo) loader:
   - Nuc2Vec re-embedding (uncentred first);
   - a Nuc2Vec ViT-S/16 encoder mirroring the paper (same training, warm-up and augmentations);
   - attention layers that use embeddings as image tokens;
   - a pooled model with the stain taken from the slide name.
2. **New data:** ghost-filtered detections became available.
   - Training (phases 1–3): `/mnt/NAS/QuPath_Projects_AA/cellpose-dino-cls/phases_1_to_3-ghosts_filtered`
   - Reference (test): `.../qp-6_reference_slides-ghosts_filtered`. The PR reference folder was later renamed `...-no_cells-pr`, and `config.py` lines 16 and 32 were updated.
3. **Decisions:**
   - From now on, all nuclei are extracted with **paquo**. No more geojsons.
   - Run everything **uncentred first, then centred**. Run the **MLP first**, both pooled and per-stain.
   - Include the new **Delaunay features**.
   - Check data coverage and confirm that all 112 features are used.
   - Delete the old caches.

---

## 2. Data

### 2.1 Ghost handling and labels (in `qp_loader.py`)

**Excluded:**
- detections classed `ghost-area` or `ghost-dab_hem` (the per-detection ghost filter);
- `GHOST` annotations.

A ghost detection that sits inside a labelled annotation is also dropped.

**Labels:**
- Detections carry no classes of their own. Each nucleus takes the class of the **smallest annotation that contains it**: Tumor or Non-Tumor.
- **All-detections set** (unannotated nuclei): labelled with the other classifier's detection classes.
  - PR classes are intensity-scored (`Tumor: 2+`), so the label is split at ":" and the first part kept. Before this fix, PR had only 10 usable nuclei.
  - ER slide RDS24-012921_ER_3 has every detection classed `nucleus`, so it has no all-detection labels.

### 2.2 Coverage (training = annotated nuclei in phases 1–3)

| Stain | Train nuclei | % tumour | Train slides | Reference nuclei |
|---|---|---|---|---|
| Ki67 | 152,620 | 49.0% | 30 | 17,204 |
| ER | 137,534 | 41.7% | 30 | 20,270 |
| PR | 153,131 | 42.4% | 30 | 8,187 |

- Phase 1 supplies 65–72% of each stain's training nuclei.
- The ER reference set drops 9,620 `Ignore*` nuclei.
- `TextStomLow` (15 PR nuclei) is a typo of `TextStromLow`.
- An earlier "466k ER" count was a stale three-stain cache, not real ER data.

### 2.3 Features

- **108 QuPath features** per nucleus (`all_derived`), all used (checked).
- **+4 Delaunay features:** `Delaunay: Num neighbors`, `Mean distance`, `Min distance`, `Max distance`. These give **112 features**, plus 3 stain one-hot inputs in the pooled model (115 inputs).
- A handful of DAB Haralick values are missing on training slides (<0.05%); they are median-filled.
- **Scan resolution:** 0.263 µm/px at 40×.

### 2.4 Evaluation

- **Metric:** slide-mean accuracy on the annotated ghost-filtered reference nuclei, 6 reference slides per stain.
- **Seeds:** 3 (42, 43, 44), mean reported.
- **Split:** train on the phase 1–3 slides, test on the reference slides. Never mixed.

---

## 3. Code changes

**`attention_layers/qp_loader.py`** (rewritten, compact)
- Paquo is the single source.
- Caches are keyed on `data.qpdata` modification times only. (`project.qpproj` is rewritten whenever a project is opened, which used to invalidate the cache.)
- `load_cached()` reads the cache only.
- `slide_stats()` gives the centring statistics.
- `sample_points()` is used for pretraining crops.
- The ghost check runs after the bounding-box test, for speed.
- Multi-stain loads go per stain.

**`attention_layers/train_attn.py`** (trimmed, then extended). One script for everything:
- `--model mlp|pairwise|hier`
- `--stain_input`, `--stain_mode first|every|heads`, `--stain_norm`, `--stain_balance`
- `--extra_features` (Delaunay)
- `--input qupath|emb|fusion` with `--emb`
- `--centre none|all`
- `--source qupath` (default; geojson only when asked)
- `--all_detections`

**Other scripts**
- `make_qp_manifest.py`: builds the nuclei/WSI manifest from the paquo loader.
- `coverage.py`: per-stain coverage report from the caches.
- `nuc2vec/`: `--arch resnet34|vits16|vits8`.
- `vit_mirror/`: `prepare.py`, `pretrain_moco.py`, `embed_vit.py`, `probe.py`, `finetune_lora.py` (single fine-tuning file with crop extraction built in).

**Housekeeping**
- Duplicate `*_full.py` files were removed.
- Old caches were deleted.
- Runs are launched as `nohup` scripts, not tmux.

---

## 4. Training setup and models

### 4.1 Preprocessing

1. Global z-score of every feature, using training-set statistics.
2. **Centring (`--centre all`):**
   - For each slide, compute the whole-slide mean from up to 50k sampled non-ghost detections.
   - Subtract it from that slide's nuclei after the z-score.
   - This removes slide-level stain and scanner shifts.

### 4.2 MLP baseline (per stain)

```
input (108 features, or 112 with Delaunay)
→ Linear 96 → BatchNorm → ReLU → Dropout
→ Linear 48 → BatchNorm → ReLU → Dropout
→ Linear 24 → BatchNorm → ReLU → Dropout
→ Linear 12 → BatchNorm → ReLU → Dropout
→ Linear 6  → BatchNorm → ReLU → Dropout
→ Linear 2  (Tumor / Non-Tumor), cross-entropy
```

- A separate model is trained for each stain.
- Training: class-balanced sampling (weights 1/n^0.5), cross-entropy, Adam lr 1e-4, weight decay 1e-3, cosine schedule over 200 epochs, gradient clipping 5, dropout 0.1, batch 1024; the final epoch is kept.

### 4.3 Pooled MLP (one model, all 3 stains)

- A single model is trained on Ki67 + ER + PR together, about 443k nuclei from 90 slides.
- The stain (taken from the slide name) enters as a **one-hot input** `s ∈ {0,1}³`, concatenated to the features.
- Exact computation at the first layer:

  `h₁ = Dropout(ReLU(BN(W_x·x + W_s·s + b)))`

  - `W_s` is 96×3 = 288 extra weights.
  - Because `s` is one-hot, `W_s·s` picks out one column, so each stain gets its **own learned 96-d bias** on the first hidden layer.
  - All other weights are shared across stains.
- Variants tested:
  - `--stain_mode every`: the one-hot is fed into every hidden layer.
  - `--stain_mode heads`: a separate output head per stain.
  - `--stain_norm`: z-score per stain instead of globally.
  - `--stain_balance`: equal sampling of stains per batch.
  - No stain input at all.

### 4.4 Parameter counts

| Model | Parameters |
|---|---|
| Per-stain MLP (108 features) | 17,060 |
| Per-stain MLP + Delaunay | 17,444 |
| Pooled MLP (stain input) | 17,348 |
| **Pooled MLP + Delaunay** | **17,732** |
| Pooled, `stain_mode every` | 18,002 |
| Pooled, `stain_mode heads` | 17,760 |
| Exp 1 attention (pairwise) | 17,218 |
| `hier` attention | 44,194 |

### 4.5 Attention models

**Exp 1 (`--model pairwise`)**
- Features are grouped into local groups (shape, intensity, texture) and neighbourhood groups; each feature becomes a 16-d token.
- Each listed pair of groups (shape-intensity, shape-texture, intensity-texture) cross-attends in **both directions with its own weights**: target queries, source keys and values, residual, feed-forward.
- Each group averages the outputs it received; the mean of each group's tokens goes to the head. The neighbourhood groups reach the head without attention.
- d 16, 2 heads, 17,218 parameters.

**`hier` (Hierarchical cross-attention)**
- Each feature is a **16-d token**, in the same groups as Exp 1.
- Attention runs in three sets:
  1. **Set 1, local pairs:** the same local group pairs as Exp 1, each two-way with its own weights; a pair's output is both updated token sets joined.
  2. **Set 2, neighbourhood pairs:** the same pairs on the neighbourhood groups.
  3. **Set 3, local ↔ neighbourhood:** each local pair output cross-attends its neighbourhood counterpart, two-way.
- The mean of each set-3 output is concatenated and goes to the head. d 16, 2 heads, 44,194 parameters.
- **With image embeddings:** a 128-d embedding is reshaped into **8 tokens of 16 dimensions** and added as extra tokens.

---

## 5. Results: QuPath features (slide-mean accuracy %, mean of 3 seeds)

### 5.1 MLP and attention (84 runs)

| Model | Centring | Ki67 | ER | PR |
|---|---|---|---|---|
| Per-stain MLP | none | 81.16 | 91.48 | 88.94 |
| Per-stain MLP | centred | 88.07 | 95.11 | 91.77 |
| Per-stain MLP + Delaunay | centred | 88.84 | 95.54 | 90.46 |
| Pooled MLP (stain input) | centred | 88.44 | **96.50** | 93.14 |
| **Pooled MLP + Delaunay** | **centred** | **89.15** | 96.32 | **93.87** |
| Exp 1 attention (pairwise) | centred | 86.25 | 94.57 | 90.21 |
| `hier` attention | centred | 87.08 | 94.80 | 88.85 |

Observations:
- **Centring** gives the largest single gain.
- **Uncentred**, the attention models beat the per-stain MLP. **Centred**, they fall below it, so attention was mostly compensating for slide shifts.
- **Delaunay** helps Ki67 and ER in the per-stain model and helps the pooled model, but lowers per-stain PR.
- **Pooling** helps ER and PR most. The pooled model has more data, and ER and PR share biology.

### 5.2 Stain-handling ablations (pooled + Delaunay, centred)

| Variant | Ki67 | ER | PR |
|---|---|---|---|
| Stain one-hot at first layer (default) | **89.15** | **96.32** | 93.87 |
| No stain input | 88.94 | 95.99 | 91.83 |
| Balanced stain sampling | 88.75 | 96.24 | **94.24** |
| Per-stain z-score | 88.92 | 95.88 | 92.25 |
| Balanced + per-stain z-score | 88.93 | 96.01 | 93.00 |
| `stain_mode every` | 89.13 | 96.07 | 93.84 |
| `stain_mode heads` | 88.08 | 96.38 | 93.01 |

- The stain input matters most for **PR**: removing it costs about 2 points.
- Fancier stain conditioning doesn't beat the simple first-layer per-stain bias.

### 5.3 All-detections test (MLPs, 3 seeds; run 2026-12-16)

- **What is scored:** every non-ghost detection on the reference slides, labelled by the other classifier's detection classes. Tumor → Tumor; Stroma and Immune cells → Non Tumor.
- **What is dropped:** `nucleus` and `BadTissue`. ER slide RDS24-012921_ER_3 was relabelled on 2026-12-16 (Tumor 26,428; Stroma 23,377; NON-Tumor 1,553; Immune 580), so ER is scored on all 6 slides. `NON-Tumor` and `Necrosis` map to Non Tumor.
- **What the score means:** agreement with that classifier, not accuracy against pathologist ground truth.
- **PR labels:** these needed the ":" fix in `qp_loader._mark`, because PR classes are intensity-scored (`Tumor: 2+`). PR then has 2.18M labelled detections.

| MLP | Centring | Delaunay | Ki67 annot. | Ki67 all det. | ER annot. | ER all det. | PR annot. | PR all det. |
|---|---|---|---|---|---|---|---|---|
| per-stain | none | no | 81.16 | 73.99 | 91.48 | 86.79 | 88.94 | 84.42 |
| per-stain | none | yes | 82.04 | 73.51 | 91.66 | 86.95 | 89.85 | 85.22 |
| per-stain | centred | no | 88.07 | 84.13 | 95.11 | 92.16 | 91.76 | 89.26 |
| per-stain | centred | yes | 88.84 | 83.65 | 95.55 | 91.89 | 90.46 | 88.40 |
| pooled | none | no | 82.91 | 76.68 | 92.75 | 88.41 | 90.28 | 86.46 |
| pooled | none | yes | 83.56 | 75.93 | 92.35 | 87.41 | 90.93 | 85.82 |
| **pooled** | **centred** | **no** | 88.44 | **84.38** | **96.49** | **92.93** | 93.13 | **90.11** |
| pooled | centred | yes | **89.15** | 83.80 | 96.31 | 92.04 | **93.87** | 89.49 |

**Findings**
- **Rankings hold on whole slides.** Centred beats uncentred, and pooled beats per-stain, on every stain.
- **Centring matters even more on whole slides.** Per-stain Ki67 gains +10.1 on all detections, against +6.9 on annotated nuclei.
- **Delaunay helps on annotated nuclei but hurts on whole slides.** With the pooled, centred model it changes all-detection scores by Ki67 −0.6, ER −0.9 and PR −0.6. On Ki67 and ER, every Delaunay seed is below every seed without it. The likely reason is that density features from curated regions carry over poorly to sparse areas, edges and crowded clusters.
- **Best whole-slide model: pooled, centred, no Delaunay** (84.4 / 92.9 / 90.1). Adding the sixth ER slide raised ER all-detection scores by 0.1–1.0 and changed no ranking. Pooled + Delaunay stays best on the annotated set.
- **Score gaps:** annotated vs all-detection scores differ by about 3–4 points centred and 6–7 uncentred. Part of that gap is likely the other classifier's own errors.

---

## 6. Results: image embeddings

### 6.1 Encoders used

| Encoder | Notes |
|---|---|
| **Nuc2Vec ResNet34** | Our pretraining (`runs/pooled`) |
| **Nuc2Vec ViT-S/16** | timm, mirrors the Nuc2Vec paper recipe (`runs/pooled_vits16`) |
| **LEMON ViT-S/8** | Released weights `lemon_vits8.pth.tar`, frozen, 40 px input. Crops at **10 µm** (≈38 px at 0.263 µm/px, so it matches LEMON's input) and **50 µm** (resized to 40 px). |

### 6.2 Fusion: embedding + QuPath features into the pooled MLP + Delaunay (centred)

| Input | Ki67 | ER | PR |
|---|---|---|---|
| QuPath only (baseline) | **89.15** | **96.32** | 93.87 |
| + Nuc2Vec ResNet | 89.07 | 95.99 | 92.25 |
| + Nuc2Vec ViT | 88.84 | 95.78 | 92.15 |
| **+ LEMON 10 + 50 µm** | 88.77 | 95.87 | **95.35** |

- LEMON fusion seeds: Ki67 88.96 / 88.51 / 88.86; PR 95.51 / 95.50 / 95.05.
- **LEMON adds +1.5 on PR**, consistently across all seeds.

### 6.3 LEMON alone (no QuPath features)

| Model | Ki67 | ER | PR |
|---|---|---|---|
| Pooled MLP on LEMON 10 + 50 µm | 83.82 | 92.92 | 94.68 |
| Logistic regression, 50 µm (paper-style probe) | 83.40 | 91.44 | 91.83 |
| Logistic regression, 10 µm | 80.37 | 87.03 | 89.50 |

- **50 µm context beats the nucleus-only 10 µm view** on our task.
- LEMON alone is far below QuPath features on Ki67 and ER, but on PR it is already above the per-stain QuPath MLP.

---

## 7. Mirroring LEMON: our own pretraining (arm A)

### 7.1 What the LEMON paper did (arXiv 2603.25802)

**Pretraining**
- MoCo v3 contrastive learning on ViT-S/8.
- 40×40 px cells at 40×; 10M cells from about 10k TCGA slides.
- 150 epochs × 1M images, batch 4096.
- Augmentations:
  - rotation 360°;
  - RandomResizedCrop (0.32, 1);
  - horizontal flip;
  - colour jitter (0.6, 0.7, 0.5, 0.2) with p = 0.8;
  - greyscale p = 0.2;
  - random erasing p = 0.3;
  - Gaussian blur σ 0.1–2.

**Evaluation**
- Logistic regression on frozen features. No fine-tuning.

**Code**
- No training code or hyperparameters released; the Hugging Face page has inference only.
- LEMON *is* a MoCo v3 ViT-S/8: standard MoCo v3, trained on cells.

### 7.2 Our arm A

1. `prepare.py`: 6,000 non-ghost nuclei sampled per training slide (90 slides), saved as 56 px crops at 0.25 µm/px.
2. `pretrain_moco.py`: MoCo v3 ViT-S/8 trained from scratch.
   - timm `vit_small_patch8_224` with `img_size=40`.
   - LEMON's augmentations, run on the GPU.
   - Frozen patch embedding (MoCo v3's stop-grad trick).
   - AdamW, weight decay 0.1, contrastive (InfoNCE) loss with temperature 0.2, momentum encoder.
   - Speed: 3,957 img/s, so about 10.5 h for the full run.
3. Then `embed_vit.py` produces 384-d CLS embeddings, `probe.py` runs a logistic-regression probe, and fusion uses the MLP.

**Collapse**
- At the default lr (1.5e-4 × batch/256), the loss fell to about chance-level and then blew up:
  - at **epoch 23** (lr 1.38e-3);
  - again at **epoch 36** (2.2e-3).
- This is the known MoCo v3 ViT instability: the learning rate was too high for this batch and data.

**Fix**
- `--lr 5e-5 --clip_grad 3`.
- Rollback checkpoints every 10 epochs.

**Status**
- The restart on GPU 1 exited with code 2, probably because it ran an older `pretrain_moco.py` without `--clip_grad`.
- **Not yet rerun.**

---

## 8. LoRA fine-tuning of LEMON

### 8.1 Setup (`finetune_lora.py`, pooled: one model for all 3 stains)

**Backbone and adapters**
- LEMON ViT-S/8; the original weights stay **frozen**.
- LoRA adapters: rank 8, alpha 16, on all 24 attention qkv/proj layers.
- 221,184 trainable parameters. B is initialised to zero, so the model is identical to LEMON at the start.

**Head**
- The same MLP as in section 4.2.
- Input:
  - **LoRA only:** [384-d CLS, stain one-hot].
  - **LoRA + QuPath:** [384-d CLS, 112 QuPath + Delaunay features, stain one-hot].

**Training**
- Cross-entropy, Tumor vs Non-Tumor.
- Epochs 1–2: head only. Then the adapters (lr 3e-4) and head (lr 1e-3) train together, 20 epochs in total.
- Augmentation: rot90, flip, ±4 px shift.
- 10 µm crops only.

**Frozen baseline**
- The same pipeline with no LoRA: frozen LEMON + head.

### 8.2 Results (all arms: seeds 42, 43, 44)

| Arm | Ki67 | ER | PR |
|---|---|---|---|
| Frozen LEMON + head | 81.77 | **89.01** | **91.16** |
| LoRA only (3 seeds) | **82.31** | 88.13 | 88.64 |
| LoRA + QuPath (3 seeds) | 89.29 | 95.73 | 93.86 |
| *(Pooled MLP + Delaunay, no images)* | *89.15* | *96.32* | *93.87* |

**LoRA only vs frozen**
- Seeds (Ki67 / ER / PR): s42 82.41 / 88.29 / 88.76; s43 82.46 / 87.96 / 87.99; s44 82.06 / 88.13 / 89.16.
- Ki67 +0.54.
- **ER −0.88 and PR −2.52**: every LoRA seed is below every frozen seed on these two stains. LoRA overfits the training slides even with pooled data.

**LoRA + QuPath**
- Seeds (Ki67 / ER / PR): s42 89.18 / 95.64 / 93.74; s43 89.27 / 95.84 / 93.30; s44 89.43 / 95.71 / 94.55.
- Against the plain pooled MLP + Delaunay: Ki67 +0.14, ER −0.59, PR −0.01. In effect a tie, using a ViT of about 22M parameters (frozen, plus 221k trainable LoRA weights) against an MLP of 17.7k.
- Below frozen LEMON fusion on PR (95.35).

**Weak Ki67 slides stay weak in every model**
- FHS24-019049 ≈ 0.74.
- RDS24-012921 ≈ 0.82.

**Recommendation**
- Stop LoRA in this form.
- Retry only with:
  - the 50 µm crop;
  - rank 4;
  - about 5 epochs;
  - early stopping on held-out patients.
- Frozen LEMON + head (fusion) is the better use of LEMON for now.

---

## 9. Issues hit and fixed

| Issue | Fix |
|---|---|
| Key mismatches between QuPath and geojson nuclei | `qp|` key prefix |
| 168 PR nuclei with no embedding | Dropped nuclei that lack an embedding |
| Slow first reads | Ghost check moved after the bounding-box test |
| Pooled runs re-reading all stains | Loads go per stain |
| Cache invalidated by opening a project | Cache key uses `data.qpdata` mtimes only |
| Crash on an empty set with `--stain_input` | One-hot built with explicit `np.zeros` |
| PR reference folder renamed | `config.py` updated |
| Only 10 PR all-detection labels | Split intensity classes at ":" |
| Runs dying with the terminal | `nohup` scripts (no tmux) |
| Arm A collapse | Lower lr, gradient clipping, rollback checkpoints |

---

## 10. Open items / next steps

1. **Arm A rerun on GPU 1** with the fixed `pretrain_moco.py` (`--lr 5e-5 --clip_grad 3`). Then embed, probe and fuse, and compare with LEMON.
2. **PR all-detections check** of the frozen LEMON fusion. Use the fixed `run_pr_alldet.sh` and delete the wrong outputs first (keep the caches).
3. **Matched control:** frozen 10 µm LEMON + QuPath, to isolate what LoRA adds or costs.
4. **LoRA:** all arms are final (3 seeds). Stop, or retry only with the restraint listed in 8.2.
5. **MoCo v3 on 913 slides (arm big, 2026-12-17):**
   - Data: 2.73M class-balanced crops (3,000 per slide) from Abhineet's detection folders, reference cases excluded. Same recipe as arm A (lr 5e-5, gradient clipping 3); final loss 3.93.
   - 10 µm linear probe (Ki67 / ER / PR):

     | Encoder | Ki67 | ER | PR |
     |---|---|---|---|
     | Arm big (913 slides) | 81.04 | 87.49 | 90.77 |
     | Arm A (90 slides) | 81.00 | 87.15 | 89.43 |
     | LEMON | 80.37 | 87.03 | 89.50 |

   - Reading: 10× the slides gives PR +1.3, ER +0.3 and Ki67 nothing. A likely limit is LEMON's H&E colour augmentation (hue jitter, greyscale), which discards DAB staining. Next: an IHC-aware augmentation ablation.
   - Still missing from the crops: 177 ODX-August slides (no image found at the stored path) and FHS24-022617_ER_2 (corrupt project). Some projects are StarDist rather than Cellpose-DINO.
6. **10 µm encoders on all detections, uncentred vs per-slide centred (2026-12-17):**
   - Test set: 20k random labelled detections per reference slide (360k in total).
   - Classifier: linear probe trained on annotated training nuclei.
   - Crops: 10 µm, 40 px for all three encoders.
   - Centring: subtract each slide's mean embedding (`vit_mirror/centre_emb.py`). Means come from random whole-slide samples: 6k per training slide, and the 20k all-detections sample per reference slide.

     | Encoder | Centring | Ki67 | ER | PR |
     |---|---|---|---|---|
     | LEMON | none | 74.55 | 83.93 | 84.74 |
     | Arm A | none | 74.84 | 83.77 | 84.42 |
     | Arm big | none | 74.98 | 84.44 | **84.83** |
     | LEMON | centred | 76.12 | 84.61 | 81.64 |
     | Arm A | centred | **76.71** | 84.97 | 81.86 |
     | Arm big | centred | **76.71** | **85.45** | 82.54 |
     | *QuPath MLP (pooled, centred)* | | *84.38* | *92.93* | *90.11* |

   - Annotated probe for comparison: arm big uncentred 81.04 / 87.49 / 90.77, centred 83.30 / 89.27 / 89.83.
   - Reading:
     - All three encoders are within about 1 point of each other. Arm big is slightly ahead in every row, by 0.1–0.9.
     - Centring has the same effect on every encoder: Ki67 +1.6 to +1.9, ER +0.7 to +1.2, PR −2.3 to −3.1. For PR, slide-level DAB carries signal.
     - The 10 µm view sets the ceiling, not the pretraining data.
   - Uncentred fusion with 108 QuPath features (pooled) hurt on all detections: arm big 82.95 / 91.87 / 89.57.
7. **Pooled MLP on 10 µm embeddings, alone and fused with the 108 QuPath features (centred, no Delaunay), 3 seeds (2026-12-17):**

   | Input | Ki67 annot. | Ki67 all det. | ER annot. | ER all det. | PR annot. | PR all det. |
   |---|---|---|---|---|---|---|
   | LEMON, uncentred | 81.48 | 75.03 | 88.82 | 85.32 | 90.51 | 85.07 |
   | Arm A, uncentred | 81.69 | 74.98 | 88.26 | 85.02 | 89.57 | 84.54 |
   | Arm big, uncentred | 81.90 | 75.30 | 88.50 | 85.31 | 90.20 | 84.62 |
   | LEMON, centred | 83.91 | 76.86 | 91.66 | 87.73 | 92.04 | 86.66 |
   | Arm A, centred | 84.39 | 77.96 | 91.84 | 88.37 | 92.79 | 87.42 |
   | Arm big, centred | **84.95** | **78.20** | **92.26** | **88.80** | 92.69 | 87.29 |
   | Fusion LEMON, uncentred | 88.58 | 82.86 | 95.30 | 91.50 | 94.05 | 90.02 |
   | Fusion arm A, uncentred | 88.71 | 82.95 | 95.14 | 91.87 | 92.94 | 89.77 |
   | Fusion arm big, uncentred | 88.73 | 82.95 | 95.00 | 91.87 | 92.75 | 89.57 |
   | Fusion LEMON, centred | 88.85 | 82.66 | 95.44 | 91.48 | 95.25 | 90.29 |
   | Fusion arm A, centred | 88.71 | 82.91 | 95.68 | 92.04 | **95.51** | **90.76** |
   | Fusion arm big, centred | **89.01** | **83.07** | 95.51 | 91.74 | 95.47 | 90.54 |
   | *QuPath only (pooled, centred)* | *88.44* | ***84.38*** | ***96.49*** | ***92.93*** | *93.13* | *90.11* |

   - Reading:
     - **Centring the embeddings helps the MLP head much more than the linear probe:** about +3 on every stain and both test sets. PR gains too, unlike in the probe.
     - **Centred fusion gives the best annotated PR of any model on the new data:** 95.5, +2.4 over QuPath only. Annotated Ki67 is +0.6. On all detections, fusion only matches or loses to QuPath alone: PR +0.4–0.7, Ki67 −1.3, ER −0.9 to −1.2.
     - Arm A and arm big are about equal throughout. Our centred encoders are slightly ahead of centred LEMON: embedding alone by about +1 on Ki67 and ER, fusion by +0.1 to +0.4.
8. **Set transformer `shuf48_norm` on the ghost-filtered data (seed 42 only, preliminary; 2026-12-17):**
   - Setup: `set_transformers/train_partition.py`, ported to qp_loader. Per stain, sets of 48 random same-slide nuclei, centred, 108 features, 74,178 parameters.

     | | Ki67 annot. | Ki67 all det. | ER annot. | ER all det. | PR annot. | PR all det. |
     |---|---|---|---|---|---|---|
     | Set transformer `shuf48_norm` | 87.84 | 83.15 | 96.20 | **93.11** | 89.87 | 87.11 |
     | MLP, per stain, centred | 88.07 | 84.13 | 95.11 | 92.16 | 91.76 | 89.26 |
     | MLP, pooled, centred | **88.44** | **84.38** | **96.49** | 92.93 | **93.13** | **90.11** |

   - Reading:
     - ER: above the per-stain MLP (+1.1 / +1.0) and level with the pooled MLP. Its 93.11 is the best ER all-detections score so far.
     - Ki67: slightly below. PR: clearly below (−3 against pooled).
     - The old-data advantage of the set transformer does not carry over.
   - `hier` attention, same setting (per stain, centred, d_token 16, seed 42): Ki67 88.02 / 83.00, ER 94.40 / 90.47, PR 88.95 / 85.93 (annotated / all detections). Pairwise (17,234 parameters): Ki67 86.42 / 83.14, ER 94.64 / 91.42, PR 90.59 / 86.91; below the per-stain MLP on every stain. Set transformer + LEMON 10 µm (PCA 64, uncentred embedding), Ki67: 88.24 / 83.54, all detections on the 20k-per-slide sample (+0.4 / +0.4 over the QuPath-only set model; best fusion on Ki67 all detections, still below the QuPath MLP's 84.38). With the centred LEMON embedding: 88.75 / 83.03, so centring the embedding gives +0.5 annotated and −0.5 all detections: no clear benefit inside the set transformer, which already sees 48 nuclei of the same slide. Ki67 is level with the MLP on annotated nuclei and 1 point below on all detections; ER and PR are below on both (PR −4.2 / −4.2 against the pooled MLP) (CIS24-000938 and PLS24-009859 weakest).
   - Accuracy near the boundary between classes (within 20 µm of a nucleus of the other class), on all detections:

     | Stain | Near a boundary | Further away | Share near |
     |---|---|---|---|
     | Ki67 | 75.6 | 95.2 | 41% |
     | ER | 84.4 | 97.2 | 36% |
     | PR | 76.7 | 89.2 | 37% |

     On annotated regions only 1–2% of nuclei are near a boundary. Tumour–stroma interfaces explain much of the gap between annotated and all-detections scores.
9. **All-detections evaluation:** MLPs done (section 5.3). Still to do: attention models, LEMON fusion and our own MoCo arm A encoder. Arm A's 10 µm probe already ties LEMON (Ki67 81.00 / ER 87.15 / PR 89.43 vs 80.37 / 87.03 / 89.50).
5. **Port the set transformers** (`train_partition.py`, `train_context.py`) to `qp_loader`. Try pooled attention models.
6. **Arm B:** contrastive continued pretraining starting from LEMON's weights on our data.
7. Update `claude/Ghost_Filtered.md` with sections 6–8.

### Questions for discussion

- Is +1.5 on PR from LEMON fusion worth the crop and embedding pipeline?
- Why does centring help so much? It points to strong slide-level stain and scanner variation.
- Should the two weak Ki67 slides be inspected for annotation or staining issues?
- Should pretraining continue (arm A/B) given that frozen LEMON already underperforms QuPath features on Ki67 and ER?
