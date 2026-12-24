# Nuclei classified by Nasif's model

Written 2026-12-23 15:07 by `attention_layers/classify_qp.py`.

## Model

- **Average of 3 models:** pooled MLP over Ki67, ER and PR (one network for all three stains, stain given as a one-hot input).
- **Checkpoints:** `pooled_mlp_border10_s42.pt` (seed 42), `pooled_mlp_border10_s43.pt` (seed 43), `pooled_mlp_border10_s44.pt` (seed 44)
- **Architecture:** 111 inputs -> hidden [96, 48, 24, 12, 6] (Linear, BatchNorm, ReLU, dropout) -> 2 classes; 17348 parameters per model.
- **Training:** the 90 annotated training slides, labels Tumor / Non Tumor from the smallest containing annotation; class-balanced sampling (1/n^0.5), border weighting alpha = 10.0, sigma = 20.0 um; Adam lr 0.0001, weight decay 0.001, cosine schedule, 200 epochs, final epoch kept.
- **Inputs:** QuPath feature set `all_derived`; missing values filled with the training median; z-scored with the training mean and SD (all stains together); each slide centred by subtracting its own mean over a sample of its non-ghost detections; clipped at +-20; stain from the slide name.
- **Prediction:** tumour probability averaged over the models; class = `Tumor` if p > 0.5, else `Non Tumor`. The detection's classification probability is that of the chosen class; the tumour probability is also stored as the measurement `Nasif MLP: tumour probability`.
- **Reference results** (these same 18 slides, slide-mean accuracy, from the training runs): average of seeds 42, 43, 44: 93.40% on the annotated nuclei, 89.62% agreement with the previous classifier on all detections.

## What was changed

- Only the class (and a probability measurement) of existing non-ghost detections. No detection was added or removed, so detection IDs are unchanged. Ghost detections and annotations were not touched.
- Each detection was matched to its prediction by its position in the hierarchy and checked by centroid.

## Per slide

| slide | project | detections | classified | ghosts (unchanged) | tumour | read directly (old class) | max centroid error (px) |
|---|---|---|---|---|---|---|---|
| CIS24-000938_ER_1 | qp-6_reference_slides-no_artifacts-no_cells-er | 693,475 | 584,383 | 109,092 | 346,058 | - | 0.009 |
| CIS24-000938_KI67_4 | qp-6_reference_slides-no_artifacts-no_cells-ki67 | 716,193 | 631,976 | 84,217 | 367,781 | - | 0.009 |
| CIS24-000938_PR_0 | qp-6_reference_slides-no_artifacts-no_cells-pr | 685,251 | 535,458 | 149,793 | 302,849 | - | 0.008 |
| FHS24-019049_ER_0 | qp-6_reference_slides-no_artifacts-no_cells-er | 171,733 | 136,164 | 35,569 | 76,822 | - | 0.004 |
| FHS24-019049_KI67_1 | qp-6_reference_slides-no_artifacts-no_cells-ki67 | 215,304 | 167,419 | 47,885 | 91,103 | - | 0.004 |
| FHS24-019049_PR_4 | qp-6_reference_slides-no_artifacts-no_cells-pr | 140,109 | 117,174 | 22,935 | 74,417 | - | 0.004 |
| MIS24-007597_ER_4 | qp-6_reference_slides-no_artifacts-no_cells-er | 327,316 | 245,561 | 81,755 | 173,848 | - | 0.004 |
| MIS24-007597_KI67_0 | qp-6_reference_slides-no_artifacts-no_cells-ki67 | 334,723 | 265,635 | 69,088 | 184,954 | - | 0.005 |
| MIS24-007597_PR_1 | qp-6_reference_slides-no_artifacts-no_cells-pr | 280,831 | 219,639 | 61,192 | 159,580 | - | 0.004 |
| PLS24-009859_ER_0 | qp-6_reference_slides-no_artifacts-no_cells-er | 1,249,293 | 1,056,296 | 192,997 | 436,206 | None 91,624 | 0.006 |
| PLS24-009859_KI67_2 | qp-6_reference_slides-no_artifacts-no_cells-ki67 | 1,218,086 | 983,698 | 234,388 | 374,277 | - | 0.006 |
| PLS24-009859_PR_4 | qp-6_reference_slides-no_artifacts-no_cells-pr | 1,179,500 | 967,426 | 212,074 | 335,622 | Negative 120 | 0.006 |
| RDS24-012921_ER_3 | qp-6_reference_slides-no_artifacts-no_cells-er | 79,273 | 52,833 | 26,440 | 26,675 | Negative 701, 1+ 190, 2+ 4 | 0.004 |
| RDS24-012921_KI67_0 | qp-6_reference_slides-no_artifacts-no_cells-ki67 | 73,047 | 49,476 | 23,571 | 22,998 | - | 0.008 |
| RDS24-012921_PR_4 | qp-6_reference_slides-no_artifacts-no_cells-pr | 35,911 | 22,613 | 13,298 | 10,894 | Negative 600, 1+ 8 | 0.004 |
| RVS24-009627_ER_0 | qp-6_reference_slides-no_artifacts-no_cells-er | 417,912 | 341,260 | 76,652 | 245,553 | - | 0.006 |
| RVS24-009627_KI67_1 | qp-6_reference_slides-no_artifacts-no_cells-ki67 | 446,705 | 378,448 | 68,257 | 266,057 | - | 0.008 |
| RVS24-009627_PR_3 | qp-6_reference_slides-no_artifacts-no_cells-pr | 382,259 | 315,873 | 66,386 | 231,942 | - | 0.005 |

Every detection whose class contains 'ghost' was left unchanged; every other detection was classified, whatever its old class (those the feature loader does not map, e.g. 'Negative' or '1+', were read directly from the project).

<!-- evaluation:start -->
## Evaluation

Added 2026-12-24 16:50 by `attention_layers/evaluate_qp.py`. The predicted class of each nucleus (as written in these projects) is compared with two references from the original reference projects, separately for each stain. Only nuclei with a usable reference label are scored (not ghosts, 'nucleus', Bad Tissue, intensity-only classes such as 'Negative', or unclassified detections). Per-slide columns are fractions with Tumor as the positive class (precision: of the nuclei predicted Tumor, the share that are Tumor; recall: of the Tumor nuclei, the share predicted Tumor; specificity: the same for Non Tumor). In each report, support is the number of reference nuclei of that class, 'accuracy' pools all nuclei of the stain, and the slide-mean accuracy averages the slides.

### Against the pathologist annotations (annotated reference nuclei)

Reference label: class of the smallest annotation containing the nucleus.

#### ER

| slide | nuclei | accuracy | precision (Tumor) | recall (Tumor) | specificity | F1 (Tumor) |
|---|---|---|---|---|---|---|
| CIS24-000938_ER_1 | 3,685 | 0.9539 | 0.9742 | 0.9433 | 0.9676 | 0.9585 |
| FHS24-019049_ER_0 | 2,114 | 0.9475 | 0.9227 | 0.9797 | 0.9136 | 0.9503 |
| MIS24-007597_ER_4 | 2,805 | 0.9832 | 0.9904 | 0.9654 | 0.9942 | 0.9777 |
| PLS24-009859_ER_0 | 6,604 | 0.9697 | 0.8942 | 0.9964 | 0.9609 | 0.9425 |
| RDS24-012921_ER_3 | 1,179 | 0.9856 | 0.9761 | 0.9925 | 0.9798 | 0.9842 |
| RVS24-009627_ER_0 | 3,883 | 0.9694 | 0.9632 | 0.9909 | 0.9287 | 0.9769 |

All ER nuclei:

```
               precision    recall  f1-score   support

         Tumor      0.95      0.98      0.96     8,950
     Non Tumor      0.98      0.96      0.97    11,320

      accuracy                          0.97    20,270
     macro avg      0.97      0.97      0.97    20,270
  weighted avg      0.97      0.97      0.97    20,270

slide-mean accuracy (6 slides): 0.9682
```

#### Ki67

| slide | nuclei | accuracy | precision (Tumor) | recall (Tumor) | specificity | F1 (Tumor) |
|---|---|---|---|---|---|---|
| CIS24-000938_KI67_4 | 2,824 | 0.9465 | 0.9331 | 0.9616 | 0.9315 | 0.9472 |
| FHS24-019049_KI67_1 | 3,713 | 0.7474 | 0.6895 | 0.9028 | 0.5910 | 0.7819 |
| MIS24-007597_KI67_0 | 4,125 | 0.9290 | 0.9263 | 0.9610 | 0.8779 | 0.9433 |
| PLS24-009859_KI67_2 | 2,465 | 0.9748 | 0.9820 | 0.9537 | 0.9886 | 0.9676 |
| RDS24-012921_KI67_0 | 1,242 | 0.8140 | 0.7949 | 0.8673 | 0.7559 | 0.8295 |
| RVS24-009627_KI67_1 | 2,835 | 0.9069 | 0.9769 | 0.8918 | 0.9458 | 0.9324 |

All Ki67 nuclei:

```
               precision    recall  f1-score   support

         Tumor      0.88      0.93      0.90     9,468
     Non Tumor      0.90      0.84      0.87     7,736

      accuracy                          0.89    17,204
     macro avg      0.89      0.88      0.89    17,204
  weighted avg      0.89      0.89      0.89    17,204

slide-mean accuracy (6 slides): 0.8864
```

#### PR

| slide | nuclei | accuracy | precision (Tumor) | recall (Tumor) | specificity | F1 (Tumor) |
|---|---|---|---|---|---|---|
| CIS24-000938_PR_0 | 771 | 0.9351 | 0.9278 | 0.9580 | 0.9064 | 0.9427 |
| FHS24-019049_PR_4 | 599 | 0.9549 | 0.9314 | 0.9909 | 0.9111 | 0.9602 |
| MIS24-007597_PR_1 | 1,452 | 0.8939 | 0.9795 | 0.8472 | 0.9709 | 0.9086 |
| PLS24-009859_PR_4 | 3,177 | 0.9811 | 0.9885 | 0.9690 | 0.9909 | 0.9786 |
| RDS24-012921_PR_4 | 964 | 0.9212 | 0.9707 | 0.8725 | 0.9723 | 0.9190 |
| RVS24-009627_PR_3 | 1,224 | 0.9984 | 1.0000 | 0.9975 | 1.0000 | 0.9987 |

All PR nuclei:

```
               precision    recall  f1-score   support

         Tumor      0.98      0.94      0.96     4,368
     Non Tumor      0.93      0.97      0.95     3,819

      accuracy                          0.95     8,187
     macro avg      0.95      0.96      0.95     8,187
  weighted avg      0.96      0.95      0.95     8,187

slide-mean accuracy (6 slides): 0.9474
```

### Against the previous classifier (all detections of the original projects)

Reference label: the detection's class in the original projects, collapsed to Tumor / Non Tumor; this is agreement with that classifier, not accuracy.

#### ER

| slide | nuclei | accuracy | precision (Tumor) | recall (Tumor) | specificity | F1 (Tumor) |
|---|---|---|---|---|---|---|
| CIS24-000938_ER_1 | 584,383 | 0.8755 | 0.9159 | 0.8789 | 0.8700 | 0.8970 |
| FHS24-019049_ER_0 | 136,164 | 0.9457 | 0.9367 | 0.9661 | 0.9211 | 0.9512 |
| MIS24-007597_ER_4 | 245,561 | 0.9394 | 0.9927 | 0.9270 | 0.9786 | 0.9587 |
| PLS24-009859_ER_0 | 964,672 | 0.9186 | 0.8109 | 0.9952 | 0.8784 | 0.8937 |
| RDS24-012921_ER_3 | 51,938 | 0.9403 | 0.9376 | 0.9456 | 0.9348 | 0.9416 |
| RVS24-009627_ER_0 | 341,113 | 0.9727 | 0.9938 | 0.9691 | 0.9829 | 0.9813 |

All ER nuclei:

```
               precision    recall  f1-score   support

         Tumor      0.91      0.94      0.93 1,231,156
     Non Tumor      0.93      0.89      0.91 1,092,675

      accuracy                          0.92 2,323,831
     macro avg      0.92      0.92      0.92 2,323,831
  weighted avg      0.92      0.92      0.92 2,323,831

slide-mean accuracy (6 slides): 0.9320
```

#### Ki67

| slide | nuclei | accuracy | precision (Tumor) | recall (Tumor) | specificity | F1 (Tumor) |
|---|---|---|---|---|---|---|
| CIS24-000938_KI67_4 | 631,976 | 0.8636 | 0.8914 | 0.8764 | 0.8451 | 0.8838 |
| FHS24-019049_KI67_1 | 167,419 | 0.7825 | 0.7464 | 0.8364 | 0.7317 | 0.7888 |
| MIS24-007597_KI67_0 | 264,391 | 0.8507 | 0.9191 | 0.8731 | 0.7892 | 0.8955 |
| PLS24-009859_KI67_2 | 982,473 | 0.9321 | 0.9422 | 0.8865 | 0.9631 | 0.9135 |
| RDS24-012921_KI67_0 | 43,325 | 0.7832 | 0.7027 | 0.7581 | 0.7990 | 0.7294 |
| RVS24-009627_KI67_1 | 378,361 | 0.8780 | 0.9311 | 0.8989 | 0.8218 | 0.9147 |

All Ki67 nuclei:

```
               precision    recall  f1-score   support

         Tumor      0.91      0.88      0.89 1,338,749
     Non Tumor      0.86      0.89      0.88 1,129,196

      accuracy                          0.88 2,467,945
     macro avg      0.88      0.89      0.88 2,467,945
  weighted avg      0.89      0.88      0.88 2,467,945

slide-mean accuracy (6 slides): 0.8484
```

#### PR

| slide | nuclei | accuracy | precision (Tumor) | recall (Tumor) | specificity | F1 (Tumor) |
|---|---|---|---|---|---|---|
| CIS24-000938_PR_0 | 535,458 | 0.8600 | 0.8496 | 0.8974 | 0.8169 | 0.8728 |
| FHS24-019049_PR_4 | 117,174 | 0.9395 | 0.9434 | 0.9607 | 0.9044 | 0.9520 |
| MIS24-007597_PR_1 | 219,639 | 0.8874 | 0.9712 | 0.8850 | 0.8968 | 0.9261 |
| PLS24-009859_PR_4 | 967,306 | 0.9299 | 0.9315 | 0.8745 | 0.9623 | 0.9021 |
| RDS24-012921_PR_4 | 22,005 | 0.8927 | 0.9677 | 0.8394 | 0.9630 | 0.8990 |
| RVS24-009627_PR_3 | 315,873 | 0.9392 | 0.9882 | 0.9329 | 0.9610 | 0.9598 |

All PR nuclei:

```
               precision    recall  f1-score   support

         Tumor      0.93      0.90      0.91 1,150,583
     Non Tumor      0.89      0.92      0.91 1,026,872

      accuracy                          0.91 2,177,455
     macro avg      0.91      0.91      0.91 2,177,455
  weighted avg      0.91      0.91      0.91 2,177,455

slide-mean accuracy (6 slides): 0.9081
```


Matching:
- annotated: 45,661 nuclei scored; 0 reference nuclei without a prediction, 0 dropped for a centroid mismatch (> 1.0 px).
- previous: 6,969,231 nuclei scored; 0 reference nuclei without a prediction, 0 dropped for a centroid mismatch (> 1.0 px).

<!-- evaluation:end -->
