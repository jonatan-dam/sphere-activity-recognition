# Machine Learning for Human Activity Recognition: Performance, Robustness and Explainability

Bachelor thesis, B.Sc. Information Technology, Western Norway University of Applied Sciences (HVL), spring 2026.
**Authors:** Hans Christian Gustafsson, Jonatan Dam, Magne Svalland · **Supervisor:** Faiga Alawad

📄 [Thesis (PDF, Norwegian)](docs/thesis.pdf) · 📓 [Main notebook](notebooks/sphere_har.ipynb) · <a href="https://colab.research.google.com/github/jonatan-dam/sphere-activity-recognition/blob/main/notebooks/sphere_har.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>

---

## TL;DR

We classified everyday activities (standing, sitting, walking, lying, transitions…) from smart-home sensor data and compared classical ML models against 1D-CNNs on three axes: **accuracy, robustness and explainability**.

- **Data work beat model complexity.** Our second pipeline (temporal lag/lead features, label-confidence filtering and weighting, merged semantic classes) raised Macro-F1 from **0.25 → 0.45**. Switching to a more complex model did not come close to that gain.
- **Gradient Boosting was the best model overall.** A sequence-based 1D-CNN on raw windows improved over our first CNN but still scored below the tree ensembles. It also costs more to train and is harder to explain.
- **Motion plus location works best.** In sensor ablation, the accelerometer is the strongest single source, and sensor combinations that include it generally score highest. In the final model, SHAP ranks RSSI room-signal features highest, followed by temporal accelerometer features. Each sensor alone is weaker than the combination.

![Baseline vs V3 Macro-F1](figures/baseline_vs_v3_macro_f1.png)

## Problem

The [SPHERE dataset](https://doi.org/10.1038/s41597-023-02017-1) (Tonkin et al., 2023) records people living in a real home. It's a hard dataset for three reasons:

- **Multimodal, unaligned sensors:** wrist accelerometer (~20 Hz), PIR motion sensors (~10 Hz), RSSI signal strength, and labels at 1 Hz
- **Heavy class imbalance:** standing and sitting dominate, while jumps, stairs and transitions are rare
- **Uncertain labels:** annotations are probability distributions from several annotators, not single hard labels

## Approach

| Stage | Baseline pipeline | V3 pipeline |
|---|---|---|
| Features | Per-second aggregates (mean/std per axis, PIR room flags, RSSI) | Adds 5 s windows, magnitude features, **lag/lead temporal features** |
| Labels | Argmax of the label distribution, 20+ original classes | **Clean semantic classes** (overlapping transition classes merged) |
| Label uncertainty | Ignored | **Confidence filtering** (max_prob < 0.6) and **confidence-weighted training** |
| Models | Dummy, Logistic Regression, Linear SVM, Random Forest, Gradient Boosting, 1D-CNN (V1) | Same classical models + sequence-based 1D-CNN (V2) on raw 100-step windows |

**Evaluation**
- **Performance:** Macro-F1 (main metric, because of the imbalance), Weighted-F1, accuracy, per-class F1, confusion matrices
- **Robustness:** random-seed stability, Gaussian input noise, sensor ablation (ACC / PIR / RSSI and combinations)
- **Explainability:** global and local SHAP, permutation importance, built-in tree feature importance

## Results

Macro-F1, mean over random seeds:

| Model | Baseline | V3 |
|---|---:|---:|
| Dummy (most frequent) | 0.028 | – |
| Linear SVM | 0.133 | 0.376 |
| Logistic Regression | – | 0.386 |
| Random Forest | 0.253 | 0.415 |
| **Gradient Boosting** | – | **0.446** |

_– = not part of the seed experiment. See Fig. 5.1 and 5.18 in the thesis for every model._

> **Note on comparability:** the V3 numbers are on high-confidence test data with merged semantic classes. That is an easier task than the baseline setup, so part of the gain comes from reframing the problem rather than from the model. The thesis separates these effects with original / merged / clean class experiments (Fig. 5.23) and a full-test vs. high-confidence comparison (Fig. 5.24).

| Robustness to Gaussian noise | Explainability (SHAP, Gradient Boosting V3) |
|---|---|
| ![Noise robustness](figures/noise_robustness.png) | ![SHAP feature importance](figures/shap_gb_v3.png) |

| Sensor ablation | Per-class F1 change, baseline → V3 |
|---|---|
| ![Sensor ablation](figures/sensor_ablation.png) | ![Per-class F1 change](figures/per_class_f1_change.png) |

## What I'd do differently

- **Isolate each V3 change.** The three V3 changes were introduced together, so an ablation per change is needed to know what each one contributes.
- **Use only past data for a real-time system.** Lead features use future sensor data. That's fine for offline analysis, but a live system would need past-only features.
- **Train on soft labels directly.** The full label distribution could be used in training instead of argmax plus filtering.
- **Tune the CNN properly.** The CNN got far less tuning than the tree models. Trying LSTM/Transformer models is the natural next step.

## Repository structure

```
├── notebooks/
│   └── sphere_har.ipynb        # full pipeline: EDA → features → models → robustness → XAI
├── figures/                    # key figures used in this README
├── requirements.txt
├── docs/
│   └── thesis.pdf              # full thesis (Norwegian)
└── README.md
```

## Running it

The notebook was developed in Google Colab (L4 GPU, high-RAM). The dataset is **not included** in this repo.

1. Download the dataset from the [official University of Bristol data repository](https://data.bris.ac.uk/data/dataset/2h0wyctxrd69j2oqccsi45hy1p) (CC BY 4.0) and use its `sphere-challenge-complete-2022` view.
2. `pip install -r requirements.txt`
3. Set `DATA_ROOT` (the folder with `train/` and `test/`) and optionally `CACHE_DIR` in the setup cells, or as the environment variables `SPHERE_DATA` / `CACHE_DIR`. In Colab, set `USE_DRIVE = True` to keep the cache in your own Drive.

Intermediate results (datasets, models, predictions) are cached, so the expensive steps only run once. A full run from scratch takes several hours. Plots are stripped from the committed notebook to keep it small. The key figures are in `figures/`.

The notebook's comments and headings are in Norwegian.

## My contribution

<!-- Write 3-5 honest bullets on what YOU built, e.g.: -->
- _e.g. Designed the data-loading and caching pipeline (automatic download, Drive-backed cache of datasets, models and predictions)_
- _e.g. Implemented the V3 temporal feature engineering and confidence weighting_
- _e.g. Ran the robustness experiments and wrote chapters 4–5_

## Tech

Python · pandas · NumPy · scikit-learn · TensorFlow/Keras · SHAP · Matplotlib/Seaborn · Google Colab

## Citation / data

Tonkin, E. L. et al. (2023). *A multi-sensor dataset with annotated activities of daily living recorded in a residential setting.* Scientific Data, 10(1).
