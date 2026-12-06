# Machine learning for human activity recognition

Bachelor thesis in Information Technology at HVL, spring 2026, by Hans Christian Gustafsson, Jonatan Dam and Magne Svalland, supervised by Faiga Alawad. The thesis is written in Norwegian.

We used the SPHERE dataset (Tonkin et al., 2023). It records people doing everyday activities in a real home, with a wrist-worn accelerometer, motion sensors in the rooms and signal strength between the wearable and receivers in the house. The task was to recognise activities such as standing, sitting, walking and lying, and to compare models on accuracy, robustness and explainability.

We built two pipelines. The first used per-second summaries of the sensor data. The second, called V3 in the thesis, added features from the seconds before and after each moment, merged overlapping activity classes, and left out or down-weighted examples where the annotators were unsure. We compared logistic regression, a linear SVM, random forest, gradient boosting and 1D CNNs. Robustness was tested with different random seeds, added noise and removing sensors. Explainability was examined with SHAP and permutation importance.

## Results

Gradient boosting gave the best results. Macro-F1, averaged over random seeds, went from 0.25 for the best baseline model (random forest) to 0.45 with V3. V3 was evaluated on high-confidence test data with merged classes, which is an easier task, so part of the improvement comes from the changed setup and not only from the models. The thesis looks at this in more detail.

![Macro-F1, baseline and V3](figures/baseline_vs_v3_macro_f1.png)

![Robustness to added noise](figures/noise_robustness.png)

![SHAP feature importance, gradient boosting V3](figures/shap_gb_v3.png)

## Contents

- `notebooks/sphere_har.ipynb`: the full analysis, with comments in Norwegian. Plots are removed to keep the file small.
- `figures/`: figures from the thesis
- `docs/thesis.pdf`: the thesis
- `requirements.txt`: Python packages used

## Running it

The notebook was run in Google Colab. The dataset is not included. Download it from the [University of Bristol data repository](https://data.bris.ac.uk/data/dataset/2h0wyctxrd69j2oqccsi45hy1p) and use the `sphere-challenge-complete-2022` folder. Then install the packages in `requirements.txt` and set `DATA_ROOT` in the setup cells to the folder that contains `train/` and `test/`. A full run takes several hours.

## Reference

Tonkin, E. L. et al. (2023). A multi-sensor dataset with annotated activities of daily living recorded in a residential setting. Scientific Data, 10(1).
