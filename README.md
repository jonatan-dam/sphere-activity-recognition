# Machine learning for human activity recognition

Bachelor thesis in Information Technology at HVL, spring 2026, by Hans Christian Gustafsson, Jonatan Dam and Magne Svalland, supervised by Faiga Alawad. The thesis itself is in Norwegian and is included in `docs/thesis.pdf`.

**[▶ Try the live demo](https://jonatan-dam.github.io/sphere-activity-recognition/)**: watch four of the models label a simulated day in the house, second by second, and explore the robustness and explainability results.

The thesis compares machine learning models for recognising everyday activities, such as standing, sitting, walking, lying and moving between positions, from sensor data recorded in a real home. The models are compared on three things: how accurate they are, how robust they are when the data changes, and how well their decisions can be explained.

## Data

We used the SPHERE dataset (Tonkin et al., 2023). Participants wore an accelerometer on the wrist while doing everyday activities in a house fitted with motion sensors (PIR) in each room. The dataset also records the signal strength (RSSI) between the wearable and receivers around the house, which says something about where the person is. The data is difficult in three ways: the sensors run at different rates, a few activities dominate while others are rare, and the labels come from several annotators who did not always agree.

## Method

We built two pipelines.

The baseline pipeline summarises each second of sensor data (means and standard deviations per accelerometer axis, which rooms had motion, signal strength) and uses the most likely label for each second.

The second pipeline, called V3 in the thesis, adds features from five-second windows and from the seconds before and after each moment. It merges activity classes that overlap, and it handles uncertain labels by leaving out seconds where the most likely label had less than 60 % probability and weighting the rest by how confident the label was.

On both pipelines we trained a dummy baseline, logistic regression, a linear SVM, random forest and gradient boosting. We also trained 1D convolutional neural networks, first on the same features and then directly on windows of raw sensor data.

Robustness was tested by repeating the training with different random seeds, adding noise to the input, and removing one or more sensor types. Explainability was examined with SHAP, permutation importance and the tree models' built-in feature importance.

## Results

Macro-F1 averaged over random seeds (macro-F1 weights all classes equally, which matters when some activities are rare):

| Model | Baseline | V3 |
|---|---:|---:|
| Dummy | 0.028 | |
| Linear SVM | 0.133 | 0.376 |
| Logistic regression | | 0.386 |
| Random forest | 0.253 | 0.415 |
| Gradient boosting | | 0.446 |

Empty cells were not part of the seed experiment. The thesis has results for all models.

Gradient boosting on V3 gave the best results and also held up best when noise was added. The CNNs did not reach the level of the tree models. The sensor tests showed that the accelerometer was the most useful single sensor, while SHAP ranked the signal strength features highest in the final model, followed by the accelerometer features from neighbouring seconds.

The improvement from the baseline to V3 should be read with care. V3 was evaluated on high-confidence test data with merged classes, which is an easier task. Part of the improvement therefore comes from the changed setup and not only from better features. The thesis separates these effects in more detail. The features from the following seconds also mean that V3 uses information a real-time system would not have.

![Macro-F1 for the baseline and V3](figures/baseline_vs_v3_macro_f1.png)

![Robustness to added noise](figures/noise_robustness.png)

![SHAP feature importance for gradient boosting on V3](figures/shap_gb_v3.png)

## My contribution

The thesis was a group project. My part:

- I wrote most of the thesis report.
- I did all of the data exploration in the notebook: sensor and label structure, sampling rates, class balance and label uncertainty.
- I built and ran the early drafts of the models. Magne Svalland and Hans Christian Gustafsson led the modelling work from there.
- I wrote and maintained the project handbook, and planned and scheduled most of the meetings with our supervisor and within the group.

## Live demo

The [demo page](https://jonatan-dam.github.io/sphere-activity-recognition/) shows a person moving through a two-floor house with a wrist accelerometer, motion sensors and signal-strength receivers. Gradient boosting, random forest, logistic regression and the linear SVM from the V3 pipeline label each second side by side. You can switch to a scenario with more short, tricky movements, make the person do an activity yourself, add noise or switch sensors off. Further down the page are the per-activity F1 scores, confusion matrices, noise and sensor-ablation results, random seeds, and the SHAP and permutation-importance rankings.

The sensor signals in the demo are synthetic, because the SPHERE data cannot be redistributed. The predictions are not: each second, every model's guess is drawn from its confusion matrix on the V3 test set, so over a long run each model is right as often as it was in the thesis and makes the same kinds of mistakes. The page is one HTML file with no build step (`docs/index.html`). It was inspired by Magne Svalland's [Norwegian demo](https://magnesvalland.github.io/har-activity-recognition/) and built using Claude Code as a development tool.

## Contents

- `notebooks/sphere_har.ipynb`: the full analysis, from loading the data to the explainability results. Comments and headings are in Norwegian, and the plots are removed to keep the file small.
- `figures/`: selected figures from the thesis
- `docs/index.html`: the live demo (GitHub Pages)
- `docs/thesis.pdf`: the thesis
- `requirements.txt`: the Python packages used

## Running it

The notebook was run in Google Colab. The dataset is not included. Download it from the [University of Bristol data repository](https://data.bris.ac.uk/data/dataset/2h0wyctxrd69j2oqccsi45hy1p) and use the `sphere-challenge-complete-2022` folder. Install the packages in `requirements.txt` and set `DATA_ROOT` in the setup cells to the folder that contains `train/` and `test/`. Intermediate results are cached, but a full first run takes several hours.

## Reference

Tonkin, E. L. et al. (2023). A multi-sensor dataset with annotated activities of daily living recorded in a residential setting. Scientific Data, 10(1).
