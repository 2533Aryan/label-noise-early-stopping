# Early stopping with noisy labels

Aryan Raval, CS-GY 6923 Deep Learning, Fall 2026

Would I get a better checkpoint by checking 30 validation labels carefully or by using 288 labels with random errors? I tested this on handwritten digits. When 40% of training labels were wrong, the smaller clean set gave 91.85% test accuracy. The larger noisy set gave 92.65%. Both beat training for the full 100 epochs (64.44%).

![The network learns the original digits before it fits the wrong labels](results/memorization.png)

## Run the study

**Colab.** Open [the experiments notebook](Project3_02_Experiments.ipynb) in Google Colab and select **Runtime → Run all** on a CPU. The notebook is self-contained and already includes outputs. It repeats the clean baseline before comparing the other conditions. It creates a folder called `results` and downloads `study_results.zip`. No dataset download or model weights are required.

**Local Python.** Run the following commands from the repository root using Python 3.12 in a fresh virtual environment. The script and notebook run the same experiment. Either one is sufficient.

```bash
python -m pip install -r requirements.txt
python run_study.py
```

On a system without a display, use `MPLBACKEND=Agg python run_study.py` in Bash. The script writes the same tables and figures under `results/`. A rerun replaces these outputs. The study used one CPU thread for fitting and evaluation, with no GPU. Exact package versions and elapsed fitting time are in [settings.json](results/settings.json). Elapsed time varies by machine.

**Original baseline.** [Project3_01_Baseline.ipynb](Project3_01_Baseline.ipynb) trains on unchanged labels only. [baseline_results.zip](baseline_results.zip) is the saved Colab run with all 500 epoch records, split indices, validation predictions, training settings and final weights. When this archive is next to the study script or notebook, the code checks it against the repeated clean run. A standalone Colab session skips this optional comparison. In the recorded run all clean predictions and final weights matched.

## Experimental design

1. **Baseline.** Use the 1,797 scikit-learn digits images scaled by 1/16. Stratify by class with split seeds 42 and 43. The resulting split has 1,149 training, 288 validation and 360 held-out test images. The test labels are always clean.
2. **Training noise.** Replace 0, 230 or 460 training labels, corresponding to 0%, 20% and 40% after rounding. Sample a different digit uniformly. Keep each error fixed through training. The first 230 errors are shared between the two noisy conditions for a given seed.
3. **Stopping rule.** Compare epoch 100 with the earliest highest validation accuracy reached before 10 consecutive epochs without a strict improvement. Save the checkpoint at the best epoch. Run all trajectories to 100 to measure memorization, then simulate stopping using validation predictions only.
4. **Validation size.** At 40% training noise, compare 30, 90 and 288 images. Within each draw the smaller sets are subsets of the larger ones. The remaining images never enter training.
5. **Validation noise.** Use the same images in the clean and corrupted versions of each set. Compare 0% and 40% validation noise at each size. At 20% training noise the full validation set also has a matched 20% condition.

The MLP has 64 inputs, hidden layers of 128 and 64 ReLU units, and 10 softmax outputs (17,226 trainable parameters). Training uses cross-entropy, Adam, learning rate 0.003, L2 coefficient 0.0001 and batch size 64. Network seeds 10 through 14 are paired across conditions. Training noise uses 1000 + seed and shuffling uses 2000 + seed. Validation sampling uses the seed sequence [3000, seed, draw].

All selections are fixed before scoring the test set. Each distinct selected checkpoint is scored once. Average the 20 validation draws within each training seed, then compute the mean and sample SD across five seeds. The 100 draw comparisons share training trajectories and test images. They cannot be treated as 100 independent runs. The full clean validation condition is identical across its 20 draws for a given seed.

## Main results

Clean test accuracy in percent, mean ± one sample SD across seeds. The two early stopping columns use all 288 validation images. Matched noise means the validation labels have the same error rate as the training labels. At 0% both methods coincide.

| Training noise | Epoch 100 | Clean validation | Matched noise |
|---|---:|---:|---:|
| 0% | 98.17 ± 0.46 | 97.39 ± 0.64 | 97.39 ± 0.64 |
| 20% | 83.00 ± 1.22 | 95.83 ± 1.30 | 95.84 ± 1.06 |
| 40% | 64.44 ± 1.98 | 92.61 ± 1.31 | 92.65 ± 1.14 |

![The smaller clean set and the larger noisy set compared across seeds](results/validation_size.png)

The larger noisy set won on the mean for all five seeds. The advantage ranged from 0.04 to 2.25 percentage points. It did not win on every draw. The smaller clean set won 29 times, tied 24 times and lost 47 times. The largest loss came from seed 14, draw 3, where the small set selected epoch 2. The complete sequence is in the failure trace.

## Find the supporting data

| Saved output | Contents |
|---|---|
| [Summary](results/summary.csv) | Clean test accuracy, sample SD and average epoch for each condition. A validation size of zero means epoch 100. |
| [Seed results](results/by_seed.csv) and [paired differences](results/paired_difference.csv) | Five seed averages per condition. The paired CSV subtracts 288 noisy from 30 clean. The figure reverses the sign to show the larger set's advantage. |
| [All draws](results/all_draws.csv) | Each rule's selected epoch, stopping epoch and clean test accuracy. Draw IDs start at zero. |
| [Learning curves](results/learning_curves.csv) | Accuracy on supplied training labels and clean validation labels. Fit to original and injected labels is defined only for changed images. |
| [Changed images](results/changed_examples.csv) and [examples](results/examples.png) | Image indices, original and assigned labels, and actual predictions at epochs 20 and 100. |
| [Failure trace](results/failure_trace.csv) | Validation counts for both rules on the draw with the largest shortfall for 30 clean labels. This is a descriptive case chosen after evaluation. |

Noise rates in the tables are fractions. Accuracy columns are percentages. Differences between accuracies are in percentage points.

## References and assistance

- Arpit et al. (2017). [A Closer Look at Memorization in Deep Networks](https://proceedings.mlr.press/v70/arpit17a.html). ICML.
- Toner and Storkey (2024). [Noisy Early Stopping for Noisy Labels](https://arxiv.org/abs/2409.06830). The accuracy-based rule and patience of ten follow this paper. The validation size comparison is the project extension.
- Scikit-learn [digits data](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) and [MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html). This project uses a new split of the bundled digits data.

OpenAI ChatGPT assisted with experiment design, troubleshoot code, verification, plots and refining report. The clean baseline was run in Google Colab.
