# %% [markdown]
# # When does a network start to memorize wrong labels?
# **CS-GY 6923, Deep Learning, Project 3**
#
# A handwritten 3 may be labeled as an 8 by mistake. If the network predicts 3 at first and switches to 8 later, accuracy on the supplied training labels will go up. That can be misleading. Here we track both predictions and compare ways to pick an earlier model.
#
# The main question is whether **30 checked labels or 288 labels with 40% random errors** give better early stopping when 40% of the training labels are wrong.
#
# **Run all cells on a CPU.** No uploads or GPU are required. The clean baseline is repeated with the original split and seeds. The remaining experiments use the same models and batches. Results go to the results folder and a ZIP.
# %%
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import json
import platform

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import threadpoolctl
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

SEEDS = [10, 11, 12, 13, 14]
RATES = [0.0, 0.2, 0.4]
EPOCHS, PATIENCE, DRAWS = 100, 10, 20
MODEL = dict(hidden_layer_sizes=(128, 64), activation="relu", solver="adam",
             learning_rate_init=0.003, batch_size=64, alpha=0.0001,
             shuffle=False, early_stopping=False)
out = Path("results")
out.mkdir(exist_ok=True)
# %% [markdown]
# ## 1. Repeat the clean baseline and introduce label errors
# Each 8 by 8 image has 64 features. We divide by 16, the largest possible pixel value. This is a stratified split of the bundled digits data. The test images stay separate until all checkpoints have been selected.
#
# Within a seed, the 20% training errors are a subset of the 40% errors. Each chosen image gets one of the other nine labels with equal probability. The training labels stay fixed across epochs.
# %%
X, y = load_digits(return_X_y=True)
X = X.astype(np.float32) / 16.0
dev, test = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
train, val = train_test_split(dev, test_size=0.2, stratify=y[dev], random_state=43)
assert np.array_equal(np.sort(np.r_[train, val, test]), np.arange(len(y)))
assert (len(train), len(val), len(test)) == (1149, 288, 360)


def corrupt(labels, rate, rng):
    """Change the nearest whole number of labels without accidental matches."""
    changed = labels.copy()
    index = rng.permutation(len(labels))[:round(rate * len(labels))]
    changed[index] = (labels[index] + rng.integers(1, 10, len(index))) % 10
    assert (changed != labels).sum() == len(index)
    return changed


def training_labels(seed, rate):
    return corrupt(y[train], rate, np.random.default_rng(1000 + seed))


for seed in SEEDS:
    small, large = [training_labels(seed, r) for r in (0.2, 0.4)]
    changed = small != y[train]
    assert np.array_equal(small[changed], large[changed])
print(f"Split: {len(train)} train, {len(val)} validation, {len(test)} test")
print("Changed training labels:", [round(r * len(train)) for r in RATES])
# %% [markdown]
# ## 2. Measure memorization
# We train a fresh two-hidden-layer network for each seed and noise level. Each call to partial_fit makes one pass through the data. The seed fixes initialization and a separate random generator controls the order of the examples.
#
# On changed images we track two quantities separately. How often does the model predict the original digit? How often does it repeat the injected error? Sometimes it predicts a third digit.
# %%
def train_one(seed, rate):
    target = training_labels(seed, rate)
    changed = target != y[train]
    order_rng = np.random.default_rng(2000 + seed)
    model = MLPClassifier(random_state=seed, **MODEL)
    rows, predictions, saved = [], [], {}
    examples = pd.DataFrame({"image_id": train[changed], "original": y[train][changed],
                             "assigned": target[changed]})
    for epoch in range(1, EPOCHS + 1):
        order = order_rng.permutation(len(train))
        model.partial_fit(X[train[order]], target[order], classes=np.arange(10))
        tr = model.predict(X[train])
        va = model.predict(X[val])
        predictions.append(va)
        rows.append(dict(seed=seed, train_noise=rate, epoch=epoch,
                         train_acc=100 * np.mean(tr == target), val_acc=100 * np.mean(va == y[val]),
                         original_fit=100 * np.mean(tr[changed] == y[train][changed]) if rate else np.nan,
                         wrong_fit=100 * np.mean(tr[changed] == target[changed]) if rate else np.nan))
        if epoch in (20, EPOCHS):
            examples[f"epoch{epoch}"] = tr[changed]
        saved[epoch] = deepcopy(model)
    return rows, np.asarray(predictions), saved, examples
# %% [markdown]
# ## 3. Select checkpoints with validation accuracy
# Record the first epoch that reaches each new high. After ten consecutive epochs without a strict improvement, restore the best model seen up to that point. The epoch being restored and the epoch at which we stop looking can differ. The full runs continue to epoch 100 so that every rule can be compared on the same trajectory.
#
# At each training noise rate, compare epoch 100 with all 288 clean validation labels and with labels corrupted at the training rate. With 40% training noise, also try subsets of 30 and 90. For each draw the clean and noisy versions use the same images. A size of zero in the output denotes the fixed epoch baseline.
# %%
def select_epoch(scores, patience=PATIENCE):
    best_score = -1
    for epoch, score in enumerate(scores, start=1):
        if score > best_score:
            best_score, best_epoch = score, epoch
        if epoch - best_epoch >= patience:
            break
    return best_epoch, epoch


assert select_epoch([.5, .8, .8, .7, .95], 2) == (2, 4)
assert select_epoch([.5, .7, .8], 2) == (3, 3)


def validation_views(seed, rate, draw):
    """Sample nested image sets. Labels change independently of network training."""
    sizes = [30, 90, len(val)] if rate == 0.4 else [len(val)]
    rng = np.random.default_rng([3000, seed, draw])
    order = rng.permutation(len(val))
    for size in sizes:
        ids = order[:size]
        for noise in sorted({0.0, rate}):
            labels = corrupt(y[val[ids]], noise, rng)
            yield size, noise, ids, labels


def choices(pred, seed, rate):
    # Keep each validation set fixed for the entire training curve.
    plan = [(-1, 0, 0.0, EPOCHS, EPOCHS)]
    for draw in range(DRAWS):
        for size, noise, ids, labels in validation_views(seed, rate, draw):
            accuracy = (pred[:, ids] == labels).mean(axis=1)
            best, stop = select_epoch(accuracy)
            plan.append((draw, size, noise, best, stop))
    return plan
# %% [markdown]
# ## 4. Run all 15 training paths
# We keep only checkpoints chosen by the fixed rules. This separates model selection from test scoring. If the baseline ZIP is present, we also compare the split, the clean predictions and the final weights with the original Colab run.
# %%
def fit_and_select():
    history, plans, models, val_paths, cases = [], [], {}, {}, []
    for seed in SEEDS:
        for rate in RATES:
            rows, pred, saved, example = train_one(seed, rate)
            history.extend(rows)
            selection = choices(pred, seed, rate)
            for draw, size, noise, best, stop in selection:
                plans.append((seed, rate, draw, size, noise, best, stop))
                models[seed, rate, best] = saved[best]
            val_paths[seed, rate] = pred
            if rate > 0:
                cases.append(example.assign(seed=seed, train_noise=rate))
            del saved
        print(f"Seed {seed} complete")
    fields = ["seed", "train_noise", "draw", "val_size", "val_noise", "epoch", "stop_epoch"]
    return pd.DataFrame(history), pd.DataFrame(plans, columns=fields), models, val_paths, pd.concat(cases)


start = perf_counter()
with threadpool_limits(limits=1):
    curves, plan, models, val_paths, cases = fit_and_select()
seconds = perf_counter() - start
assert len(curves) == 1500 and (plan.epoch <= plan.stop_epoch).all()
print(f"Fitting and checkpoint selection took {seconds:.1f} seconds on CPU.")
# %%
def check_baseline(path):
    with ZipFile(path) as z:
        def arrays(name):
            return np.load(BytesIO(z.read(name + ".npz")), allow_pickle=False)
        splits = arrays("split_indices")
        for key, ids in [("train", train), ("validation", val), ("test", test)]:
            assert np.array_equal(splits[key], ids)
        pred = arrays("validation_by_epoch")
        weights = arrays("weights_epoch100")
        differences, largest = 0, 0.0
        for seed in SEEDS:
            differences += int(np.count_nonzero(val_paths[seed, 0.0] != pred[f"seed{seed}"]))
            m = models[seed, 0.0, EPOCHS]
            for i, (W, b) in enumerate(zip(m.coefs_, m.intercepts_), 1):
                for key, a in [("W", W), ("b", b)]:
                    diff = np.max(np.abs(a - weights[f"seed{seed}_{key}{i}"]))
                    largest = max(largest, float(diff))
        return {"prediction_differences": differences, "max_weight_difference": largest}


check = check_baseline("baseline_results.zip") if Path("baseline_results.zip").exists() else None
print("Baseline comparison:", check if check is not None else "Clean baseline retrained from scratch.")
print(curves[curves.epoch.isin([20, 100])].groupby(["train_noise", "epoch"])
      [["train_acc", "val_acc", "original_fit", "wrong_fit"]].mean().round(2).to_string(na_rep="n/a"))
# %% [markdown]
# ## 5. Evaluate only the selected checkpoints on the clean test split
# Score each distinct checkpoint once. The validation draws share a training run, so first average them inside each seed. The reported standard deviations use five seed means, not 100 independent runs. Test accuracy means the percentage of 360 held-out images classified correctly.
# %%
with threadpool_limits(limits=1):
    test_scores = {key: 100 * model.score(X[test], y[test]) for key, model in models.items()}
plan["test_acc"] = [test_scores[r.seed, r.train_noise, r.epoch] for r in plan.itertuples()]
keys = ["train_noise", "val_size", "val_noise"]
by_seed = plan.groupby(keys + ["seed"], as_index=False)[["test_acc", "epoch", "stop_epoch"]].mean()
summary = by_seed.groupby(keys, as_index=False).agg(
    mean_acc=("test_acc", "mean"), sd_acc=("test_acc", "std"),
    mean_epoch=("epoch", "mean"), mean_stop=("stop_epoch", "mean"), seeds=("seed", "size"))
assert len(summary) == 12 and (summary.seeds == len(SEEDS)).all()
assert plan.test_acc.between(0, 100).all()
print(summary.round(2).to_string(index=False))
# %% [markdown]
# ## 6. Compare 30 clean labels with 288 noisy ones
# Pair methods by seed. Positive differences favor 30 clean labels. We also retain all six size and noise combinations to separate the effect of sample size from the effect of changing labels.
# %%
high = by_seed[by_seed.train_noise == 0.4]
matrix = high.pivot(index="seed", columns=["val_size", "val_noise"], values="test_acc")
paired = pd.DataFrame({"clean30": matrix[30, 0.0], "noisy288": matrix[288, 0.4]})
paired["difference_pp"] = paired.clean30 - paired.noisy288
print(paired.round(2).to_string())
print(f"Mean difference {paired.difference_pp.mean():+.2f} percentage points, "
      f"SD {paired.difference_pp.std():.2f}")
# %%
for name, table in [("all_draws", plan), ("by_seed", by_seed), ("summary", summary),
                    ("learning_curves", curves), ("changed_examples", cases)]:
    table.to_csv(out / f"{name}.csv", index=False)
paired.to_csv(out / "paired_difference.csv")
versions = {m.__name__: m.__version__ for m in [np, pd, scipy, sklearn, matplotlib, threadpoolctl]}
settings = dict(model=MODEL, seeds=SEEDS, epochs=EPOCHS, noise_rates=RATES, patience=PATIENCE,
                draws=DRAWS, validation_sizes=[30, 90, 288], dataset="sklearn load_digits",
                split_seeds=[42, 43], sizes=[len(train), len(val), len(test)],
                cpu=platform.machine(), threads=1, python=platform.python_version(),
                packages=versions, fit_seconds=seconds, baseline_check=check)
(out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
# %% [markdown]
# ## 7. Inspect a failure and individual label switches
# For a descriptive error analysis, find the draw with the largest shortfall for the smaller clean set. This example is selected after evaluation. It does not change the method or the reported averages. Draw IDs start at zero.
# %%
draws = plan[(plan.train_noise == .4) & (plan.val_size > 0)]
wide = draws.pivot(index=["seed", "draw"], columns=["val_size", "val_noise"], values="test_acc")
gap = wide[30, 0.] - wide[288, .4]
print("Across 100 paired draws, 30 clean labels won, tied, or lost:")
print(int((gap > 0).sum()), int((gap == 0).sum()), int((gap < 0).sum()))
seed_id, draw_id = gap.idxmin()
trace_rows = []
for n, r, ids, labels in validation_views(int(seed_id), 0.4, int(draw_id)):
    if (n, r) in [(30, 0.), (288, .4)]:
        correct = (val_paths[seed_id, .4][:, ids] == labels).sum(axis=1)
        best, stop = select_epoch(correct / n)
        for t, count in enumerate(correct[:stop], 1):
            trace_rows.append((seed_id, draw_id, n, r, t, count, t == best))
        print(f"Seed {seed_id}, draw {draw_id}, n={n}: {correct[best-1]}/{n} at epoch {best}, "
              f"stop at {stop}, test accuracy {test_scores[seed_id, .4, best]:.2f}%")
trace = pd.DataFrame(trace_rows, columns=["seed", "draw", "size", "noise", "epoch", "correct", "selected"])
trace.to_csv(out / "failure_trace.csv", index=False)

heavy = cases[cases.train_noise == .4]
switched = heavy[(heavy.epoch20 == heavy.original) & (heavy.epoch100 == heavy.assigned)]
print(f"Changed from original to injected label: {len(switched)} / {len(heavy)} corrupted image-run pairs")
# %% [markdown]
# ## 8. Plot the results
# The first figure follows the same network as it improves on the supplied training labels but loses accuracy on clean validation images. The second shows four concrete examples, chosen by image index among the switches in seed 10.
# %%
blue, orange, gray = "#105D78", "#B4421E", "#53606D"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})


def save_plot(fig, name):
    fig.savefig(out / name, dpi=250, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(fig)


avg = curves[curves.train_noise == .4].groupby("epoch").mean()
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.45), layout="constrained")
series = [[("val_acc", "Clean validation"), ("train_acc", "Training labels")],
          [("original_fit", "Original digit"), ("wrong_fit", "Injected label")]]
for ax, pairs, title in zip(axes, series, ["Accuracy by split", "Mislabeled training images"]):
    for (col, label), color, style in zip(pairs, [blue, orange], ["-", "--"]):
        ax.plot(avg.index, avg[col], color=color, ls=style, lw=2.2, label=label)
    ax.set(xlabel="Epoch", xlim=(1, EPOCHS), xticks=[1, 20, 40, 60, 80, 100],
           ylim=(-2, 103), yticks=[0, 25, 50, 75, 100], title=title)
    ax.grid(axis="y", alpha=.22)
    ax.legend(loc="lower right" if ax is axes[0] else "center right", frameon=False, fontsize=10)
axes[0].set_ylabel("Correct predictions (%)")
axes[1].set_ylabel("Predictions matching label (%)")
save_plot(fig, "memorization.png")
# %%
examples = switched[switched.seed == SEEDS[0]].sort_values("image_id").head(4)
if len(examples):
    fig, axes = plt.subplots(1, len(examples), figsize=(8.8, 2.1), squeeze=False)
    fig.subplots_adjust(left=.01, right=.99, top=.84, bottom=.26, wspace=.3)
    for ax, row in zip(axes[0], examples.itertuples()):
        ax.imshow(X[row.image_id].reshape(8, 8), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        ax.set(xticks=[], yticks=[])
        ax.set_title(f"Digit {row.original} labeled {row.assigned}", fontsize=12)
        ax.set_xlabel(f"Epoch 20   →   {row.epoch20}\nEpoch 100 →   {row.epoch100}", fontsize=11)
        ax.spines[:].set_visible(False)
    save_plot(fig, "examples.png")
# %% [markdown]
# The third figure separates two questions. How much does label quality matter at a fixed size? How consistently does the larger noisy set win when paired by training seed? The left panel shows one sample SD across the five seed averages.
# %%
fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.5, 3.55), layout="constrained",
                             gridspec_kw={"width_ratios": [1.1, 1]})
size_table = summary[(summary.train_noise == .4) & (summary.val_size > 0)]
for rate, color, offset, label, fmt in [(0., blue, -.055, "Clean", "o-"), (.4, orange, .055, "40% noisy", "s--")]:
    d = size_table[size_table.val_noise == rate].sort_values("val_size")
    ax.errorbar(np.arange(3) + offset, d.mean_acc, yerr=d.sd_acc, color=color,
                label=label, fmt=fmt, markersize=6, linewidth=1.8, capsize=4)
ax.set_xticks(range(3), ["30", "90", "288"])
ax.set(xlim=(-.35, 2.35), xlabel="Validation images", ylabel="Clean test accuracy (%)",
       title="Validation size and label quality")
ax.legend(frameon=False, loc="lower right", fontsize=10)
ax.grid(axis="y", alpha=.22)
advantage = -paired.difference_pp
bx.barh(range(len(SEEDS)), advantage, color=blue, height=.5)
bx.set_yticks(range(len(SEEDS)), labels=[f"Seed {s}" for s in SEEDS])
bx.invert_yaxis()
bx.axvline(0, color=gray, lw=.9)
bx.set(xlabel="Difference in percentage points", title="288 noisy minus 30 clean")
bx.set_xlim(min(0, advantage.min()) - .05, max(0, advantage.max()) + .55)
for j, value in enumerate(advantage):
    bx.text(max(value, 0) + .05, j, f"{value:+.2f}", va="center", fontsize=10)
save_plot(fig, "validation_size.png")
# %% [markdown]
# ## 9. Save the tables and figures
# To read the results, start with summary.csv. Accuracies are percentages and noise levels are fractions. A size of zero means the fixed epoch-100 baseline. The ZIP also includes individual draws, seed means, training curves, and software versions.
# %%
outputs = ["all_draws.csv", "by_seed.csv", "summary.csv", "learning_curves.csv", "settings.json",
           "changed_examples.csv", "paired_difference.csv", "failure_trace.csv",
           "memorization.png", "validation_size.png"]
if len(examples):
    outputs.append("examples.png")
with ZipFile("study_results.zip", "w", compression=ZIP_DEFLATED) as archive:
    for name in outputs:
        archive.write(out / name, arcname=name)
print("Saved study_results.zip")
try:
    from google.colab import files
except ImportError:
    pass
else:
    files.download("study_results.zip")
# %% [markdown]
# ## References and assistance
# - Arpit et al. (2017), [A Closer Look at Memorization in Deep Networks](https://proceedings.mlr.press/v70/arpit17a.html).
# - Toner and Storkey (2024), [Noisy Early Stopping for Noisy Labels](https://arxiv.org/abs/2409.06830). The stopping rule follows their validation accuracy procedure at a smaller scale.
# - [scikit-learn digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) and [MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html).
#
# OpenAI ChatGPT helped with experimental design, troubleshoot code, checks and refining.