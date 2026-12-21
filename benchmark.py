"""Evaluate one or more checkpoints on every benchmark: the test splits of trashnet, RealWaste and TACO,
plus the Wikimedia Commons photos (never used for training): the 20-photo sets in data/commons_studio/ and
data/commons_outdoor/, and the large set in data/commons_large/, scored as two benchmarks, studio and outdoor;
and our own outdoor photos in data/own_photos/ (#15, #52): taken in Australia with one phone, by one person, they
are independent of every training source, and are only ever used for testing.

usage: python benchmark.py models/resnet50_mixed.pth
Writes results/benchmark_<checkpoint>.csv with one prediction per image (and the run's energy to results/runs.csv), then prints the accuracy per class
and a confusion matrix per benchmark: rows are the true class, columns the predicted class.

A results CSV can be given instead of a checkpoint, to print its report again without running the model:
python benchmark.py results/benchmark_resnet50_mixed.csv
Its predictions are scored against the current labels, so a relabelled photo counts as relabelled (#40). Photos
added to a test set after the run have no prediction: the report says how many and leaves them out.
"""
import sys
from pathlib import Path

import pandas as pd

from common import CLASSES, load_model, load_splits, measured_run, predict_all

COMMONS = {"data/commons_studio": "commons studio", "data/commons_outdoor": "commons outdoor"}
LARGE = "data/commons_large"  # one benchmark per setting (studio, outdoor)
OWN = "data/own_photos"  # our own photos (#15): all outdoor, test only


def benchmarks():
    tests = load_splits().query("split == 'test'").assign(benchmark=lambda d: d.source + " test")
    commons = [pd.read_csv(f"{folder}/sources.csv").assign(benchmark=name) for folder, name in COMMONS.items()]
    # photos with no class (drink cartons, food waste) only have a J-code: they wait for phase 2
    large = pd.read_csv(f"{LARGE}/sources.csv").dropna(subset=["label"])
    commons.append(large.assign(benchmark="commons large " + large.setting))
    if Path(f"{OWN}/sources.csv").exists():
        commons.append(pd.read_csv(f"{OWN}/sources.csv").dropna(subset=["label"]).assign(benchmark="own outdoor"))
    df = pd.concat([d[["path", "label", "benchmark"]] for d in [tests] + commons], ignore_index=True)
    present = df.path.map(lambda p: Path(p).exists())
    if not present.all():  # e.g. Commons photos that could not be downloaded (see download_commons.py)
        print("Skipping missing images:", df[~present].groupby("benchmark").size().to_dict())
    return df[present].reset_index(drop=True)


def rescore(res):
    """A results CSV against the current labels and test sets."""
    # matched on test set and file name: a relabelled Commons photo moves to its new class folder, keeping its name
    key = lambda d: d.assign(name=d.path.map(lambda p: Path(p).name))
    current, res = key(benchmarks()[["path", "label", "benchmark"]]), key(res)
    assert not current.duplicated(["benchmark", "name"]).any(), "two photos share a file name in one test set"
    res = current.merge(res[["benchmark", "name", "pred", "conf"]], on=["benchmark", "name"], how="left").drop(columns="name")
    missing = res.pred.isna()
    if missing.any():
        print("No prediction (photos added since this run), left out:",
              res[missing].groupby("benchmark", sort=False).size().to_dict())
    return res[~missing].assign(ok=lambda d: d.pred == d.label).reset_index(drop=True)


def confusion(res):
    """One confusion matrix per benchmark: how many images of each true class (rows) got each prediction (columns)."""
    for name, d in res.groupby("benchmark", sort=False):
        m = pd.crosstab(pd.Categorical(d.label, CLASSES), pd.Categorical(d.pred, CLASSES), dropna=False)
        m.index.name, m.columns.name = "true", "predicted"
        print(f"\n{name} (n = {len(d)}, accuracy {d.ok.mean():.3f})")
        print(m)


def main():
    Path("results").mkdir(exist_ok=True)
    summary, counts = {}, None
    pd.set_option("display.width", 200)
    for arg in sys.argv[1:]:
        if arg.endswith(".csv"):
            res = rescore(pd.read_csv(arg))
        else:
            with measured_run("benchmark.py", arg):
                res = predict_all(load_model(arg), benchmarks())
            res.to_csv(f"results/benchmark_{Path(arg).stem}.csv", index=False)
        summary[Path(arg).name] = res.groupby("benchmark", sort=False).ok.mean()
        counts = res.benchmark.value_counts(sort=False)
        print(f"\n{arg}: accuracy per class")
        print(res.pivot_table(index="label", columns="benchmark", values="ok", aggfunc="mean", sort=False).reindex(CLASSES).round(2).to_string())
        confusion(res)
    print("\nAccuracy per benchmark (n = " + ", ".join(f"{b} {n}" for b, n in counts.items()) + ")")
    print(pd.DataFrame(summary).round(3).to_string())


if __name__ == "__main__":
    main()
