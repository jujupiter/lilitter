"""Split trashnet 70/15/15 (stratified by class) into data/splits_trashnet.csv.

The split is committed to git, so every machine trains and tests on the same images: this script keeps it
unless --force is given.

With --commons-train, split the Commons training pool (data/commons_train/, #42) into train and val instead, in
data/splits_commons_train.csv. It has no test rows: its photos are tested on the Commons test sets, whose authors it
never shares. A photographer often uploads near-identical shots, so the split goes by author: an author is in val if
the hash of their name says so (1 in 5). It needs no stored randomness, so photos added later never move the others.

usage: python split.py [--force]
       python split.py --commons-train
"""
import argparse
import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from common import COMMONS_TRAIN_SPLITS, TRASHNET_SPLITS

parser = argparse.ArgumentParser()
parser.add_argument("--force", action="store_true", help=f"overwrite the existing {TRASHNET_SPLITS}")
parser.add_argument("--commons-train", action="store_true", help=f"split data/commons_train/ into {COMMONS_TRAIN_SPLITS}")
args = parser.parse_args()
if args.commons_train:
    from collect_commons import author
    pool = pd.read_csv("data/commons_train/sources.csv").dropna(subset=["label"])
    val = pool.artist.map(lambda a: int(hashlib.md5(author(a).encode()).hexdigest(), 16) % 5 == 0)
    out = pool[["path", "label"]].assign(source="commons_train", split=val.map({True: "val", False: "train"}))
    out.to_csv(COMMONS_TRAIN_SPLITS, index=False)
    print(f"{COMMONS_TRAIN_SPLITS}: {out.split.value_counts().to_dict()}, {pool.artist.nunique()} authors")
    raise SystemExit
if Path(TRASHNET_SPLITS).exists() and not args.force:
    print(f"Keeping the existing {TRASHNET_SPLITS} (use --force to make a new split)")
    raise SystemExit

root = Path("data/trashnet")
df = pd.DataFrame(
    # sorted: the order glob() lists files in differs between systems, and with it the split
    [(str(p), p.parent.name) for p in sorted(root.glob("*/*.jpg"))],
    columns=["path", "label"],
)
print(df.label.value_counts())

train, rest = train_test_split(df, test_size=0.30, stratify=df.label, random_state=42)
val, test = train_test_split(rest, test_size=0.50, stratify=rest.label, random_state=42)
pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")]).to_csv(TRASHNET_SPLITS, index=False)
