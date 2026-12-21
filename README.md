# lilitter

Garbage image classification project, starting from the trashnet dataset.

## Goal

Build a trash detection and classification system, developed in phases:

1. **Single-item classification** *(current)* — one piece of trash per image, 6 coarse categories (trashnet)
2. **Richer categories** — finer-grained labels beyond the 6 trashnet classes
3. **Multi-object detection** — multiple pieces of trash per image with bounding boxes

**Phase 1 is done when** a model reaches, on the large Commons test sets (photos never used for training):

| Test set | Target | Now (`resnet50_mixed`) |
|---|---|---|
| `commons large studio` (331 photos, ±5 points) | 80% | 51% |
| `commons large outdoor` (190 photos, ±7 points) | 70% | 44% |

with no class far below the others. Every test set is still reported, including the weak ones.

## What each file does

| File | Role | Reads | Writes |
|---|---|---|---|
| `common.py` | Shared code: classes, transforms, dataset, models (`ARCHS`), checkpoints, batch prediction, file paths | | |
| `download_data.sh` | Download trashnet | | `data/trashnet/` |
| `split.py` | Split trashnet 70/15/15; with `--commons-train`, the Commons training pool into train/val by author | `data/trashnet/`, `data/commons_train/` | `data/splits_trashnet.csv`, `data/splits_commons_train.csv` |
| `download_commons.py` | Download the Wikimedia Commons test photos (40 + 537), with fallbacks (see below) | `data/commons_*/sources.csv` | `data/commons_*/` |
| `prepare_extra_data.py` | Download RealWaste and TACO, map them to the 6 classes, split them | | `data/realwaste/`, `data/taco/`, `data/splits_extra.csv` |
| `train_mixed.py` | Train a model (`--arch`, ResNet-50 by default) on trashnet + RealWaste + TACO from ImageNet weights, every batch mixing the three | both splits files | `models/<arch>_mixed.pth` |
| `benchmark.py` | Score checkpoints on every test set, with a confusion matrix per test set | splits files, `data/commons_*` | `results/benchmark_<model>.csv` |
| `probe_siglip.py` | Train a 6-class head on SigLIP's frozen image encoder (linear probe), on the three sources and the Commons training pool, then score every test set from the cached features | splits files, `data/commons_*` | `models/features_siglip_base.pt` (cache), `models/siglip_base_probe.pth`, `results/benchmark_siglip_base_probe.csv` |
| `zero_shot.py` | Score a CLIP or SigLIP model on every test set with no training: it picks the class whose description fits best | splits files, `data/commons_*` | `results/benchmark_zeroshot_<model>.csv` |
| `predict.py` | Classify your own images (top 3) | a checkpoint | |
| `collect_commons.py` | Collect candidate photos from Commons by J-code: product categories for the test set, litter searches (`--queries`) for the development set | `data/commons_queries.csv` or `data/commons_dev_queries.csv`, `data/jlist.csv` | `data/commons_candidates/` |
| `review_commons.py` | Review those candidates in the browser (class, J-code, studio or outdoor), then export them | `data/commons_candidates/` (with `suggestions.csv` if present) | `labels.csv`, `data/commons_large/`, `data/commons_dev/`, `data/commons_train/`; with `--own`, `data/own_photos/` |
| `prepare_own_photos.py` | Prepare our own photos (#15) for review: upright, scaled-down copies with no metadata (no GPS), the country given by hand | a local folder of photos | `data/own_candidates/` |
| `.github/workflows/photo-reminder.yml` | Comment on #15 every morning, as a reminder to photograph litter | | a comment on #15 |

## Data

| Folder | Content | Licence | In git |
|---|---|---|---|
| `data/trashnet/` | [trashnet](https://github.com/garythung/trashnet): ~2,500 items on a white background | see repo | no, `download_data.sh` |
| `data/realwaste/` | [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste): 3,587 landfill items on concrete | CC BY 4.0 | no, `prepare_extra_data.py` |
| `data/taco/` | Objects cropped from [TACO](http://tacodataset.org) litter photos | annotations CC BY 4.0, images per photo (see `CREDITS.md`) | no, `prepare_extra_data.py` |
| `data/commons_studio/` | 20 product-style photos from Wikimedia Commons | per photo, in `sources.csv` | `sources.csv` only, `download_commons.py` |
| `data/commons_outdoor/` | 20 outdoor photos from Wikimedia Commons | per photo, in `sources.csv` | `sources.csv` only, `download_commons.py` |
| `data/commons_large/` | 537 reviewed Commons photos (345 studio, 192 outdoor), with class, J-code and setting | per photo, in `sources.csv` | `sources.csv` only, `download_commons.py` |
| `data/own_photos/` | Our own photos (#15): 333 outdoor photos taken in Australia, with class, J-code and caption; test only | ours (author and licence to be chosen) | `sources.csv` only; originals kept locally |
| `data/commons_dev/` | Development set: more reviewed Commons photos, used to choose settings (never to train or test) | per photo, in `sources.csv` | `sources.csv` only, `download_commons.py` |
| `data/commons_train/` | Training pool (#42): 160 reviewed Commons photos of cigarette packets and drink cartons, all trash; no author also in a Commons test or development set | per photo, in `sources.csv` | `sources.csv` only, `download_commons.py` |

Every source has its own train/val/test split. TACO crops from the same photo stay in the same split.
The Commons sets are only used for testing (and the development set for choosing settings), except the training pool
`data/commons_train/` (#42): cigarette packets and drink cartons, which no other source has. Its authors have no photo
in any Commons test or development set, as a photographer's series are near-duplicates. It is split by author
(`split.py --commons-train`), into train and val only. In `probe_siglip.py` each of its photos weighs as much as a
trashnet photo, and it is left out of the mean validation accuracy that chooses C, as its photos are all trash.

The Commons photos are not stored in git. Their `sources.csv` records each photo's title, licence, author
(to credit them), the thumbnail used and checksums. `download_commons.py` tries the recorded thumbnail URL,
then the Commons API (which follows renames and finds the recorded version if the file was re-uploaded),
then the Internet Archive. Photos it cannot get are reported and skipped by `benchmark.py`. A one-off
`python download_commons.py --archive` saves a copy of every thumbnail to the Internet Archive, so that
the last fallback has something to find.

### J-codes

Phase 2 uses the EU [Joint List of Litter Categories](https://doi.org/10.2760/127473) (JRC, 2021): 183 litter
types, each with a J-code (J175 = metal drinks cans). `data/jlist.csv` is the full list, from the JRC spreadsheet.
`data/taco_jcodes.csv` and `data/extra_jcodes.csv` map the classes of TACO and of four other datasets to it, with the
quality of each match (exact, merge, broader, none).

### Large Commons test set

The 20-photo Commons sets are too small to compare models (one photo = 5 points). A larger one is built in two steps:

```bash
python collect_commons.py      # ~2,000 candidates from Commons categories listed per J-code, freely licensed only
python review_commons.py       # check each photo in the browser, ~3 s per photo; stop and resume any time
python review_commons.py --export   # accepted photos -> data/commons_large/ (test) and data/commons_dev/ (development)
python review_commons.py --multiple # confirm the photos suggested as several materials (for detection, #10)
python review_commons.py --dev      # review every photo not reviewed yet, for the development set
python review_commons.py --rejected # look through the rejected photos again, to mark scenes with several materials (m)
python review_commons.py --train    # the training pool (#42), without the photos Claude suggested rejecting

# development set: litter searches rather than product categories
python collect_commons.py --queries data/commons_dev_queries.csv
python review_commons.py --dev
python review_commons.py --export

# our own photos (#15): the originals stay in a local folder, out of the repository
python prepare_own_photos.py ~/path/to/photos --country Australia
python review_commons.py --own            # same page and keys
python review_commons.py --own --captions # captions for the photos already reviewed (#46)
python review_commons.py --own --ids 20261126193432,20261126193442   # only these photos, to check them again (#56)
python review_commons.py --own --export   # -> data/own_photos/
```

`data/commons_queries.csv` lists Commons categories by product ("Beverage cans"): Commons files a photo there for
what it shows, not because it is litter, so many candidates were products in shops. `data/commons_dev_queries.csv`
feeds the development set: searches for litter (`"discarded can"`, `"plastic bottle" litter`), the "Littering by
country" categories, then searches for one item where it lies (`"crumpled paper"`, `"cardboard box" street`) and more
product photos for the classes it lacks. A row has either a `category` or a `search`. Searches match words in a
photo's title and description; keep each one a plain query (words and "phrases"), as `OR` does not combine with other
words the way one would expect, and add `-word` to leave out what comes with crowds and heaps (`-cleanup -pile`).
`max_files` is a total per query: raise it and run again to top a query up.

`data/commons_candidates/suggestions.csv` holds a first pass by Claude (accept or reject, class, J-code, setting,
reason). When it exists, the review page only shows the photos it suggests accepting, pre-filled (`a` shows them all).
Only what a person confirms goes into `labels.csv`. On a 100-photo pilot, Claude and the reviewer agreed on 76 photos
whether to keep each one, and on every class where both accepted it; most of the disagreements came from the two rules
now in the page (several items of one material are accepted; several materials are kept for detection).

Each photo also gets a **caption** (#46): one line saying what it shows, e.g. "crushed Coca-Cola Zero can on asphalt"
or "white crumpled sheet, likely a wet wipe". It is a free-text field on the review page (`c` to edit), pre-filled with
Claude's caption from `suggestions.csv`, saved in `labels.csv` with the decision and exported to `sources.csv`. Captions
help with phase 2 (J-codes), with looking at the model's errors, and with saying in the model card what a set contains.
`--captions` shows the photos already reviewed, starting at the first with no caption. For those, `suggestions.csv`
has rows with a caption only (no status), which pre-fill the caption and change nothing else.

`benchmark.py` scores the exported set as two benchmarks, `commons large studio` and `commons large outdoor`.
It also scores our own photos as `own outdoor` (#52): one phone, one photographer, places none of the training
sources come from. Some items were photographed several times, so a photo-level score counts them more than once.
Its 3 photos with no class (food waste) have a J-code only and are left out until phase 2.

The class is a **default sorting class**: the bin an item typically goes in, not its material (#54). The six
classes follow materials, but **trash** takes whatever its material's recycling does not accept. Foam, plastic film
and wrappers go to trash rather than plastic, and so do paper cups (J244), drink cartons (J150, J151) and cigarette
packets (J152), which are paper lined with plastic or foil (#40), and tissues, napkins and paper towels (J158), which
are paper but too short-fibred and soiled for paper recycling: people often put them in the recycling bin, and the
class is there to give the expected answer, not the intuitive one. Rules vary by council: the class is a typical
answer, and local advice (the app, #8) will come from the J-code. The material, for impact studies, also comes from
the J-code: each code has one in `data/jlist.csv`. `benchmark.py` scores saved results against the current labels.

The **development set** (`data/commons_dev/`, #40) chooses settings that the validation sets cannot: they come from
the training sources, while the settings in question are about unfamiliar photos (e.g. the zero-shot weight of
`probe_siglip.py`). It is never a test set. `labels.csv` records which set each photo was first reviewed for, in its
`set` column (`dev`, or empty for the test set); a photo never moves, so the test set stays the same.

## Energy

`train_mixed.py` and `benchmark.py` measure their own runs with CodeCarbon and add a row to
`results/runs.csv`: date, script, model, outcome, duration, hardware, kWh and gCO₂e. Every run is logged,
including failed (an error) and aborted (Ctrl+C) ones; change the outcome to `discarded` by hand when a model
is not kept. CodeCarbon runs offline and calls no outside service. The carbon intensity of the electricity
depends on where it runs: set `LILITTER_COUNTRY` to an ISO 3166 code (e.g. `export LILITTER_COUNTRY=AUS`) on your
own machine. On Kaggle, the Google Cloud region is read from the machine itself. Without either, CodeCarbon's
world average is used, and the row says so. On a laptop without a power sensor, the CPU's power is estimated.
This follows the Green Software Foundation's SCI for AI (#9).

## Licence and credits

The code is under the MIT licence (`LICENSE`). The datasets keep their own licences: `CREDITS.md` lists them, with
the credit to give wherever the data or a model trained on it is published.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins PyTorch 2.2.2 and NumPy 1.x on Intel Macs only, because that is the last PyTorch
built for them. Anywhere else it accepts any recent version and keeps one that is already installed. For
a specific CUDA build, use the official installer: https://pytorch.org/get-started/locally/

On Windows, activate with `.venv\Scripts\activate` instead.

### On Kaggle

Create a notebook, set Accelerator to a GPU and turn Internet on. PyTorch and the other packages are
already installed. Then run:

```bash
%cd /kaggle/working
!git -C lilitter pull || git clone -b main https://github.com/jujupiter/lilitter.git
%cd lilitter
!pip install -q codecarbon==3.3.2
!bash download_data.sh && python prepare_extra_data.py && python download_commons.py
!python train_mixed.py
!python benchmark.py models/resnet50_mixed.pth
```

Each run's energy is added to `results/runs.csv` in the notebook. Copy its new rows into the repository's
`results/runs.csv` and commit them, so that no run is left out (see "Energy" below).

Committed runs ("Save & Run All") publish everything in `/kaggle/working` as output, datasets included.
Keep the notebook private, or delete `data/` at the end of the run before making it public.

## Usage

```bash
# Data
bash download_data.sh
python split.py
python prepare_extra_data.py          # ~700 MB RealWaste zip + ~1,000 TACO photos
python download_commons.py            # the Commons test, development and training photos
python split.py --commons-train       # the Commons training pool: train/val by author

# Training
python train_mixed.py                 # trashnet + RealWaste + TACO -> models/resnet50_mixed.pth
python train_mixed.py --arch resnet18 # any model from ARCHS in common.py
python probe_siglip.py                # SigLIP encoder frozen, head only -> models/siglip_base_probe.pth (with the Commons pool if split)
python probe_siglip.py --zero-shot-weight 0.5   # half probe, half zero-shot head -> models/siglip_base_probe_zs50.pth
python probe_siglip.py --arch siglip_large --zero-shot-weight dev   # SigLIP-large -> models/siglip_large_probe_zsdev.pth

# Evaluation
python benchmark.py models/resnet50_mixed.pth
python benchmark.py results/benchmark_resnet50_mixed.csv   # report again, with confusion matrices, no model run
python predict.py path/to/photo.jpg   # uses models/resnet50_mixed.pth unless --model is given
```

Until November 2026 a model took two runs: one on trashnet alone (the "base" model), then a fine-tuning on all
three datasets. Their results stay in `results/` for comparison: `benchmark_resnet50_base.csv` and
`benchmark_resnet50_mixed_from_base.csv`.

The data scripts only download what is missing, so they are safe to run again. Both splits files are
committed, so every machine trains and tests on the same images: `split.py` and `prepare_extra_data.py`
keep them unless given `--force` / `--resplit`. `prepare_extra_data.py --add-categories` adds the TACO categories newly listed in
`TACO_CLASSES` (paper cups and drink cartons, as trash, #40) without changing any existing row: a crop from a photo
already in the split joins that photo's split, and new photos are split 70/15/15. Images listed in a split that could not be downloaded
(e.g. a TACO photo that was taken off Flickr) are skipped by training and benchmarking, with a message.

Models (`--arch`): `resnet18`, `resnet50` (default), `efficientnet_b0`, `convnext_tiny` with ImageNet weights from
torchvision, and `dinov2_small`, `dinov2_base` from Hugging Face (Apache 2.0, safetensors weights; train them with
a lower rate, e.g. `--lr 2e-5`). Checkpoints store their architecture, so `benchmark.py` and `predict.py`
work out the model to build by themselves.
`siglip_base` and `siglip_large` (SigLIP's image encoders, Apache 2.0) have their own preprocessing, a square
resize with no crop (224 and 256 px), and are trained by `probe_siglip.py` rather than `train_mixed.py`: the encoder stays frozen and only its head learns. The
probe encodes each image once and caches the features in `models/features_<arch>.pt`, so a second run only
encodes new images. `--zero-shot-weight W` blends the trained head with the zero-shot one of `zero_shot.py` (also a
linear head on the same features): W is fixed beforehand, or chosen on the development set with
`--zero-shot-weight dev`, never tuned on the test sets. `--limit N` checks that the
script runs on N images per source and split. The first ResNet-18 checkpoints (`models/best_model*.pth`, saved
before this) are plain weights and load as ResNet-18.

On a CPU-only machine the data loaders run in the main process (`NUM_WORKERS` in `common.py`):
worker processes there compete with training for the same cores, and on macOS they have hung the process.

## System requirements

- Python 3.11+
- `curl` and `unzip` (for the download script)
