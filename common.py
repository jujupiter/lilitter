"""Shared by every script: classes, image transforms, dataset, model, batch prediction and run measurement."""
import csv
import os
import platform
import time
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

DEVICE = (
    torch.device("cuda") if torch.cuda.is_available()
    else torch.device("mps") if torch.backends.mps.is_available()
    else torch.device("cpu")
)
# Loader worker processes only pay off when a GPU does the maths. On a CPU they compete with
# training for the same cores and RAM, and on macOS they have hung the process at shutdown.
NUM_WORKERS = 0 if DEVICE.type == "cpu" else 4

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

TRASHNET_SPLITS = "data/splits_trashnet.csv"
EXTRA_SPLITS = "data/splits_extra.csv"
COMMONS_TRAIN_SPLITS = "data/splits_commons_train.csv"  # the Commons training pool (#42): train and val only
# Pretrained ImageNet backbones that build_model() can start from. Each gets a new 6-class head.
ARCHS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),                 # 11.7M params, 1.8 GFLOPs
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),                 # 25.6M params, 4.1 GFLOPs
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),  # 5.3M params, 0.4 GFLOPs
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.DEFAULT),  # 28.6M params, 4.5 GFLOPs
    # DINOv2 (Apache 2.0) from Hugging Face, weights in safetensors only: self-supervised, strong on unfamiliar photos
    "dinov2_small": "facebook/dinov2-small",                                        # 22M params
    "dinov2_base": "facebook/dinov2-base",                                          # 86M params
    # SigLIP's image encoder (Apache 2.0): its own preprocessing (siglip_transform). probe_siglip.py trains its head only
    "siglip_base": "google/siglip-base-patch16-224",                                # 93M params
    "siglip_large": "google/siglip-large-patch16-256",                              # 316M params, 256 x 256 images
}
DEFAULT_ARCH = "resnet50"


def mixed_checkpoint(arch):
    """train_mixed.py: trashnet + RealWaste + TACO."""
    return f"models/{arch}_mixed.pth"


TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
EVAL_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def siglip_transform(size):
    """SigLIP's own preprocessing: a size x size resize with no crop, pixel values scaled to [-1, 1]."""
    return transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])



def eval_transform(model):
    """The preprocessing a model expects: EVAL_TF unless it carries its own."""
    return getattr(model, "transform", EVAL_TF)


class TrashDataset(Dataset):
    """Images listed in a dataframe with `path` and `label` columns."""

    def __init__(self, df, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row.path).convert("RGB")
        return self.transform(image), CLASS_TO_IDX[row.label]


class DinoClassifier(nn.Module):
    """A DINOv2 backbone with a 6-class head on its class token."""

    def __init__(self, name, pretrained=True):
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model
        self.backbone = (Dinov2Model.from_pretrained(name, use_safetensors=True) if pretrained
                         else Dinov2Model(Dinov2Config.from_pretrained(name)))
        self.head = nn.Linear(self.backbone.config.hidden_size, len(CLASSES))

    def forward(self, x):
        return self.head(self.backbone(pixel_values=x).pooler_output)


class SiglipClassifier(nn.Module):
    """SigLIP's image encoder with a 6-class head on its image embedding, scaled to length 1 as in zero_shot.py."""

    def __init__(self, name, pretrained=True):
        super().__init__()
        from transformers import SiglipVisionConfig, SiglipVisionModel
        self.backbone = (SiglipVisionModel.from_pretrained(name, use_safetensors=True) if pretrained
                         else SiglipVisionModel(SiglipVisionConfig.from_pretrained(name)))
        self.head = nn.Linear(self.backbone.config.hidden_size, len(CLASSES))
        self.transform = siglip_transform(self.backbone.config.image_size)

    def features(self, x):
        return F.normalize(self.backbone(pixel_values=x).pooler_output, dim=-1)

    def forward(self, x):
        return self.head(self.features(x))


def build_model(arch, pretrained=True):
    """`arch` from ARCHS, with pretrained weights (unless pretrained=False) and a new 6-class head."""
    if isinstance(ARCHS[arch], str):  # Hugging Face backbone
        cls = SiglipClassifier if arch.startswith("siglip") else DinoClassifier
        return cls(ARCHS[arch], pretrained).to(DEVICE)
    constructor, weights = ARCHS[arch]
    model = constructor(weights=weights if pretrained else None)
    if hasattr(model, "fc"):  # ResNets
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    else:  # EfficientNet, ConvNeXt: the last layer of `classifier` is the head
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
    return model.to(DEVICE)


def save_model(model, arch, path):
    """Save the weights together with the architecture name, so load_model() can rebuild it."""
    Path(path).parent.mkdir(exist_ok=True)
    torch.save({"arch": arch, "state_dict": model.state_dict()}, path)


def load_checkpoint(path):
    """(arch, state_dict). Older checkpoints are a bare ResNet-18 state_dict."""
    ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
    if "state_dict" in ckpt:
        return ckpt["arch"], ckpt["state_dict"]
    return "resnet18", ckpt


def load_model(path):
    """Rebuild the checkpoint's architecture, without ImageNet weights: the checkpoint overwrites every layer anyway."""
    arch, state_dict = load_checkpoint(path)
    model = build_model(arch, pretrained=False)
    model.load_state_dict(state_dict)
    return model.eval()


def read_split_file(path):
    """A splits CSV, without the images that are not on disk (e.g. TACO photos that failed to download)."""
    df = pd.read_csv(path)
    present = df.path.map(lambda p: Path(p).exists())
    if not present.all():
        print(f"{path}: skipping {(~present).sum()} images that are not on disk")
    return df[present].reset_index(drop=True)


def load_splits(commons_train=False):
    """trashnet + RealWaste + TACO, with columns path, label, source, split; with commons_train, also the Commons
    training pool (#42), if it has been split."""
    parts = [read_split_file(TRASHNET_SPLITS).assign(source="trashnet"), read_split_file(EXTRA_SPLITS)]
    if commons_train and Path(COMMONS_TRAIN_SPLITS).exists():
        parts.append(read_split_file(COMMONS_TRAIN_SPLITS))
    return pd.concat(parts, ignore_index=True)


def predict_all(model, df):
    """Add pred, conf and ok columns to a dataframe of images."""
    model.eval()
    loader = DataLoader(TrashDataset(df, eval_transform(model)), batch_size=64, num_workers=NUM_WORKERS)
    preds, confs = [], []
    with torch.no_grad():
        for images, _ in loader:
            conf, idx = model(images.to(DEVICE)).softmax(1).max(1)
            preds += [CLASSES[i] for i in idx.cpu().tolist()]
            confs += conf.cpu().tolist()
    return df.assign(pred=preds, conf=confs, ok=lambda d: d.pred == d.label)


RUNS = Path("results/runs.csv")
RUN_COLUMNS = ["date", "script", "model", "outcome", "duration_s", "hardware", "energy_kwh", "emissions_gco2e", "location"]


def run_location():
    """Where the electricity comes from, for its carbon intensity, without calling any outside service:
    LILITTER_COUNTRY if set (ISO 3166 alpha-3, e.g. FRA); on Kaggle, the Google Cloud region given by the machine's
    own metadata server; otherwise nothing, and CodeCarbon uses its world average."""
    if os.environ.get("LILITTER_COUNTRY"):
        return dict(country_iso_code=os.environ["LILITTER_COUNTRY"].upper())
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        try:
            req = urllib.request.Request("http://metadata.google.internal/computeMetadata/v1/instance/zone",
                                         headers={"Metadata-Flavor": "Google"})
            zone = urllib.request.urlopen(req, timeout=2).read().decode().rsplit("/", 1)[-1]  # e.g. us-central1-a
            return dict(cloud_provider="gcp", cloud_region=zone.rsplit("-", 1)[0])
        except OSError:
            pass
    return {}


@contextmanager
def measured_run(script, model):
    """Measure a run with CodeCarbon (offline mode: no network call) and append it to results/runs.csv, whatever its
    outcome: done, failed (an error) or aborted (Ctrl+C). Change the outcome to `discarded` by hand for a run whose
    model is not kept. If CodeCarbon cannot run, the run goes on and is logged without energy."""
    start, tracker, outcome = time.monotonic(), None, "failed"
    try:
        from codecarbon import OfflineEmissionsTracker
        tracker = OfflineEmissionsTracker(save_to_file=False, log_level="error", **run_location())
        tracker.start()
    except Exception as err:  # never let measurement stop a run
        print(f"CodeCarbon is not measuring this run ({err}); it is logged without energy.")
        tracker = None
    try:
        yield
        outcome = "done"
    except KeyboardInterrupt:
        outcome = "aborted"
        raise
    finally:
        row = dict(date=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), script=script, model=str(model),
                   outcome=outcome, duration_s=round(time.monotonic() - start), hardware=platform.processor(),
                   energy_kwh="", emissions_gco2e="", location="")
        if tracker is not None:
            try:
                tracker.stop()
                d = tracker.final_emissions_data
                row.update(hardware=d.gpu_model if d.gpu_count else d.cpu_model, energy_kwh=f"{d.energy_consumed:.6f}",
                           emissions_gco2e=f"{d.emissions * 1000:.3f}",
                           location=d.cloud_region or d.country_iso_code or "world average")
            except Exception as err:
                print(f"CodeCarbon could not finish measuring ({err}); the run is logged without energy.")
        new = not RUNS.exists()
        RUNS.parent.mkdir(exist_ok=True)
        with RUNS.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=RUN_COLUMNS)
            if new:
                writer.writeheader()
            writer.writerow(row)
        print(f"Run logged in {RUNS}: {row['outcome']}, {row['duration_s']} s, "
              + (f"{row['energy_kwh']} kWh, {row['emissions_gco2e']} gCO2e ({row['location']})" if row["energy_kwh"] else "no energy figure"))
