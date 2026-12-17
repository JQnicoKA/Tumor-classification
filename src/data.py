"""Chargement des images, suppression des doublons et prétraitement."""
import hashlib

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .config import CLASSES, DATA_DIR, DL_IMAGE_SIZE, ML_IMAGE_SIZE

SPLITS = ["train", "valid", "test"]
EXTENSIONS = {".png", ".jpg", ".jpeg"}

# Moyenne et écart-type d'ImageNet, attendus par les réseaux préentraînés.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def open_image(source):
    """Ouvre une image (chemin ou fichier envoyé) en RGB."""
    with Image.open(source) as image:
        return image.convert("RGB")


def list_images():
    """Liste toutes les images, avec leur jeu, leur label et l'empreinte de leurs pixels."""
    rows = []
    for split in SPLITS:
        for label, name in enumerate(CLASSES):
            for path in sorted((DATA_DIR / split / name).iterdir()):
                if path.suffix.lower() not in EXTENSIONS:
                    continue
                image = open_image(path)
                digest = hashlib.md5(str(image.size).encode() + image.tobytes()).hexdigest()
                rows.append((str(path), split, name, label, *image.size, digest))
    columns = ["path", "split", "class_name", "label", "width", "height", "hash"]
    return pd.DataFrame(rows, columns=columns)


def remove_duplicates(images):
    """Ne garde qu'un exemplaire de chaque image.

    Une image présente dans plusieurs jeux reste dans le test en priorité, puis dans la
    validation : aucune image évaluée n'a donc été vue à l'entraînement. Les images
    identiques mais étiquetées différemment sont écartées.
    """
    consistent = images[images.groupby("hash")["label"].transform("nunique") == 1]
    priority = consistent["split"].map({"test": 0, "valid": 1, "train": 2})
    ordered = consistent.assign(priority=priority).sort_values("priority", kind="stable")
    unique = ordered.drop_duplicates("hash").drop(columns="priority")
    return unique.sort_index().reset_index(drop=True)


def load_splits():
    """Renvoie {"train": df, "valid": df, "test": df}, sans doublons."""
    images = remove_duplicates(list_images())
    return {s: images[images["split"] == s].reset_index(drop=True) for s in SPLITS}


def to_vector(image):
    """Prétraitement ML classique : niveaux de gris, redimensionnement, mise à plat."""
    image = image.convert("L").resize(ML_IMAGE_SIZE, Image.BILINEAR)
    return np.asarray(image, dtype=np.float32).reshape(-1) / 255


def to_tensor(image):
    """Prétraitement deep learning : redimensionnement et normalisation ImageNet."""
    image = image.convert("RGB").resize(DL_IMAGE_SIZE, Image.BILINEAR)
    array = (np.asarray(image, dtype=np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(array.transpose(2, 0, 1))


def load_vectors(df):
    """Renvoie (X, y) pour scikit-learn et XGBoost."""
    return np.stack([to_vector(open_image(p)) for p in df["path"]]), df["label"].to_numpy()


class CTScanDataset(Dataset):
    """Jeu de données PyTorch. Les images sont gardées en mémoire."""

    def __init__(self, df):
        self.images = [to_tensor(open_image(p)) for p in df["path"]]
        self.labels = df["label"].tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index], self.labels[index]
