"""Définition des modèles et registre utilisé par les notebooks et l'application."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from torch import nn
from torchvision import models as tv

from .config import CLASSES, DL_IMAGE_SIZE, MODELS_DIR, SEED

# Clé (nom des fichiers) -> nom affiché
ML_MODELS = {
    "k-means": "K-Means",
    "knn": "KNN",
    "logisticRegression": "Régression logistique",
    "randomForest": "Random Forest",
    "XGBoost": "XGBoost",
}
DL_MODELS = {
    "cnn": "CNN simple",
    "vgg16": "VGG16",
    "googleNet": "GoogleNet",
    "resNet34": "ResNet34",
    "resNext50": "ResNeXt50",
    "denseNet": "DenseNet121",
    "efficientNet": "EfficientNetV2-S",
}
MODEL_NAMES = {**ML_MODELS, **DL_MODELS}

BACKBONES = {
    "vgg16": tv.vgg16,
    "googleNet": tv.googlenet,
    "resNet34": tv.resnet34,
    "resNext50": tv.resnext50_32x4d,
    "denseNet": tv.densenet121,
    "efficientNet": tv.efficientnet_v2_s,
}


def model_path(key):
    return MODELS_DIR / f"{key}{'.pt' if key in DL_MODELS else '.joblib'}"


class SimpleCNN(nn.Module):
    """Petit réseau à trois convolutions, entraîné depuis zéro."""

    def __init__(self):
        super().__init__()
        width, height = DL_IMAGE_SIZE
        self.layers = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * (width // 8) * (height // 8), 128), nn.ReLU(),
            nn.Linear(128, len(CLASSES)),
        )

    def forward(self, x):
        return self.layers(x)


class TransferModel(nn.Module):
    """Réseau préentraîné sur ImageNet, suivi d'une couche linéaire à 4 sorties."""

    def __init__(self, key, pretrained):
        super().__init__()
        options = {}
        if key == "googleNet" and not pretrained:
            # Reproduit la configuration que torchvision applique avec les poids ImageNet.
            options = {"aux_logits": False, "transform_input": True, "init_weights": False}
        self.backbone = BACKBONES[key](weights="DEFAULT" if pretrained else None, **options)
        self.head = nn.Linear(1000, len(CLASSES))

    def forward(self, x):
        return self.head(self.backbone(x))


def build_network(key, pretrained=True):
    return SimpleCNN() if key == "cnn" else TransferModel(key, pretrained)


class KMeansClassifier(ClassifierMixin, BaseEstimator):
    """K-Means utilisé comme classifieur.

    Les numéros de clusters sont arbitraires : chaque cluster prend donc la classe
    majoritaire de ses images d'entraînement. Les probabilités renvoyées sont les
    proportions de chaque classe dans le cluster.
    """

    def __init__(self, n_clusters=4):
        self.n_clusters = n_clusters

    def fit(self, X, y):
        self.classes_ = np.arange(len(CLASSES))
        self.kmeans_ = KMeans(self.n_clusters, n_init=10, random_state=SEED).fit(X)
        counts = np.zeros((self.n_clusters, len(CLASSES)))
        np.add.at(counts, (self.kmeans_.labels_, y), 1)
        self.proportions_ = counts / counts.sum(axis=1, keepdims=True)
        return self

    def predict_proba(self, X):
        return self.proportions_[self.kmeans_.predict(X)]

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)
