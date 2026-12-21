"""Chemins et constantes partagés par les notebooks et l'application."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# L'ordre de cette liste définit les labels 0 à 3, pour tous les modèles.
CLASSES = ["adenocarcinoma", "large_cell_carcinoma", "normal", "squamous_cell_carcinoma"]
CLASS_LABELS = {
    "adenocarcinoma": "Adénocarcinome",
    "large_cell_carcinoma": "Carcinome à grandes cellules",
    "normal": "Normal",
    "squamous_cell_carcinoma": "Carcinome épidermoïde",
}
LABELS = [CLASS_LABELS[c] for c in CLASSES]

ML_IMAGE_SIZE = (100, 100)  # (largeur, hauteur), modèles de ML classique
DL_IMAGE_SIZE = (224, 224)  # (largeur, hauteur), réseaux de neurones
SEED = 42

# Release GitHub contenant les modèles entraînés : l'application y télécharge ceux
# qui manquent dans models/.
MODELS_URL = "https://github.com/JQnicoKA/Tumor-classification/releases/download/modeles-v1"
