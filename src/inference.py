"""Chargement des modèles entraînés et prédiction sur une image."""
import os
import tempfile
import urllib.request

import joblib
import torch

from .config import MODELS_DIR, MODELS_URL
from .data import to_tensor, to_vector
from .models import DL_MODELS, build_network, model_path


def download_model(key):
    """Télécharge le modèle depuis la release GitHub s'il n'est pas dans models/."""
    path = model_path(key)
    if path.exists():
        return
    MODELS_DIR.mkdir(exist_ok=True)
    # Fichier temporaire, renommé à la fin : un téléchargement interrompu ne laisse
    # pas de modèle incomplet.
    descriptor, temporary = tempfile.mkstemp(dir=MODELS_DIR, suffix=".part")
    try:
        with os.fdopen(descriptor, "wb") as output:
            with urllib.request.urlopen(f"{MODELS_URL}/{path.name}", timeout=60) as response:
                while chunk := response.read(1 << 20):
                    output.write(chunk)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def load_model(key):
    download_model(key)
    if key not in DL_MODELS:
        return joblib.load(model_path(key))
    model = build_network(key, pretrained=False)
    model.load_state_dict(torch.load(model_path(key), map_location="cpu", weights_only=True))
    return model.eval()


def predict(key, model, image):
    """Renvoie la probabilité de chaque classe, dans l'ordre de CLASSES."""
    if key not in DL_MODELS:
        return model.predict_proba(to_vector(image)[None])[0]
    with torch.no_grad():
        return model(to_tensor(image)[None]).softmax(dim=1)[0].numpy()
