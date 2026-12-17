"""Chargement des modèles entraînés et prédiction sur une image."""
import joblib
import torch

from .data import to_tensor, to_vector
from .models import DL_MODELS, MODEL_NAMES, build_network, model_path


def available_models():
    """Clés des modèles déjà entraînés, présents dans models/."""
    return [key for key in MODEL_NAMES if model_path(key).exists()]


def load_model(key):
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
