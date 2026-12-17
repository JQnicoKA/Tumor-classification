"""Entraînement, évaluation et sauvegarde des modèles."""
import copy
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score, f1_score,
)
from torch.utils.data import DataLoader

from .config import LABELS, MODELS_DIR, RESULTS_DIR, SEED
from .data import CTScanDataset
from .models import DL_MODELS, MODEL_NAMES, build_network, model_path


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def predict_network(model, dataset, batch_size=16):
    """Renvoie les probabilités de chaque classe pour toutes les images du dataset."""
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        batches = [
            model(x.to(device)).softmax(dim=1).cpu()
            for x, _ in DataLoader(dataset, batch_size=batch_size)
        ]
    return torch.cat(batches).numpy()


def train_network(key, splits, epochs, batch_size, max_lr, device=None, pretrained=True):
    """Entraîne un réseau et garde les poids de l'époque la meilleure en validation.

    Renvoie (modèle, historique). Le jeu de test n'est jamais utilisé ici.
    """
    torch.manual_seed(SEED)
    device = device or get_device()
    print(f"Entraînement de {MODEL_NAMES[key]} sur {device}")

    train_set, valid_set = CTScanDataset(splits["train"]), CTScanDataset(splits["valid"])
    valid_labels = np.array(valid_set.labels)
    # drop_last : évite un dernier lot d'une seule image, refusé par la BatchNorm
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=True)

    model = build_network(key, pretrained).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=max_lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lr, total_steps=epochs * len(loader), pct_start=0.3
    )
    loss_fn = torch.nn.CrossEntropyLoss()

    history, best_loss, best_weights = [], float("inf"), None
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for x, y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())

        probabilities = predict_network(model, valid_set, batch_size)
        true_probability = probabilities[np.arange(len(valid_labels)), valid_labels]
        valid_loss = float(-np.log(np.clip(true_probability, 1e-12, 1)).mean())
        valid_accuracy = float((probabilities.argmax(axis=1) == valid_labels).mean())
        history.append({
            "epoch": epoch, "train_loss": float(np.mean(losses)),
            "valid_loss": valid_loss, "valid_accuracy": valid_accuracy,
        })
        print(f"Époque {epoch}/{epochs} | perte train {history[-1]['train_loss']:.3f} | "
              f"perte valid {valid_loss:.3f} | accuracy valid {valid_accuracy:.1%}")

        if valid_loss < best_loss:
            best_loss, best_weights = valid_loss, copy.deepcopy(model.state_dict())

    if best_weights is None:
        raise RuntimeError("La perte de validation n'a jamais été valide : baissez max_lr.")
    model.load_state_dict(best_weights)
    return model, pd.DataFrame(history)


def plot_history(history):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8))
    left.plot(history["epoch"], history["train_loss"], marker="o", label="Entraînement")
    left.plot(history["epoch"], history["valid_loss"], marker="o", label="Validation")
    left.set(title="Perte", xlabel="Époque")
    left.legend()
    right.plot(history["epoch"], history["valid_accuracy"], marker="o", color="tab:orange")
    right.set(title="Accuracy de validation", xlabel="Époque", ylim=(0, 1))
    fig.tight_layout()
    plt.show()


def evaluate(key, y_true, y_pred, split):
    """Affiche les scores et la matrice de confusion, et enregistre les scores."""
    scores = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{key}.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    results[split] = {name: round(float(value), 4) for name, value in scores.items()}
    path.write_text(json.dumps(results, indent=2) + "\n")

    print(f"{MODEL_NAMES[key]}, jeu {split} ({len(y_true)} images)")
    print(" | ".join(f"{name} : {value:.1%}" for name, value in scores.items()))
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=range(len(LABELS)), display_labels=LABELS,
        cmap="Blues", colorbar=False, xticks_rotation=30, ax=ax,
    )
    ax.set(title=f"{MODEL_NAMES[key]} ({split})", xlabel="Classe prédite", ylabel="Classe réelle")
    fig.tight_layout()
    plt.show()


def save_model(key, model):
    MODELS_DIR.mkdir(exist_ok=True)
    if key in DL_MODELS:
        weights = {name: tensor.cpu() for name, tensor in model.state_dict().items()}
        torch.save(weights, model_path(key))
    else:
        joblib.dump(model, model_path(key))
    print(f"Modèle enregistré dans models/{model_path(key).name}")


def load_results():
    """Rassemble les scores enregistrés, un modèle par ligne, du meilleur au moins bon."""
    rows = []
    for key, name in MODEL_NAMES.items():
        path = RESULTS_DIR / f"{key}.json"
        if not path.exists():
            continue
        results = json.loads(path.read_text())
        if {"valid", "test"} <= results.keys():
            rows.append({
                "Modèle": name,
                "Type": "Deep learning" if key in DL_MODELS else "ML classique",
                "Accuracy validation": results["valid"]["accuracy"],
                "Accuracy test": results["test"]["accuracy"],
                "Accuracy équilibrée test": results["test"]["balanced_accuracy"],
                "F1 macro test": results["test"]["macro_f1"],
            })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("Accuracy test", ascending=False, ignore_index=True)
