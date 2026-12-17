"""Application Streamlit : classification d'un scanner thoracique.

Lancement : streamlit run app.py
"""
import pandas as pd
import streamlit as st
from PIL import UnidentifiedImageError

from src.config import CLASS_LABELS, CLASSES, DATA_DIR, LABELS
from src.data import open_image
from src.inference import available_models, load_model, predict
from src.models import MODEL_NAMES

st.set_page_config(page_title="Classification de tumeurs pulmonaires", page_icon="🫁", layout="wide")


@st.cache_resource(show_spinner="Chargement du modèle...", max_entries=3)
def get_model(key):
    return load_model(key)


def choose_image():
    """Renvoie (image, classe réelle ou None)."""
    source = st.radio("Source de l'image", ["Image d'exemple", "Importer une image"])
    if source == "Importer une image":
        file = st.file_uploader("Scanner thoracique", type=["png", "jpg", "jpeg"])
        if file is None:
            return None, None
        try:
            return open_image(file), None
        except (UnidentifiedImageError, OSError):
            st.error("Ce fichier n'est pas une image lisible.")
            return None, None

    name = st.selectbox("Classe réelle", CLASSES, format_func=CLASS_LABELS.get)
    paths = sorted((DATA_DIR / "test" / name).glob("*.png"))
    if not paths:
        st.error(f"Aucune image dans data/test/{name}.")
        return None, None
    path = st.selectbox("Image du jeu de test", paths, format_func=lambda p: p.name)
    return open_image(path), name


def show_single(key, image):
    probabilities = predict(key, get_model(key), image)
    best = probabilities.argmax()
    st.metric(f"Prédiction de {MODEL_NAMES[key]}", LABELS[best])
    for label, probability in zip(LABELS, probabilities):
        st.progress(float(min(max(probability, 0), 1)), text=f"{label} : {probability:.1%}")
    if key == "k-means":
        st.caption("Pour K-Means, il s'agit de la part de chaque classe dans le cluster de l'image.")


def show_all(keys, image):
    rows = []
    progress = st.progress(0.0)
    for i, key in enumerate(keys):
        progress.progress(i / len(keys), text=f"Prédiction de {MODEL_NAMES[key]}...")
        probabilities = predict(key, get_model(key), image)
        rows.append({
            "Modèle": MODEL_NAMES[key],
            "Prédiction": LABELS[probabilities.argmax()],
            **{label: float(p) * 100 for label, p in zip(LABELS, probabilities)},
        })
    progress.empty()

    table = pd.DataFrame(rows)
    votes = table["Prédiction"].value_counts()
    winners = votes[votes == votes.max()].index.tolist()
    st.metric("Vote majoritaire" if len(winners) == 1 else "Égalité",
              " / ".join(winners), f"{votes.max()} modèles sur {len(keys)}", delta_color="off")
    st.dataframe(table, hide_index=True, column_config={
        label: st.column_config.ProgressColumn(format="%.1f %%", min_value=0, max_value=100)
        for label in LABELS
    })


st.title("🫁 Classification de tumeurs pulmonaires")
st.caption("Projet pédagogique : ces prédictions ne constituent en aucun cas un avis médical.")

keys = available_models()
with st.sidebar:
    image, true_class = choose_image()
    if keys:
        mode = st.radio("Mode", ["Un modèle", "Comparer tous les modèles"])
        if mode == "Un modèle":
            selected = st.selectbox("Modèle", keys, format_func=MODEL_NAMES.get)

if not keys:
    st.warning("Aucun modèle entraîné dans `models/`. Exécutez d'abord un notebook de `notebooks/`.")

if image is None:
    st.info("Choisissez une image dans le panneau de gauche.")
else:
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.image(image, caption="Image analysée")
        if true_class:
            st.write(f"Classe réelle : **{CLASS_LABELS[true_class]}**")
    with right:
        if keys and mode == "Un modèle":
            show_single(selected, image)
        elif keys:
            show_all(keys, image)
