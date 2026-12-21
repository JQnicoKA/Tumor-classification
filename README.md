# Classification de tumeurs pulmonaires

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white) ![XGBoost](https://img.shields.io/badge/XGBoost-189FDD?style=for-the-badge) ![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

Reconnaître le type d'une tumeur du poumon à partir d'une image de scanner thoracique, en comparant 12 modèles de machine learning et de deep learning.

**[Essayer l'application en ligne](https://classification-tumeurs.streamlit.app)**

[![Capture de l'application](assets/Capture_streamlit_poumons.png)](https://classification-tumeurs.streamlit.app)

## Le problème

Le cancer du poumon prend plusieurs formes, qui ne se soignent pas de la même façon. À partir d'une coupe de scanner, le modèle doit choisir entre quatre classes :

| Classe | Description |
|---|---|
| Adénocarcinome | Forme la plus fréquente, souvent en périphérie du poumon |
| Carcinome à grandes cellules | Forme plus rare, à croissance rapide |
| Carcinome épidermoïde | Souvent situé près des bronches principales, lié au tabac |
| Normal | Aucune tumeur |

### Les données

Le dossier `data/` contient 1 000 images, mais seulement 847 sont uniques. Surtout, 46 des 315 images de test figurent aussi dans le jeu d'entraînement, ce qui fausserait l'évaluation. Les doublons sont donc écartés au chargement, ainsi qu'une image présente sous deux étiquettes différentes :

| Jeu | Images d'origine | Images utilisées |
|---|---|---|
| Entraînement | 613 | 493 |
| Validation | 72 | 65 |
| Test | 315 | 288 |

L'analyse complète est dans [`00_exploration.ipynb`](notebooks/00_exploration.ipynb).

## Les modèles

**Machine learning classique**, sur les pixels bruts (100 × 100, niveaux de gris) :

- **K-Means** : regroupe les images sans utiliser les labels, sert de point de comparaison
- **KNN** : compare l'image à ses plus proches voisines
- **Régression logistique** : modèle linéaire
- **Random Forest** : vote de 300 arbres de décision
- **XGBoost** : arbres construits successivement, chacun corrigeant les précédents

**Deep learning**, sur des images de 224 × 224 pixels :

- **CNN simple** : trois couches de convolution, entraîné depuis zéro
- **VGG16, GoogleNet, ResNet34, ResNeXt50, DenseNet121, EfficientNetV2-S** : réseaux préentraînés sur ImageNet, puis réentraînés sur les scanners

## Les résultats

Scores sur les 288 images de test, jamais vues pendant l'entraînement :

| Modèle | Type | Accuracy | Accuracy équilibrée | F1 macro |
|---|---|---|---|---|
| **EfficientNetV2-S** | Deep learning | **92,7 %** | **94,4 %** | **93,2 %** |
| DenseNet121 | Deep learning | 90,3 % | 91,8 % | 92,0 % |
| ResNet34 | Deep learning | 88,9 % | 91,1 % | 90,9 % |
| GoogleNet | Deep learning | 86,5 % | 88,0 % | 88,1 % |
| VGG16 | Deep learning | 86,1 % | 87,2 % | 86,5 % |
| ResNeXt50 | Deep learning | 85,1 % | 86,6 % | 85,7 % |
| XGBoost | ML classique | 53,5 % | 61,5 % | 60,8 % |
| Régression logistique | ML classique | 46,2 % | 49,0 % | 43,9 % |
| CNN simple | Deep learning | 44,8 % | 56,6 % | 50,7 % |
| Random Forest | ML classique | 44,1 % | 51,1 % | 52,1 % |
| KNN | ML classique | 39,6 % | 45,8 % | 47,4 % |
| K-Means | ML classique | 25,7 % | 27,0 % | 16,2 % |

L'accuracy équilibrée est la moyenne des taux de réussite de chaque classe : elle évite qu'une classe plus fréquente domine le score.

![Comparaison des modèles](results/comparaison.png)

- **Le préentraînement fait la différence.** Les six réseaux préentraînés dépassent 85 %, alors que le CNN entraîné depuis zéro reste au niveau des modèles classiques.
- **Le meilleur modèle confond surtout les cancers entre eux.** Sur ses 21 erreurs, EfficientNetV2-S prend 12 adénocarcinomes pour des carcinomes à grandes cellules. Il ne classe aucune tumeur comme normale.

### Limites

- Le jeu de données est petit : quelques images suffisent à faire bouger les scores, et chaque modèle n'a été entraîné qu'une fois. Les petits écarts entre réseaux ne sont donc pas significatifs.

## Pour aller plus loin

<details>
<summary><b>Installation</b></summary>

Il faut Python 3.9 à 3.12.

```bash
git clone https://github.com/JQnicoKA/Tumor-classification.git
cd Tumor-classification
python3 -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Sur Mac, XGBoost a aussi besoin d'OpenMP : `brew install libomp`. Sur un Mac Intel, Homebrew risque de le compiler longuement. On peut utiliser à la place la copie fournie avec scikit-learn :

```bash
SP=$(python -c "import site; print(site.getsitepackages()[0])")
install_name_tool -add_rpath @loader_path/../../sklearn/.dylibs "$SP/xgboost/lib/libxgboost.dylib"
codesign -f -s - "$SP/xgboost/lib/libxgboost.dylib"
```

</details>

<details>
<summary><b>Générer les modèles</b></summary>

Les modèles entraînés sont trop lourds pour GitHub. Chaque notebook en entraîne un, l'enregistre dans `models/` et écrit ses scores dans `results/` :

```bash
jupyter notebook notebooks/
```

On peut aussi en exécuter un sans l'ouvrir :

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/googleNet.ipynb
```

Une carte graphique est utilisée si elle est disponible (CUDA ou Mac). Sans elle, les réseaux de neurones peuvent être entraînés sur Google Colab. Les poids préentraînés sont téléchargés à la première exécution. Une fois les modèles entraînés, `comparaison.ipynb` produit le tableau et le graphique des résultats.

</details>

<details>
<summary><b>Lancer l'application</b></summary>

```bash
streamlit run app.py
```

L'application classe une image du jeu de test ou une image importée, avec un seul modèle ou tous à la fois. Inutile d'entraîner les modèles pour la lancer : ceux qui manquent dans `models/` sont téléchargés depuis la [release GitHub](https://github.com/JQnicoKA/Tumor-classification/releases/tag/modeles-v1) à leur première utilisation.

</details>

<details>
<summary><b>Organisation du projet</b></summary>

```
├── app.py               Application Streamlit
├── assets/              Capture de l'application
├── data/                Images (train, valid, test)
├── notebooks/           Exploration, un notebook par modèle, comparaison
├── results/             Scores et graphique (créé par les notebooks)
├── models/              Modèles entraînés (créés par les notebooks ou téléchargés, hors git)
└── src/
    ├── config.py        Chemins, classes, tailles d'image
    ├── data.py          Chargement, doublons, prétraitement
    ├── models.py        Définition des modèles
    ├── training.py      Entraînement et évaluation
    └── inference.py     Prédiction, utilisée par l'application
```

</details>
