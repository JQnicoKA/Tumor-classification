# Classification de tumeurs pulmonaires

Reconnaître le type d'une tumeur du poumon à partir d'une image de scanner thoracique, en comparant 12 modèles de machine learning et de deep learning.

> Projet pédagogique : les prédictions ne constituent en aucun cas un avis médical.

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

<!-- À compléter après l'entraînement : tableau affiché par notebooks/comparaison.ipynb,
     puis graphique : ![Comparaison des modèles](results/comparaison.png) -->
*Modèles en cours de réentraînement sur les données sans doublons, résultats à venir.*

### Limites

- Le jeu de données est petit : quelques images suffisent à faire bouger les scores.
- Les scanners normaux sont en moyenne plus grands que les autres. Ils pourraient venir d'une source différente, qu'un modèle peut apprendre à reconnaître au lieu de la tumeur.
- Les images ne sont pas reliées à des patients : plusieurs coupes d'une même personne peuvent se trouver dans des jeux différents.

## Pour aller plus loin

### Installation

Il faut Python 3.9 à 3.12.

```bash
git clone https://github.com/JQnicoKA/Tumor-classification.git
cd Tumor-classification
python3 -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Sur Mac, XGBoost a aussi besoin d'OpenMP : `brew install libomp`.

### Générer les modèles

Les modèles entraînés sont trop lourds pour GitHub. Chaque notebook en entraîne un, l'enregistre dans `models/` et écrit ses scores dans `results/` :

```bash
jupyter notebook notebooks/
```

On peut aussi en exécuter un sans l'ouvrir :

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/googleNet.ipynb
```

Une carte graphique est utilisée si elle est disponible (CUDA ou Mac). Les poids préentraînés sont téléchargés à la première exécution. Une fois les modèles entraînés, `comparaison.ipynb` produit le tableau et le graphique des résultats.

### Lancer l'application

```bash
streamlit run app.py
```

L'application classe une image du jeu de test ou une image importée, avec un seul modèle ou tous à la fois. Elle propose les modèles présents dans `models/` : il suffit d'en avoir entraîné un.

### Organisation du projet

```
├── app.py               Application Streamlit
├── data/                Images (train, valid, test)
├── notebooks/           Exploration, un notebook par modèle, comparaison
├── results/             Scores et graphique (créé par les notebooks)
├── models/              Modèles entraînés (créé par les notebooks, hors git)
└── src/
    ├── config.py        Chemins, classes, tailles d'image
    ├── data.py          Chargement, doublons, prétraitement
    ├── models.py        Définition des modèles
    ├── training.py      Entraînement et évaluation
    └── inference.py     Prédiction, utilisée par l'application
```
