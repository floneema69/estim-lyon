# estim-lyon

Estimation du prix des appartements à Lyon et dans le Rhône avec le machine learning, à partir des ventes immobilières réelles (DVF). Le modèle est servi par une API FastAPI, dans un conteneur Docker.

Projet de mi-parcours du [ML Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp) de DataTalksClub.

## Le problème

Quand on veut vendre ou acheter un appartement à Lyon, on regarde les annonces. Mais une annonce donne le prix demandé, pas le prix de vente réel. Les vrais prix existent : l'État publie les ventes immobilières dans la base DVF (Demandes de valeurs foncières).

Le but du projet : à partir de quelques infos sur un appartement (surface, nombre de pièces, commune, position, neuf ou ancien, date), prédire son prix de vente. C'est un problème de régression.

## Les données

Source : [DVF géolocalisées](https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres-geolocalisees/) sur data.gouv.fr, de juillet 2021 à juin 2026. On garde les ventes d'appartements du département du Rhône (69), Lyon compris.

Les données ne sont pas dans ce repo. Les conditions d'utilisation de DVF interdisent leur indexation par les moteurs de recherche. Le script `download_data.py` télécharge le fichier national (environ 600 Mo compressé, 3,9 Go une fois décompressé) et garde seulement les appartements du 69, dans `data/dvf_lyon.csv`.

### Nettoyage

| Étape | Lignes restantes |
| --- | --- |
| Appartements du Rhône extraits de DVF | 114 301 |
| Ventes classiques et neuf (VEFA) seulement | 113 708 |
| Ventes d'un seul appartement (une vente groupée affiche le prix de tout le lot sur chaque ligne) | 88 425 |
| Suppression des valeurs manquantes | 87 717 |
| Prix au m² entre le 1er et le 99e centile (944 à 8 443 €/m²) | 85 961 |
| Surface d'au moins 9 m², entre 1 et 8 pièces | 85 837 |

### Ce que montre l'analyse

- Les prix ont une longue traîne à droite. On entraîne donc les modèles sur `log1p(prix)`.
- La surface est la variable la plus liée au prix.
- La position compte beaucoup : un m² dans Lyon 6e coûte environ 3 fois plus cher qu'à Tarare. Le prix est élevé au centre et baisse dans toutes les directions, ce qu'une régression linéaire capte mal.
- Le neuf se vend plus cher que l'ancien, d'environ 1 000 €/m².
- Le prix médian au m² a baissé d'environ 11 % entre 2022 et 2026.

Le détail est dans `notebook.ipynb`.

## Les modèles

Erreur (RMSE) mesurée sur la validation, sur le logarithme du prix :

| Modèle | RMSE validation |
| --- | --- |
| Régression linéaire | 0,295 |
| Forêt aléatoire (100 arbres, `max_depth=20`) | 0,235 |
| XGBoost (`eta=0.3`, `max_depth=6`, `min_child_weight=20`, 500 arbres) | 0,2317 |

Les réglages ont été choisis un par un. Quand deux réglages sont à moins de 0,002 d'écart, je garde le plus simple : c'est l'ordre de grandeur de la variation due au hasard.

Modèle retenu : XGBoost, réentraîné sur train + validation (80 % des données).

**RMSE sur le test : 0,2226.** Pour un appartement vendu 220 000 €, l'estimation se situe en général entre 176 000 et 275 000 €.

## Structure du projet

| Fichier | Rôle |
| --- | --- |
| `download_data.py` | télécharge DVF et garde les appartements du 69 |
| `notebook.ipynb` | nettoyage, analyse, comparaison et réglage des modèles |
| `train.py` | entraîne le modèle final et l'enregistre dans `model/` |
| `model/model.json` | le modèle XGBoost |
| `model/dv.pkl` | le `DictVectorizer`, qui prépare les données d'un appartement |
| `predict.py` | l'API FastAPI |
| `Dockerfile` | l'image Docker de l'API |

## Lancer le projet

Il faut [uv](https://docs.astral.sh/uv/) et, pour la dernière partie, Docker.

### Installer

```bash
git clone https://github.com/floneema69/estim-lyon.git
cd estim-lyon
uv sync
```

### Réentraîner le modèle (facultatif)

Le modèle entraîné est déjà dans `model/`. Pour le refaire :

```bash
uv run python download_data.py
uv run python train.py
```

### Lancer l'API en local

```bash
uv run uvicorn predict:app --port 9696
```

### Lancer l'API avec Docker

```bash
docker build -t estim-lyon .
docker run --rm -p 9696:9696 estim-lyon
```

### Tester

```bash
curl -X POST http://localhost:9696/predict \
  -H "Content-Type: application/json" \
  -d '{"code_commune": "69386", "surface_reelle_bati": 64, "nombre_pieces_principales": 3, "longitude": 4.85, "latitude": 45.77, "neuf": 0, "annee": 2026, "mois": 6}'
```

Réponse :

```json
{"price": 350072}
```

`code_commune` est le code INSEE de la commune. À Lyon, chaque arrondissement a le sien, de `69381` (1er) à `69389` (9e).

## Limites et suite

- Il faut donner la longitude, la latitude et le code INSEE, ce qui n'est pas pratique. La prochaine version acceptera une adresse, convertie en coordonnées avec l'API Adresse de l'État.
- Le modèle ne connaît ni l'étage, ni l'état, ni la présence d'un balcon : DVF ne les donne pas. Une partie de l'erreur vient de là.

## Stack

Python 3.12, uv, pandas, scikit-learn, XGBoost, matplotlib, FastAPI, uvicorn, Docker.

## Licence

MIT