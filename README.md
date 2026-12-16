# estim-lyon

Estimation du prix des appartements à Lyon avec le machine learning, entraînée sur les ventes immobilières réelles (DVF) et servie en API avec FastAPI et Docker.

Projet de mi-parcours du [ML Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp) de DataTalksClub.

## Le problème

Quand on veut vendre ou acheter un appartement à Lyon, on regarde les annonces. Mais une annonce donne le prix demandé, pas le prix de vente réel. Les vrais prix existent : depuis 2019, l'État publie toutes les ventes immobilières dans la base DVF (Demandes de valeurs foncières).

Le but du projet : à partir de quelques infos sur un appartement (surface, nombre de pièces, arrondissement, position), prédire son prix de vente. C'est un problème de régression.

Le modèle est servi par une API. On lui envoie les caractéristiques d'un appartement, elle renvoie un prix estimé.

## Les données

Source : [DVF géolocalisées](https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres-geolocalisees/) sur data.gouv.fr.

On garde seulement les ventes d'appartements à Lyon.

Les données ne sont pas dans ce repo. Les conditions d'utilisation de DVF interdisent leur indexation par les moteurs de recherche. Le script `download_data.py` les télécharge et les filtre en local, dans le dossier `data/`.

## Installation

Il faut [uv](https://docs.astral.sh/uv/).

```bash
git clone git@github.com:floneema69/estim-lyon.git
cd estim-lyon
uv sync
```

## Utilisation

À venir :

- `download_data.py` : télécharger et filtrer les données
- `notebook.ipynb` : nettoyage, analyse et comparaison des modèles
- `train.py` : entraîner le modèle final
- `predict.py` : l'API FastAPI
- Docker

## Stack

Python 3.12, uv, pandas, scikit-learn, XGBoost, FastAPI, Docker.

## Licence

MIT
