# estim-lyon

Estimation du prix des appartements à Lyon et dans le Rhône avec le machine learning, à partir des ventes immobilières réelles (DVF).

Projet de mi-parcours du [ML Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp) de DataTalksClub.

**Projet en cours.** Le code est sur la branche [`develop`](https://github.com/floneema69/estim-lyon/tree/develop).

## Le problème

Quand on veut vendre ou acheter un appartement à Lyon, on regarde les annonces. Mais une annonce donne le prix demandé, pas le prix de vente réel. Les vrais prix existent : l'État publie les ventes immobilières dans la base DVF (Demandes de valeurs foncières).

Le but du projet : à partir de quelques infos sur un appartement (surface, nombre de pièces, position, neuf ou ancien), prédire son prix de vente. C'est un problème de régression.

## Avancement

- [x] Téléchargement et filtrage des données (`download_data.py`)
- [x] Nettoyage : de 114 301 lignes à 85 837 ventes
- [x] Analyse exploratoire
- [x] Découpage en entraînement, validation et test
- [ ] Comparaison des modèles (en cours)
- [ ] Script d'entraînement du modèle final
- [ ] API FastAPI et Docker

## Premiers résultats

Erreur mesurée sur la validation, sur le logarithme du prix :

| Modèle | RMSE |
|---|---|
| Régression linéaire | 0,295 |
| Forêt aléatoire (100 arbres, profondeur 20) | 0,235 |

## Les données

Source : [DVF géolocalisées](https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres-geolocalisees/) sur data.gouv.fr, de juillet 2021 à juin 2026. On garde les ventes d'appartements du département 69.

Les données ne sont pas dans ce repo. Les conditions d'utilisation de DVF interdisent leur indexation par les moteurs de recherche. Le script `download_data.py` les télécharge et les filtre en local, dans le dossier `data/`.

## Installation

Il faut [uv](https://docs.astral.sh/uv/).

```bash
git clone -b develop https://github.com/floneema69/estim-lyon.git
cd estim-lyon
uv sync
uv run python download_data.py
```

L'analyse se trouve ensuite dans `notebook.ipynb`.

## Stack

Python 3.12, uv, pandas, scikit-learn, matplotlib. XGBoost, FastAPI et Docker sont prévus pour la suite.

## Licence

MIT
