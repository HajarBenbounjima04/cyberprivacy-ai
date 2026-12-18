# CyberPrivacy AI

Détection et masquage des données personnelles avant leur utilisation par un LLM.
Ce dépôt contient pour l'instant la partie 1 : données et modèle NER.

## Installation (Ubuntu)

```bash
git clone git@github.com:HajarBenbounjima04/cyberprivacy-ai.git
cd cyberprivacy-ai
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Données

Dataset synthétique 100 % fictif (français, 13 catégories) : voir `data/processed/DATASET_CARD.md`.

```bash
python -m src.data.generate_dataset
python -m src.data.check_leakage
pytest -q
```

## Entraînement et évaluation

```bash
python -m src.ner.train --model distilbert-base-multilingual-cased --name distilbert_multi
python -m src.ner.train --model cmarkea/distilcamembert-base --name distilcamembert
python -m src.ner.evaluate --model models/distilbert_multi --name distilbert_multi
python -m src.ner.evaluate --model models/distilcamembert --name distilcamembert
```

Résultats : `reports/metrics/` (P/R/F1 par entité, matrices de confusion, erreurs).

## Modèle

Les modèles (~500 Mo) ne sont pas dans Git. Téléchargement : **https://github.com/HajarBenbounjima04/cyberprivacy-ai/releases/download/v0.1-ner/distilcamembert.tar.gz**,
puis, à la racine du projet : `tar xzf distilcamembert.tar.gz` (crée `models/distilcamembert/`). Modèle recommandé : **distilcamembert**.

## Utilisation (contrat pour les personnes 2 et 3)

```python
from src.ner.predict import Detector
det = Detector("models/distilcamembert")
det.detect(texte)   # -> [{"text","type","start","end","score"}, ...]
```

- `score` est une probabilité brute, **pas une confiance calibrée**.
- Les types peuvent être confondus entre identifiants numériques (carte, CIN, passeport, CNSS) :
  la donnée est quand même détectée, mais l'étiquette peut être fausse.
- Les résultats sont mesurés sur données synthétiques : pas de garantie sur du texte réel.
  Le filtre par expressions régulières (personne 2) sert de filet de sécurité.
