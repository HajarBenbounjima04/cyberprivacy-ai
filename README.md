# CyberPrivacy AI

Détection et masquage des données personnelles avant leur utilisation par un LLM.
Ce dépôt contient la partie 1 (données et modèle NER) et la partie 2 (masquage,
contrôle des résidus et appel au LLM).

## Installation (Ubuntu)

```bash
git clone git@github.com:HajarBenbounjima04/cyberprivacy-ai.git
cd cyberprivacy-ai
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Sur Windows, activez l’environnement avec `.venv\Scripts\activate`, puis utilisez
les mêmes commandes avec Python.

## Application Streamlit

À la racine du dépôt :

```bash
streamlit run app.py
```

## Parcours utilisateur

1. Déposer : TXT, PDF textuel, texte collé ou dossier fictif dans `samples/`.
2. Vérifier : données surlignées, classement des données à confirmer, correction
   ou ajout manuel, niveau de risque, contrôle des résidus et validation humaine.
3. Interroger ou exporter : l’utilisateur voit exactement ce que Ollama va
   recevoir et confirme l’envoi. Les réponses affichent les vraies valeurs
   uniquement localement par réidentification.
4. Évaluer : métriques des deux modèles, détail par type, résidus et
   comparaison des instructions A et B avec notation manuelle.

Les exports disponibles sont le texte masqué, le rapport de masquage JSON et
le résumé par type CSV. Ils ne contiennent pas les valeurs personnelles
originales.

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

Les modèles (~500 Mo) ne sont pas dans Git. Télécharger [distilcamembert.tar.gz](https://github.com/HajarBenbounjima04/cyberprivacy-ai/releases/download/v0.1-ner/distilcamembert.tar.gz),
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

## Partie 2 — Masquage, contrôle des résidus et LLM

Le package `src/privacy/` complète le détecteur NER. Il remplace les entités
repérées par des balises comme `[NOM_1]` et `[EMAIL_1]`, contrôle le texte
masqué, puis appelle le LLM uniquement si les contrôles passent. Les valeurs
originales et la correspondance locale entre valeurs et balises ne sont jamais
envoyées au LLM.

### Utilisation du pipeline

```python
from src.ner.predict import Detector
from src.privacy.pipeline import run_privacy_pipeline

detector = Detector("models/distilcamembert")
document = "Contact fictif : test@example.com, téléphone 0612345678."
question = "Quelles coordonnées sont mentionnées ?"

result = run_privacy_pipeline(
    document,
    question,
    detector.detect(document),
    question_entities=detector.detect(question),
    prompt="B",  # "A" ou "B"
)

print(result.masked_text)
if result.allowed:
    print(result.answer)
else:
    print(result.errors)
```

`PipelineResult` expose le texte et la question masqués, les entités retenues,
les résultats des contrôles, le statut `allowed`, la réponse et les erreurs.
Les applications peuvent présenter le texte masqué à une personne pour
validation avant l’export. L’interface de validation et l’export Streamlit
relèvent de la partie 3.

### Configuration Ollama locale

Démarrez Ollama sur votre poste, puis installez le modèle utilisé par défaut :

```bash
ollama serve
ollama pull llama3.2:3b
```

L’application utilise uniquement l’endpoint local
`http://localhost:11434/v1/chat/completions` avec le modèle
`llama3.2:3b`. Aucun appel externe ni aucune clé API n’est nécessaire.
Vous pouvez aussi configurer les variables locales :

```bash
set CYBERPRIVACY_OLLAMA_ENDPOINT=http://localhost:11434/v1/chat/completions
set CYBERPRIVACY_OLLAMA_MODEL=llama3.2:3b
```

Seuls les noms d’hôte `localhost` et `127.0.0.1` sont acceptés.

### Contrôle et limites

`src/privacy/residual_filter.py` applique des règles regex aux données
structurées et au vocabulaire médical synthétique du dataset. Si une valeur
reconnue reste présente après le masquage, le pipeline bloque l’envoi. Ces
règles ne reconnaissent pas toutes les données personnelles en texte libre ;
le masquage n’est donc pas une garantie d’anonymisation.

Le détecteur traite les lignes longues avec des fenêtres de tokens
chevauchantes. Le pipeline reçoit du texte : l’extraction du texte d’un PDF ou
la lecture d’un fichier relève de l’application appelante.

### Évaluation

Calculer le taux de résidus sur les partitions synthétiques :

```python
from src.ner.predict import Detector
from src.privacy.evaluation import evaluate_residual_rate

detector = Detector("models/distilcamembert")
report = evaluate_residual_rate(detector, "data/processed/test.jsonl")
print(report["residual_rate_percent"])
```

Les rapports mesurés sont dans `reports/metrics/distilcamembert/` :
`residual_evaluation_test.json` et `residual_evaluation_test_ood.json`. Ils
portent sur les données synthétiques, pas sur des documents réels. Le tableau
`reports/metrics/prompt_comparison.csv` compare A et B sur deux exemples
fictifs ; cet essai est préliminaire et ne permet pas de conclure qu’un prompt
est meilleur.

Lancer les tests du dépôt :

```bash
python -m pytest -q
```
