# Dataset synthétique CyberPrivacy AI (v1)

- **Source** : générée par `src/data/generate_dataset.py` (seed fixe). 100 % fictive, aucune donnée réelle.
- **Langue** : français (contexte marocain et français).
- **13 catégories** : NOM, EMAIL, TELEPHONE, CIN, PASSEPORT, ADRESSE, IBAN, CARTE_BANCAIRE, MEDICAL, DATE_NAISSANCE, CNSS, IP, PLAQUE.
- **Format** : JSONL, `{"id","text","entities":[{"start","end","label","text"}]}` (offsets en caractères).
- **Partitions** : train 4000 / val 500 / test 500 / test_ood 300 documents (effectifs par entité : sortie de `check_leakage`).
- **Anti-fuite** : noms de famille répartis entre partitions disjointes, valeurs (email, IBAN, CIN…) uniques par partition, textes dédoublonnés, contrôle automatique (`pytest`).
- **test_ood** : gabarits de phrases jamais vus à l'entraînement (test de généralisation).
- **Limites** : gabarits répétitifs, vocabulaire médical fermé, nombre limité de noms de famille dans test et test_ood, formats simplifiés, pas de texte réel.
