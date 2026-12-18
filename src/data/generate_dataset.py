"""Dataset synthétique FR (contexte marocain/français) pour le NER de données personnelles.
Toutes les données sont fictives."""
import argparse, json, random, re, string, unicodedata
from pathlib import Path

PRENOMS = ["Mohamed","Fatima","Youssef","Khadija","Ahmed","Salma","Omar","Imane","Hamza","Zineb",
 "Mehdi","Nadia","Anas","Sara","Karim","Houda","Rachid","Samira","Amine","Leila","Yassine","Meryem",
 "Hicham","Soukaina","Walid","Aicha","Bilal","Ghita","Reda","Asmae","Thomas","Camille","Lucas","Emma",
 "Hugo","Léa","Nicolas","Julie","Antoine","Sophie","Ilyas","Hajar","Driss","Kenza","Adil","Rim",
 "Tariq","Nawal","Saad","Hind"]
NOMS = ["Alami","Benani","El Idrissi","Bennani","Tazi","Berrada","Chraibi","Fassi","Lahlou","Mansouri",
 "Ouazzani","Skalli","Sebti","Kettani","Zniber","Amrani","Benjelloun","Cherkaoui","El Fassi","Haddad",
 "Jabri","Karimi","Lazrak","Mernissi","Naciri","Rahmani","Saidi","Tahiri","Yousfi","Zahidi",
 "Benslimane","El Amrani","Belhaj","Bouazza","Daoudi","Ennaji","Filali","Guennoun","Hajji","Idrissi",
 "Jamai","Khalil","Louali","Mouline","Nejjar","Ouhmid","Raji","Slaoui","Tounsi","Zerouali",
 "Martin","Bernard","Dubois","Moreau","Laurent","Lefebvre","Girard","Rousseau"]
VILLES = [("Casablanca","20000"),("Rabat","10000"),("Marrakech","40000"),("Fès","30000"),("Tanger","90000"),
 ("Agadir","80000"),("Oujda","60000"),("Tétouan","93000"),("Meknès","50000"),("Kénitra","14000"),
 ("Paris","75008"),("Lyon","69003")]
VOIES = ["rue Ibn Sina","avenue Hassan II","boulevard Mohammed V","rue des Orangers","avenue Allal Ben Abdellah",
 "boulevard Zerktouni","rue de la Liberté","rue Ibn Battouta","avenue des FAR","rue Moulay Youssef",
 "boulevard d'Anfa","rue Al Massira"]
QUARTIERS = ["Maârif","Agdal","Guéliz","Hay Riad","Océan","Bourgogne","Californie","Les Orangers","Gauthier","Souissi"]
MEDICAL = ["diabète de type 2","hypertension artérielle","asthme","migraine chronique","insuline","Metformine 850 mg",
 "Doliprane 1000 mg","Amoxicilline 500 mg","cancer du sein","VIH","hépatite B","épilepsie","dépression sévère",
 "anémie ferriprive","tuberculose","insuffisance rénale","allergie à la pénicilline","Ventoline","arthrose",
 "Oméprazole 20 mg","Atorvastatine 20 mg","trouble bipolaire","grossesse à risque","chimiothérapie"]
DOMAINES = ["gmail.com","hotmail.fr","yahoo.fr","outlook.com","menara.ma","uca.ac.ma","entreprise.ma","protonmail.com"]
ORGS = ["Attijariwafa Bank","Maroc Telecom","OCP","Clinique Al Madina","Université Hassan II","Lydec","CIH Bank","Renault Maroc"]
MOIS = ["janvier","février","mars","avril","mai","juin","juillet","août","septembre","octobre","novembre","décembre"]
EXEMPT_UNIQUE = {"NOM", "MEDICAL"}   # NOM: séparé par partition des noms de famille ; MEDICAL: vocabulaire fermé

def digits(r, n): return "".join(r.choice(string.digits) for _ in range(n))
def ascii_low(s): return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower().replace(" ", "")
def group4(s): return " ".join(s[i:i+4] for i in range(0, len(s), 4))

def luhn_digit(body):
    total = 0
    for i, ch in enumerate(reversed(body)):
        n = int(ch)
        if i % 2 == 0:
            n *= 2
            if n > 9: n -= 9
        total += n
    return str((10 - total % 10) % 10)

def fmt_date(r, y0, y1):
    d, m, y = r.randint(1, 28), r.randint(1, 12), r.randint(y0, y1)
    k = r.random()
    if k < .5: return f"{d:02d}/{m:02d}/{y}"
    if k < .8: return f"{d} {MOIS[m-1]} {y}"
    return f"{y}-{m:02d}-{d:02d}"

def g_nom(r, sn):
    p, n = r.choice(PRENOMS), r.choice(sn)
    k = r.random()
    if k < .7: return f"{p} {n}"
    if k < .9: return f"{n.upper()} {p}"
    return f"{p[0]}. {n}"

def g_email(r, sn):
    p, n = ascii_low(r.choice(PRENOMS)), ascii_low(r.choice(sn))
    sep = r.choice([".", "_", ""])
    suffix = r.choice(["", "", str(r.randint(1, 99))])
    return f"{p}{sep}{n}{suffix}@{r.choice(DOMAINES)}"

def g_tel(r, sn):
    pre = r.choice(["06", "07", "05"]); x = [digits(r, 2) for _ in range(4)]
    f = r.randint(0, 4)
    if f == 0: return f"{pre} {' '.join(x)}"
    if f == 1: return f"+212 {pre[1]} {' '.join(x)}"
    if f == 2: return f"+212{pre[1]}{''.join(x)}"
    if f == 3: return f"{pre}{''.join(x)}"
    return f"{pre}.{'.'.join(x)}"

def g_cin(r, sn):
    return "".join(r.choices(string.ascii_uppercase, k=r.choice([1, 2]))) + digits(r, r.choice([5, 6]))

def g_passeport(r, sn):
    return "".join(r.choices(string.ascii_uppercase, k=2)) + digits(r, 7)

def g_adresse(r, sn):
    ville, cp = r.choice(VILLES)
    return f"{r.randint(1, 250)} {r.choice(VOIES)}, {r.choice(QUARTIERS)}, {cp[:3]}{digits(r, 2)} {ville}"

def g_iban(r, sn):
    raw = ("MA" + digits(r, 26)) if r.random() < .8 else ("FR" + digits(r, 25))
    return group4(raw) if r.random() < .6 else raw

def g_carte(r, sn):
    body = r.choice(["4", "5"]) + digits(r, 14); num = body + luhn_digit(body)
    k = r.random()
    if k < .5: return group4(num)
    if k < .8: return "-".join(num[i:i+4] for i in range(0, 16, 4))
    return num

def g_medical(r, sn): return r.choice(MEDICAL)
def g_dob(r, sn): return fmt_date(r, 1940, 2008)
def g_cnss(r, sn): return digits(r, 9)
def g_ip(r, sn): return ".".join(str(r.randint(1, 254)) for _ in range(4))
def g_plaque(r, sn): return f"{r.randint(1, 99999)}-{r.choice('ABDEHJ')}-{r.randint(1, 89)}"

GEN = {"NOM": g_nom, "EMAIL": g_email, "TELEPHONE": g_tel, "CIN": g_cin, "PASSEPORT": g_passeport,
       "ADRESSE": g_adresse, "IBAN": g_iban, "CARTE_BANCAIRE": g_carte, "MEDICAL": g_medical,
       "DATE_NAISSANCE": g_dob, "CNSS": g_cnss, "IP": g_ip, "PLAQUE": g_plaque}

# Valeurs NON sensibles (faux amis) : ne produisent aucune annotation
NOISE = {"VILLE": lambda r: r.choice(VILLES)[0],
         "REF": lambda r: f"{r.choice(['CMD','FAC','DOS','PRJ'])}-{r.randint(2020, 2026)}-{r.randint(100, 9999)}",
         "MONTANT": lambda r: f"{r.randint(50, 25000)} {r.choice(['MAD','€','dirhams'])}",
         "DATE": lambda r: fmt_date(r, 2023, 2026),
         "ORG": lambda r: r.choice(ORGS)}

TEMPLATES = [
 "Bonjour, je m'appelle {NOM} et mon adresse e-mail est {EMAIL}. Vous pouvez aussi me joindre au {TELEPHONE}.",
 "Fiche client : {NOM}, né(e) le {DATE_NAISSANCE}, CIN {CIN}, domicilié(e) au {ADRESSE}.",
 "Veuillez virer {MONTANT} sur le compte IBAN {IBAN} au nom de {NOM} avant le {DATE}.",
 "Paiement par carte {CARTE_BANCAIRE} (expire {DATE}) pour la commande {REF}, livraison à {ADRESSE}.",
 "Le patient {NOM}, né le {DATE_NAISSANCE}, souffre de {MEDICAL} et suit un traitement par {MEDICAL}. Contact : {TELEPHONE}.",
 "Dossier médical n° {REF} – {NOM} – CNSS {CNSS} – diagnostic : {MEDICAL}.",
 "Passeport n° {PASSEPORT} délivré à {NOM}, résidant à {ADRESSE}.",
 "Peux-tu résumer le contrat de {NOM} ({EMAIL}, {TELEPHONE}) pour {ORG} ?",
 "Connexion suspecte depuis l'adresse IP {IP} pour le compte {EMAIL} le {DATE}.",
 "Le véhicule immatriculé {PLAQUE} appartient à {NOM}, CIN {CIN}.",
 "Quel est le solde du compte {IBAN} appartenant à {NOM} ?",
 "Madame {NOM}, merci de confirmer votre rendez-vous du {DATE} à {VILLE}. Un SMS sera envoyé au {TELEPHONE}.",
 "Ordonnance : {MEDICAL}, 2 fois par jour pendant 10 jours. Patient : {NOM}, CNSS {CNSS}.",
 "Candidature de {NOM} – {EMAIL} – {TELEPHONE} – adresse : {ADRESSE}. Poste visé : ingénieur chez {ORG}.",
 "Facture {REF} d'un montant de {MONTANT} établie pour {ORG}, à régler avant le {DATE}.",
 "Réunion avec {ORG} à {VILLE} le {DATE} pour discuter du projet {REF}.",
 "Mon numéro de carte est {CARTE_BANCAIRE}, pouvez-vous vérifier le paiement de {MONTANT} ?",
 "Attestation : je soussigné {NOM}, titulaire de la CIN {CIN} né le {DATE_NAISSANCE}, atteste résider au {ADRESSE}.",
 "Compte rendu de consultation – {NOM} ({DATE_NAISSANCE}) : {MEDICAL}. Allergie connue : {MEDICAL}.",
 "Écrire à {EMAIL} ou appeler le {TELEPHONE} pour toute réclamation concernant le dossier {REF}.",
 "RIB : {IBAN} – Titulaire : {NOM} – Banque : {ORG}",
 "Requête bloquée depuis {IP} (utilisateur {NOM}) à {VILLE}.",
 "Dr {NOM} a reçu le patient {NOM} le {DATE}. Diagnostic : {MEDICAL}.",
 "Pièce d'identité : {CIN}. Titulaire : {NOM}. Téléphone : {TELEPHONE}. E-mail : {EMAIL}.",
 "Le client {NOM} réside à {ADRESSE} et possède la carte {CARTE_BANCAIRE}, IBAN {IBAN}.",
 "Pouvez-vous expliquer ce qu'est le RGPD et pourquoi il est important ?",
 "Comment masquer le numéro {TELEPHONE} dans ce document ?",
 "Mon fils {NOM}, né le {DATE_NAISSANCE}, a été diagnostiqué {MEDICAL}. Mon e-mail : {EMAIL}.",
 "Livraison prévue le {DATE} chez {NOM}, {ADRESSE}. Joignable au {TELEPHONE}.",
 "Assurance auto : plaque {PLAQUE}, assuré {NOM}, passeport {PASSEPORT}, prime de {MONTANT}.",
]
# Gabarits JAMAIS vus à l'entraînement : test de généralisation (hors distribution)
TEMPLATES_OOD = [
 "nom={NOM}; mail={EMAIL}; tel={TELEPHONE}; ville={VILLE}",
 "slt c moi {NOM}, mon num c {TELEPHONE} stp rappelle moi",
 "ID: {CIN}\nPASS: {PASSEPORT}\nIBAN: {IBAN}\nCARTE: {CARTE_BANCAIRE}",
 "Résultat d'analyse pour {NOM} : {MEDICAL} confirmé. Prochain contrôle à {VILLE} le {DATE}.",
 "Patient => {NOM} | Né le {DATE_NAISSANCE} | Adresse => {ADRESSE} | Dossier {CNSS}",
 "Alerte sécurité : l'IP {IP} a tenté de se connecter avec {EMAIL}. Titulaire probable : {NOM}.",
 "Constat amiable : véhicule {PLAQUE}, conducteur {NOM}, né le {DATE_NAISSANCE}, tél. {TELEPHONE}.",
 "Merci de rembourser {MONTANT} sur {IBAN}. Cordialement, {NOM}",
 "Compte rendu de réunion du {DATE} avec {ORG} à {VILLE}.",
]

def make_value(label, r, sn, used):
    for _ in range(200):
        v = GEN[label](r, sn)
        if label in EXEMPT_UNIQUE or (label, v) not in used:
            used.add((label, v)); return v
    raise RuntimeError(f"Espace de valeurs épuisé pour {label}")

def render(template, r, sn, used):
    text, ents = "", []
    for part in re.split(r"(\{[A-Z_]+\})", template):
        m = re.fullmatch(r"\{([A-Z_]+)\}", part)
        if not m: text += part; continue
        key = m.group(1)
        if key in NOISE: text += NOISE[key](r); continue
        v = make_value(key, r, sn, used)
        ents.append({"start": len(text), "end": len(text) + len(v), "label": key, "text": v})
        text += v
    return {"text": text, "entities": ents}

def build_split(name, n, templates, sn, seed, used, seen):
    r, out, tries = random.Random(seed), [], 0
    while len(out) < n:
        tries += 1
        if tries > n * 30: raise RuntimeError(f"Pas assez de diversité pour {name}")
        ex = render(r.choice(templates), r, sn, used)
        if ex["text"] in seen: continue
        seen.add(ex["text"]); ex["id"] = f"{name}-{len(out):05d}"; out.append(ex)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--n-ood", type=int, default=300)
    a = ap.parse_args()
    sn = NOMS[:]; random.Random(0).shuffle(sn)
    i, j = int(len(sn) * .7), int(len(sn) * .85)
    rest = sn[j:]; k = (len(rest) + 1) // 2
    S_TRAIN, S_VAL, S_TEST, S_OOD = sn[:i], sn[i:j], rest[:k], rest[k:]
    used, seen = set(), set()
    plan = [("train", a.n_train, TEMPLATES, S_TRAIN, 1), ("val", a.n_val, TEMPLATES, S_VAL, 2),
            ("test", a.n_test, TEMPLATES, S_TEST, 3), ("test_ood", a.n_ood, TEMPLATES_OOD, S_OOD, 4)]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for name, n, tpl, s, seed in plan:
        data = build_split(name, n, tpl, s, seed, used, seen)
        with open(Path(a.out) / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for ex in data: f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"{name}: {len(data)} documents")

if __name__ == "__main__":
    main()
