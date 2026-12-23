"""CyberPrivacy AI : utilisez l'IA sans exposer vos données personnelles.

Lancer : streamlit run app.py
Le LLM ne reçoit jamais le texte original, uniquement le texte masqué et validé, avec l'accord de l'utilisateur.
"""

import json
import os
import time
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

from src.app_utils import (TYPE_LABELS, InputError, badges_html, build_report, check_text,
                           combine_with_rules, extract_text, find_manual_entities, highlight_html,
                           label_of, load_metrics, low_detection_warning, mask_question,
                           merge_entities, reidentify, report_csv, risk_level, select_entities,
                           sort_for_review, summarize, type_of_label)
from src.privacy.evaluation import compare_prompts
from src.privacy.llm_client import OllamaClient
from src.privacy.masking import mask_text
from src.privacy.pipeline import run_privacy_pipeline
from src.privacy.prompts import PROMPTS
from src.privacy.residual_filter import check_residuals, regex_detections

st.set_page_config(page_title="CyberPrivacy AI", page_icon="🛡️", layout="wide")
st.markdown("""<style>
.cp-banner{padding:.7rem 1rem;border-radius:8px;border-left:6px solid var(--c);background:var(--bg);margin-bottom:.6rem}
.cp-banner b{font-size:1.02rem}
.cp-steps{display:flex;gap:.5rem;margin:.2rem 0 .8rem 0;flex-wrap:wrap}
.cp-step{padding:.25rem .8rem;border-radius:999px;border:1px solid rgba(128,128,128,.4);opacity:.55;font-size:.9rem}
.cp-step.on{opacity:1;background:rgba(31,111,235,.18);border-color:#1F6FEB;font-weight:600}
.cp-step.done{opacity:.9;border-color:rgba(46,160,67,.8)}
.cp-doc{max-height:330px;overflow:auto;padding:.8rem;border:1px solid rgba(128,128,128,.35);border-radius:8px;line-height:1.6}
</style>""", unsafe_allow_html=True)

SAMPLES = {
    "Courrier de réclamation bancaire": "courrier_reclamation.txt",
    "Compte rendu médical": "compte_rendu_medical.txt",
    "Déclaration de sinistre automobile": "dossier_assurance.txt",
    "Note de service (sans donnée personnelle)": "note_de_service.txt",
}
SUGGESTED_QUESTIONS = ["Quelles coordonnées sont mentionnées ?", "Résume ce document en deux phrases.",
                       "Quelle est la capitale de la France ?"]
ALL_LABELS = list(TYPE_LABELS.values())


class RegexDetector:
    """Mode sans modèle : règles seulement (ne trouve ni les noms ni les adresses)."""
    def detect(self, text):
        return regex_detections(text)


@st.cache_resource(show_spinner="Chargement du modèle de détection…")
def load_detector(model_dir: str):
    from src.ner.predict import Detector  # import tardif : torch n'est chargé que si nécessaire
    return Detector(model_dir)


@st.cache_data(show_spinner=False)
def cached_metrics():
    return load_metrics("reports/metrics")


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'s' if n > 1 else ''}"


def is_local(endpoint: str) -> bool:
    try:
        parsed = urlparse(endpoint)
    except (TypeError, ValueError):
        return False
    return (
        parsed.scheme == "http"
        and parsed.hostname in ("localhost", "127.0.0.1")
        and parsed.username is None
        and parsed.password is None
    )


def reset_document():
    for key in ("text", "entities", "source_name", "final_entities", "validated_sig", "validated_box",
                "masked_text", "doc_map", "detected_initial", "pending", "risk", "prompt_rows"):
        st.session_state.pop(key, None)
    st.session_state.update(validated=False, chat=[], extra_map={}, n_residual=0, manual_count=0,
                            sends=0, blocked=0, timings={"llm_s": []})


ss = st.session_state
if "chat" not in ss:
    reset_document()

# ---------------------------------------------------------------- Barre latérale
with st.sidebar:
    st.markdown("## 🛡️ CyberPrivacy AI")
    st.caption("Utilisez l'IA sans exposer vos données personnelles.")
    st.info("🔒 Votre document reste sur votre poste. Seule la version masquée et validée peut être "
            "envoyée à l'IA, et seulement avec votre accord.")
    st.warning("Utilisez uniquement des documents fictifs ou autorisés.")
    st.button("Nouveau document", on_click=reset_document)
    with st.expander("⚙️ Paramètres avancés"):
        mode = st.radio("Détecteur", ["Modèle NER (recommandé)", "Règles seulement (démo)"])
        model_dir = st.text_input("Dossier du modèle", "models/distilcamembert")
        prompt_name = st.selectbox("Instruction donnée à l'IA", list(PROMPTS), index=1,
                                   help="A : courte. B : structurée, avec consignes anti-reconstruction.")
        endpoint = st.text_input("Adresse du service IA", os.getenv(
            "CYBERPRIVACY_OLLAMA_ENDPOINT", "http://localhost:11434/v1/chat/completions"))
        llm_model = st.text_input("Modèle Ollama", os.getenv("CYBERPRIVACY_OLLAMA_MODEL", "llama3.2:3b"))

detector, detector_error = None, None
if mode.startswith("Règles"):
    detector = RegexDetector()
elif not Path(model_dir).exists():
    detector_error = ("Le modèle de détection est introuvable. Téléchargez-le comme indiqué dans le README "
                      "ou utilisez « Règles seulement » dans les paramètres avancés.")
else:
    try:
        detector = load_detector(model_dir)
    except Exception:
        detector_error = "Le modèle de détection n'a pas pu être chargé (dossier invalide ou dépendances manquantes)."

# ---------------------------------------------------------------- En-tête
st.title("🛡️ CyberPrivacy AI")
st.markdown("**Utilisez l'IA sans exposer vos données personnelles.** "
            "Les données sont détectées et masquées sur votre poste, vous vérifiez, puis l'IA ne voit que la version masquée.")
banner_slot, steps_slot = st.empty(), st.empty()
if detector_error:
    st.error(detector_error)

tab1, tab2, tab3, tab4 = st.tabs(["① Déposer", "② Vérifier", "③ Interroger ou exporter", "📊 Évaluation (jury)"])

# ---------------------------------------------------------------- ① Déposer
with tab1:
    st.subheader("Déposez votre document")
    up = st.file_uploader("Fichier TXT ou PDF contenant du texte (2 Mo maximum)", type=["txt", "pdf"])
    pasted = st.text_area("… ou collez un texte", height=130)
    sample_label = st.selectbox("… ou essayez un dossier fictif", [""] + list(SAMPLES))
    if st.button("Analyser mon document", type="primary", disabled=detector is None):
        try:
            if up is not None:
                text, name = extract_text(up.name, up.getvalue()), up.name
            elif pasted.strip():
                text, name = check_text(pasted), "texte collé"
            elif sample_label:
                text, name = extract_text(SAMPLES[sample_label], (Path("samples") / SAMPLES[sample_label]).read_bytes()), sample_label
            else:
                raise InputError("Déposez un fichier, collez un texte ou choisissez un dossier fictif.")
            with st.spinner("Détection des données personnelles…"):
                t0 = time.perf_counter()
                found = [] if isinstance(detector, RegexDetector) else detector.detect(text)  # les règles s'ajoutent ensuite
                elapsed = time.perf_counter() - t0
            reset_document()
            ss.text, ss.source_name = text, name
            ss.entities = combine_with_rules(found, text)
            ss.detected_initial = list(ss.entities)
            ss.timings["detection_s"] = elapsed
            st.success(f"{plural(len(ss.entities), 'donnée')} détectée(s) dans « {name} ». Passez à l'étape ②.")
        except InputError as exc:
            st.error(str(exc))
        except Exception:
            st.error("L'analyse a échoué. Vérifiez le document et le modèle, puis réessayez.")

# ---------------------------------------------------------------- ② Vérifier
with tab2:
    if "text" not in ss:
        st.info("Déposez d'abord un document à l'étape ①.")
    else:
        ents = ss.entities
        level, reason = risk_level(ents)
        weak = sum(1 for e in ents if e.get("source") == "modèle" and e.get("score", 1) < 0.9)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Données détectées", len(ents))
        m2.metric("Types différents", len(summarize(ents)))
        m3.metric("Niveau de risque", level, help=reason)
        m4.metric("À relire en priorité", weak)
        if warn := low_detection_warning(ss.text, ents):
            st.warning(warn)

        selected = st.multiselect("Types de données à masquer", ALL_LABELS,
                                  default=[l for l in ALL_LABELS if l in {label_of(e["type"]) for e in ents}])
        df = pd.DataFrame({
            "Masquer": [True] * len(ents),
            "Donnée": [e["text"] for e in ents],
            "Type": [label_of(e["type"]) for e in ents],
            "Origine": [{"modèle": "Modèle", "règle": "Règle de sécurité", "manuel": "Ajoutée par vous"}[e["source"]] for e in ents],
            "Fiabilité": ["—" if e["source"] != "modèle" else ("À relire" if e.get("score", 1) < 0.9 else "Élevée") for e in ents],
        })
        edited = st.data_editor(
            df, hide_index=True, width="stretch", key=f"editor_{ss.source_name}_{len(ents)}",
            disabled=["Donnée", "Origine", "Fiabilité"],
            column_config={"Type": st.column_config.SelectboxColumn(options=ALL_LABELS, required=True)})
        st.caption("Triées des moins sûres aux plus sûres. Décochez un faux positif ou corrigez un type. "
                   "Les règles de sécurité (formats connus) masquent toujours leurs données. "
                   "La fiabilité vient d'une probabilité brute du modèle, pas d'une garantie.")

        with st.expander("➕ Une donnée a été oubliée ? Ajoutez-la"):
            c1, c2, c3 = st.columns([3, 2, 1])
            value = c1.text_input("Texte exact à masquer")
            kind = c2.selectbox("Type de donnée", ALL_LABELS)
            c3.write("")
            if c3.button("Ajouter"):
                extra = find_manual_entities(ss.text, value, type_of_label(kind))
                if extra:
                    ss.entities = merge_entities(ss.entities, extra)
                    ss.manual_count += len(extra)
                    ss.validated_box = False
                    st.rerun()
                else:
                    st.warning("Texte introuvable dans le document (2 caractères minimum).")

        keep = [(bool(r) and label_of(ents[i]["type"]) in selected) or ents[i]["source"] == "règle"
                for i, r in enumerate(edited["Masquer"])]
        chosen = select_entities(ents, keep, [type_of_label(l) for l in edited["Type"]])
        mask = mask_text(ss.text, chosen + [r for r in regex_detections(ss.text)
                                            if (r["start"], r["end"], r["text"]) not in {(e["start"], e["end"], e["text"]) for e in chosen}])
        check = check_residuals(mask.masked_text)
        ss.n_residual = len(check.residuals)
        ss.risk = level

        left, right = st.columns(2)
        left.markdown("**Votre document** (reste sur votre poste)")
        left.markdown(f'<div class="cp-doc">{highlight_html(ss.text, mask.accepted)}</div>', unsafe_allow_html=True)
        right.markdown("**Version envoyée à l'IA**")
        right.markdown(f'<div class="cp-doc">{badges_html(mask.masked_text)}</div>', unsafe_allow_html=True)

        if check.allowed:
            st.success("Contrôle de sécurité : aucun résidu reconnu dans la version masquée.")
        else:
            st.error("Résidu détecté (" + ", ".join(sorted({label_of(r.type) for r in check.residuals}))
                     + "). L'envoi et l'export sont bloqués : ajoutez la donnée à masquer.")
        st.caption("⚠️ Le masquage réduit le risque mais ne garantit pas l'anonymisation. "
                   "Relisez la version masquée : un nom ou une adresse oublié passerait le contrôle.")

        signature = tuple((e["start"], e["end"], e["type"]) for e in chosen)
        previous = ss.get("validated_sig")
        if previous is not None and previous != signature:
            ss.chat, ss.extra_map, ss.pending = [], {}, None  # la conversation ne correspond plus au masquage
        if (previous is not None and previous != signature) or not check.allowed:
            ss.validated_box = False
        if st.checkbox("J'ai relu la version masquée et je la valide", key="validated_box", disabled=not check.allowed):
            ss.validated, ss.validated_sig, ss.final_entities = True, signature, chosen
            ss.masked_text, ss.doc_map, ss.mask_total = mask.masked_text, dict(mask.token_to_value), len(mask.accepted)
            st.success("Validé. Passez à l'étape ③.")
        else:
            ss.validated, ss.validated_sig = False, None

# ---------------------------------------------------------------- ③ Interroger ou exporter
with tab3:
    if not ss.get("validated"):
        st.info("Validez d'abord la version masquée à l'étape ② : rien n'est envoyé ni exporté avant.")
    else:
        st.markdown("#### Exporter")
        report = build_report(
            document=ss.source_name, text_length=len(ss.text), detected=ss.detected_initial,
            kept=ss.final_entities, total_masked=ss.mask_total, manual_count=ss.manual_count,
            residuals=ss.n_residual, risk=ss.get("risk", "—"), prompt=prompt_name, mode=mode,
            sends=ss.sends, blocked=ss.blocked, timings=ss.timings)
        d1, d2, d3 = st.columns(3)
        d1.download_button("Texte masqué (.txt)", ss.masked_text.encode("utf-8"), "texte_masque.txt", "text/plain")
        d2.download_button("Rapport de masquage (.json)", json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"),
                           "rapport_masquage.json", "application/json")
        d3.download_button("Résumé par type (.csv)", report_csv(report).encode("utf-8"), "resume_masquage.csv", "text/csv")
        st.caption("Le rapport ne contient aucune valeur personnelle : uniquement des comptages.")

        st.markdown("#### Interroger l'IA sur la version masquée")
        mapping = {**ss.doc_map, **ss.extra_map}
        top1, top2 = st.columns([3, 1])
        show_real = top1.toggle("Afficher les valeurs réelles dans les réponses (affichage local uniquement)", value=True,
                                help="L'IA répond avec des balises. Les vraies valeurs sont remises ici, sur votre écran : l'IA ne les a jamais reçues.")
        if top2.button("Effacer la conversation"):
            ss.chat, ss.extra_map, ss.pending = [], {}, None
            st.rerun()

        for item in ss.chat:
            with st.chat_message("user"):
                st.write(item["question"])
            with st.chat_message("assistant"):
                if item["answer"]:
                    st.write(reidentify(item["answer"], mapping) if show_real else item["answer"])
                    st.caption(f"Réponse en {item['latency']:.1f} s")
                else:
                    st.warning(item["error"])
                with st.expander("Ce que l'IA a reçu"):
                    st.code(item["masked_question"], language=None)

        if ss.pop("clear_q", False):
            ss.q_input = ""
        st.caption("Exemples : " + " · ".join(SUGGESTED_QUESTIONS))
        question = st.text_area("Votre question", key="q_input", height=90, max_chars=1000)
        if st.button("Préparer l'envoi"):
            if not question.strip():
                st.warning("Saisissez une question.")
            else:
                try:
                    found_q = detector.detect(question) if detector else []
                    masked_q, new_map = mask_question(question, found_q, mapping)
                    ss.pending = {"question": question, "masked_question": masked_q, "map": new_map}
                except Exception:
                    ss.pending = None
                    st.error("La question n'a pas pu être vérifiée : rien n'a été envoyé.")

        pending = ss.get("pending")
        if pending:
            with st.container(border=True):
                st.markdown("##### 🔍 Ce que l'IA va recevoir")
                st.caption("Vos données originales restent sur votre poste. Seuls ces éléments sont envoyés.")
                with st.expander("Instruction donnée à l'IA"):
                    st.write(PROMPTS[prompt_name])
                st.markdown("**Document masqué**")
                st.markdown(f'<div class="cp-doc">{badges_html(ss.masked_text)}</div>', unsafe_allow_html=True)
                st.markdown("**Question masquée**")
                st.markdown(f'<div class="cp-doc" style="max-height:120px">{badges_html(pending["masked_question"])}</div>', unsafe_allow_html=True)
                b1, b2 = st.columns(2)
                send, cancel = b1.button("Envoyer à l'IA", type="primary"), b2.button("Annuler")
            if cancel:
                ss.pending = None
                st.rerun()
            if send:
                if not llm_model:
                    st.error("Aucun modèle IA configuré (paramètres avancés).")
                elif not is_local(endpoint):
                    st.error("Adresse Ollama non autorisée : utilisez localhost ou 127.0.0.1.")
                else:
                    client = OllamaClient(endpoint=endpoint, model=llm_model)
                    with st.spinner("L'IA analyse la version masquée…"):
                        t0 = time.perf_counter()
                        try:
                            result = run_privacy_pipeline(ss.text, pending["masked_question"], ss.final_entities,
                                                          question_entities=[], llm=client, prompt=prompt_name)
                            error = None if result.answer else (
                                "Envoi bloqué par le garde-fou : une donnée sensible risque d'apparaître dans le contenu sortant. "
                                "Revenez à l'étape ②." if not result.allowed else " ".join(result.errors) or "Aucune réponse.")
                            answer = result.answer
                        except Exception:
                            answer, error, result = None, "Erreur inattendue : rien n'a été envoyé.", None
                        latency = time.perf_counter() - t0
                    if answer:
                        ss.sends += 1
                        ss.timings["llm_s"].append(latency)
                    elif result is not None and not result.allowed:
                        ss.blocked += 1
                    ss.extra_map = {k: v for k, v in pending["map"].items() if k not in ss.doc_map}
                    ss.chat.append({"question": pending["question"], "masked_question": pending["masked_question"],
                                    "answer": answer, "error": error, "latency": latency})
                    ss.pending, ss.clear_q = None, True
                    st.rerun()

# ---------------------------------------------------------------- Évaluation (jury)
with tab4:
    st.caption("Cet onglet présente les résultats scientifiques du projet. Il n'est pas nécessaire pour utiliser l'outil.")
    metrics = cached_metrics()
    if metrics is None:
        st.info("Dossier `reports/metrics` introuvable : lancez l'application depuis la racine du projet.")
    else:
        split_names = {"test": "Test (même distribution)", "test_ood": "Hors distribution"}
        st.markdown("#### 1. Comparaison des deux modèles")
        comp = pd.DataFrame(metrics["comparison"])
        if not comp.empty:
            comp = comp.rename(columns={"modèle": "Modèle", "split": "Jeu", "P": "Précision", "R": "Rappel"})
            comp["Jeu"] = comp["Jeu"].map(split_names).fillna(comp["Jeu"])
            for col in ("Précision", "Rappel", "F1"):
                comp[col] = comp[col].astype(float)
            st.dataframe(comp, hide_index=True, width="stretch")
            st.bar_chart(comp.pivot(index="Jeu", columns="Modèle", values="F1"), stack=False)
        st.info("Même jeu de données, mêmes réglages d'entraînement (4 époques, taux 5e-5, graine 42) : seule l'architecture change.")

        st.markdown("#### 2. Détail par type de donnée")
        s1, s2 = st.columns(2)
        model_pick = s1.selectbox("Modèle", list(metrics["models"]))
        split_pick = s2.selectbox("Jeu", list(split_names), format_func=split_names.get)
        block = metrics["models"][model_pick][split_pick]
        rep = pd.DataFrame(block["report"])
        if not rep.empty:
            rep = rep.rename(columns={"precision": "Précision", "recall": "Rappel", "f1-score": "F1", "support": "Effectif"})
            for col in ("Précision", "Rappel", "F1", "Effectif"):
                rep[col] = rep[col].astype(float)
            rep["entité"] = rep["entité"].map(lambda k: label_of(k))
            st.dataframe(rep, hide_index=True, width="stretch")
            only = rep[~rep["entité"].str.contains("avg", na=False)]
            st.bar_chart(only.set_index("entité")["F1"])
        if block["confusion"]:
            st.image(block["confusion"], caption="Matrice de confusion")

        st.markdown("#### 3. Données restées visibles après masquage (résidus)")
        cols = st.columns(2)
        for col, split in zip(cols, split_names):
            res = metrics["models"].get("distilcamembert", {}).get(split, {}).get("residual")
            if res:
                col.metric(split_names[split], f"{res['residual_rate_percent']} %",
                           help=f"{res['residual']} résidu(s) sur {res['total_annotated']} données annotées")
        st.warning("Ces taux portent sur des données synthétiques. Les règles de contrôle ont été écrites d'après "
                   "les formats de ce jeu de données : un taux de 0 % ne prouve pas la même performance sur de vrais documents. "
                   "Sur les gabarits jamais vus (hors distribution), le modèle seul est nettement moins bon : les règles sont un filet de sécurité indispensable.")

        st.markdown("#### 4. Performances de cette session")
        tm = ss.timings
        p1, p2 = st.columns(2)
        p1.metric("Détection du dernier document", f"{tm['detection_s']:.2f} s" if "detection_s" in tm else "—")
        p2.metric("Réponse moyenne de l'IA", f"{sum(tm['llm_s']) / len(tm['llm_s']):.1f} s" if tm["llm_s"] else "—")

        st.markdown("#### 5. Comparaison des instructions A et B")
        if metrics["prompts"]:
            st.caption("Essai préliminaire de la personne 2 (2 exemples), non concluant à lui seul.")
            st.dataframe(pd.DataFrame(metrics["prompts"])[["sample", "prompt", "preserved_tokens", "tokens_in_document"]],
                         hide_index=True, width="stretch")
        with st.expander("Lancer la comparaison sur mon document validé"):
            if not ss.get("validated"):
                st.info("Validez d'abord un document à l'étape ②.")
            else:
                qs_raw = st.text_area("Questions (une par ligne, 5 maximum)", "\n".join(SUGGESTED_QUESTIONS), height=100)
                ok = st.checkbox("J'autorise l'envoi du document masqué et de ces questions masquées à l'IA (2 appels par question).")
                if st.button("Lancer la comparaison", disabled=not ok):
                    if not llm_model:
                        st.error("Configurez le modèle Ollama dans les paramètres avancés.")
                    elif not is_local(endpoint):
                        st.error("Adresse Ollama non autorisée : utilisez localhost ou 127.0.0.1.")
                    else:
                        try:
                            mp = {**ss.doc_map, **ss.extra_map}
                            samples = []
                            for i, q in enumerate([x.strip() for x in qs_raw.splitlines() if x.strip()][:5], 1):
                                mq, mp = mask_question(q, detector.detect(q) if detector else [], mp)
                                if not check_residuals(mq).allowed:
                                    raise ValueError("résidu")
                                samples.append({"id": f"Q{i}", "document": ss.masked_text, "question": mq})
                            client = OllamaClient(endpoint=endpoint, model=llm_model)
                            with st.spinner("Comparaison en cours…"):
                                rows = compare_prompts(samples, client)
                            ss.prompt_rows = [{"Question": r["sample"], "Instruction": r["prompt"], "Réponse": r["answer"],
                                               "Balises conservées": f"{r['preserved_tokens']}/{r['tokens_in_document']}",
                                               "Pertinence (0 à 2)": None} for r in rows]
                        except Exception:
                            st.error("La comparaison a échoué (service IA indisponible ou question non conforme). Rien de sensible n'est affiché.")
                if ss.get("prompt_rows"):
                    rated = st.data_editor(pd.DataFrame(ss.prompt_rows), hide_index=True, width="stretch", key="prompt_editor",
                                           disabled=["Question", "Instruction", "Réponse", "Balises conservées"],
                                           column_config={"Pertinence (0 à 2)": st.column_config.NumberColumn(min_value=0, max_value=2, step=1)})
                    if rated["Pertinence (0 à 2)"].notna().any():
                        st.write("Pertinence moyenne (évaluation manuelle) :")
                        st.dataframe(rated.groupby("Instruction")["Pertinence (0 à 2)"].mean().round(2).to_frame("Moyenne"), width="stretch")
                    st.download_button("Télécharger la comparaison (.csv)", rated.to_csv(index=False).encode("utf-8"),
                                       "comparaison_prompts.csv", "text/csv")

# ---------------------------------------------------------------- Garde-fou et étapes (mis à jour en fin de script)
has_doc, validated = "text" in ss, bool(ss.get("validated"))
if not has_doc:
    color, bg, title, detail = "#8b949e", "rgba(139,148,158,.12)", "En attente d'un document", "Rien n'a été analysé, rien n'a été envoyé."
elif ss.n_residual:
    color, bg, title, detail = "#f85149", "rgba(248,81,73,.14)", "Résidu détecté : envoi bloqué", "Complétez le masquage à l'étape ②."
elif not validated:
    color, bg, title, detail = "#d29922", "rgba(210,153,34,.14)", "À vérifier avant tout envoi", "Rien n'est envoyé sans votre validation."
else:
    color, bg, title, detail = "#2ea043", "rgba(46,160,67,.14)", "Prêt : version masquée validée", "L'IA ne verra jamais votre texte original."
stats = (f"{plural(len(ss.entities), 'donnée')} détectée(s) · {plural(ss.n_residual, 'résidu')} · "
         f"{plural(ss.sends, 'envoi')} à l'IA" + (f" · {plural(ss.blocked, 'blocage')}" if ss.blocked else "")) if has_doc else ""
banner_slot.markdown(f'<div class="cp-banner" style="--c:{color};--bg:{bg}"><b>🛡️ Garde-fou : {title}</b><br>{detail}'
                     f'{"<br>" + stats if stats else ""}</div>', unsafe_allow_html=True)
step = 3 if validated else (2 if has_doc else 1)
pills = "".join(f'<span class="cp-step {"on" if i == step else "done" if i < step else ""}">{"✓ " if i < step else ""}{n}</span>'
                for i, n in enumerate(["① Déposer", "② Vérifier", "③ Interroger ou exporter"], 1))
steps_slot.markdown(f'<div class="cp-steps">{pills}</div>', unsafe_allow_html=True)
