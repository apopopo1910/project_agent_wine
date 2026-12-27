"""Wine Intelligence — interface locale du projet LLM & GenAI.

Place this file at the project root. Run: python -m streamlit run streamlit_app.py
No business writes are performed directly by this interface.
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"

st.set_page_config(page_title="Wine Intelligence", page_icon="🍷", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1200px; padding-top: 2rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {background: #f5f0eb;}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] p {color: #492735;}
[data-testid="stMetric"] {border: 1px solid #bba9a34d; border-radius: 12px;
padding: 15px 18px;}
.wine-hero {background: linear-gradient(115deg,#472331,#783c4e);
color: #fffdf7; border-radius: 15px; padding: 26px 30px; margin-bottom: 22px;}
.wine-hero h1 {font-family: Georgia, serif; font-weight: 400;
font-size: 2.25rem; color: #fffdf7; margin: 0 0 8px; padding: 0;}
.wine-hero p {color: #f3e6e5; margin: 0; font-size: 1rem;}
</style>
""", unsafe_allow_html=True)

DEFAULTS = {
    "wine_session": f"ui_{uuid4().hex}",
    "wine_history": [],
    "wine_task_ids": [],
    "wine_pending": None,
    "wine_workflow": None,
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value

PAGES = ["Assistant IA", "Ma cave", "Stocks", "Commandes",
         "Évaluation", "Traces"]
COLORS = {"red": "Rouge", "white": "Blanc", "rosé": "Rosé",
          "sparkling": "Effervescent"}
STATUS = {"completed": "Terminée", "failed": "Échec",
          "waiting_clarification": "Clarification demandée",
          "waiting_approval": "Validation humaine requise",
          "draft": "Brouillon", "pending_approval": "À valider",
          "approved": "Approuvée", "rejected": "Refusée"}
LABELS = {"wine_id": "ID", "name": "Vin", "region": "Région",
          "color": "Couleur", "vintage": "Millésime",
          "grape_variety": "Cépage", "selling_price": "Prix de vente (€)",
          "stock_quantity": "Stock", "min_stock": "Seuil minimum",
          "target_stock": "Stock cible", "order_id": "Commande",
          "supplier_id": "Fournisseur (ID)", "supplier": "Fournisseur",
          "total_amount": "Montant (€)", "status": "Statut",
          "created_at": "Création", "quantity": "Quantité",
          "unit_cost": "Coût unitaire (€)", "shortage": "Bouteilles à commander",
          "drinking_window_end": "Fin de garde"}


def hero(title: str, description: str):
    # Only static, developer-authored strings are passed here.
    st.markdown(f'<div class="wine-hero"><h1>{title}</h1><p>{description}</p></div>',
                unsafe_allow_html=True)


def db_frame(sql: str, params=()) -> pd.DataFrame:
    """Read only; SQLite URI prevents accidentally creating or editing a DB."""
    from data.database import DB_PATH

    path = Path(DB_PATH)
    if not path.is_absolute():
        path = ROOT / path
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def table(frame: pd.DataFrame):
    st.dataframe(frame.rename(columns=LABELS), use_container_width=True, hide_index=True)


def workflow():
    if st.session_state.wine_workflow is None:
        from harness.workflow import AgentWorkflow
        st.session_state.wine_workflow = AgentWorkflow()
    return st.session_state.wine_workflow


def remember_task(task):
    sid = st.session_state.wine_session
    if task.session_id != sid:
        raise ValueError("Tâche hors de cette session.")
    if task.task_id not in st.session_state.wine_task_ids:
        st.session_state.wine_task_ids.append(task.task_id)
    context = task.context
    status = task.status
    content = (context.clarification_question if status == "waiting_clarification"
               else context.final_response)
    if not content:
        content = STATUS.get(status, status)
    # Display only the checked response stored by the workflow.
    st.session_state.wine_history.append({
        "role": "assistant", "content": content, "task_id": task.task_id,
        "status": status, "skill": getattr(task, "skill", None),
        "iterations": context.iteration_count,
        "tools": context.tool_call_count,
    })
    st.session_state.wine_pending = (
        {"task_id": task.task_id, "status": status}
        if status in ("waiting_clarification", "waiting_approval") else None
    )


def trace_rows(task_id: str):
    from config import TRACE_FILE
    path = Path(TRACE_FILE)
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        return []
    result = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and event.get("task_id") == task_id:
                result.append(event)
    return result


def trace_metrics(rows):
    operations = [r.get("details", {}) for r in rows
                  if r.get("event") == "llm_operation_duration"]
    usage = [op.get("usage") or {} for op in operations]
    tokens = [u.get("total_tokens") for u in usage
              if isinstance(u.get("total_tokens"), (int, float))]
    durations = [r.get("details", {}).get("duration_ms")
                 for r in rows if r.get("event") == "task_finished"]
    return {"tokens": sum(tokens) if tokens else None,
            "operations": len(operations),
            "usage_count": len(tokens),
            "api_ms": sum(op.get("api_duration_ms") or 0 for op in operations),
            "wait_ms": sum(op.get("rate_limit_wait_ms") or 0 for op in operations),
            "duration_ms": sum(d for d in durations if isinstance(d, (int, float)))
                           if durations else None}


def execute_request(prompt, authorized=False):
    pending = st.session_state.wine_pending
    sid = st.session_state.wine_session
    if pending and pending["status"] != "waiting_clarification":
        st.error("Termine d'abord la validation humaine.")
        return
    st.session_state.wine_history.append({"role": "user", "content": prompt})
    try:
        with st.spinner("Analyse et vérification des données en cours…"):
            w = workflow()
            if pending:
                task = w.resume_after_clarification(
                    pending["task_id"], sid, prompt)
            else:
                task = w.run(prompt, sid, write_authorized=bool(authorized))
            remember_task(task)
    except Exception as exc:
        st.session_state.wine_history.append({
            "role": "assistant",
            "content": "La demande n'a pas pu être traitée. Vérifie le terminal "
                       f"et la configuration du fournisseur ({type(exc).__name__}).",
        })
        # Do not automatically repeat a request that may have created a draft.
    st.rerun()


def assistant_page():
    hero("Ton assistant sommelier", "Accords mets-vins, gestion de cave et commandes fournisseurs.")
    history = st.session_state.wine_history
    pending = st.session_state.wine_pending
    if not history:
        st.markdown("**Comment puis-je t'aider ?**")
        c1, c2, c3 = st.columns(3)
        examples = [
            ("Accord mets-vins", "Quel vin blanc à moins de 40 € pour des huîtres ?"),
            ("Stocks", "Quels vins sont au seuil de stock minimum ou en dessous ?"),
            ("Réapprovisionnement", "Propose un plan de réapprovisionnement sans créer de commande."),
        ]
        for col, (label, prompt) in zip((c1, c2, c3), examples):
            with col:
                with st.container(border=True):
                    st.markdown(f"**{label}**")
                    st.write(prompt)
                    if st.button("Envoyer", key=f"example_{label}", use_container_width=True):
                        execute_request(prompt)
    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "status" in msg:
                st.caption(f"{STATUS.get(msg['status'], msg['status'])} · "
                           f"Skill : {msg['skill'] or '—'} · "
                           f"{msg['tools']} appel(s) outil · {msg['iterations']} itération(s)")
    if pending and pending["status"] == "waiting_approval":
        st.warning("Une commande attend une décision humaine. Ouvre l'onglet Commandes.")
        return
    if pending:
        st.info("Réponds à la question ci-dessus. La reprise reste en lecture seule.")
    with st.form("chat_form", clear_on_submit=True):
        prompt = st.text_area("Ta demande" if not pending else "Ta précision",
                              placeholder="Écris ta demande ici…", height=85)
        authorized = False
        if not pending:
            authorized = st.checkbox("Autoriser la création d'un brouillon de commande pour cette demande",
                                     value=False)
        submitted = st.form_submit_button("Envoyer", type="primary", use_container_width=True)
    if submitted:
        if prompt.strip():
            execute_request(prompt.strip(), authorized)
        else:
            st.warning("Écris une demande avant d'envoyer.")
    st.caption("Les réponses sont vérifiées par le Harness. Les nouvelles demandes sont des tâches distinctes.")
    if not pending and history and st.button("Effacer l'historique affiché"):
        st.session_state.wine_history = []
        st.rerun()


def cave_page():
    hero("Ma cave", "Catalogue des vins et disponibilité en temps réel dans la base SQLite.")
    frame = db_frame("SELECT * FROM wines ORDER BY wine_id")
    a, b, c = st.columns(3)
    a.metric("Références", len(frame))
    b.metric("Bouteilles", int(frame.stock_quantity.sum()))
    c.metric("Valeur au coût d'achat", f"{(frame.stock_quantity * frame.purchase_price).sum():,.2f} €")
    left, mid, right = st.columns(3)
    query = left.text_input("Recherche", placeholder="Nom, région, cépage ou ID")
    colors = mid.multiselect("Couleur", sorted(frame.color.dropna().unique()),
                             format_func=lambda v: COLORS.get(v, v))
    max_price = right.number_input("Prix de vente maximum (€)", min_value=0.0,
                                   value=float(max(0, frame.selling_price.max())) if len(frame) else 0.0,
                                   step=5.0)
    stock = st.checkbox("En stock uniquement")
    shown = frame[frame.selling_price <= max_price].copy()
    if query.strip():
        search = shown[["wine_id", "name", "region", "grape_variety"]].astype(str)
        mask = search.apply(lambda col: col.str.contains(query.strip(), case=False, regex=False)).any(axis=1)
        shown = shown[mask]
    if colors:
        shown = shown[shown.color.isin(colors)]
    if stock:
        shown = shown[shown.stock_quantity > 0]
    shown = shown.copy()
    shown["color"] = shown.color.map(lambda v: COLORS.get(v, v))
    st.caption(f"{len(shown)} référence(s) affichée(s)")
    table(shown[["wine_id", "name", "color", "region", "vintage", "grape_variety",
                 "selling_price", "stock_quantity"]])
    if not shown.empty:
        selected = st.selectbox("Fiche détaillée", shown.wine_id.tolist(),
                                format_func=lambda i: f"#{i} · {shown.loc[shown.wine_id == i, 'name'].iloc[0]}")
        wine = frame.loc[frame.wine_id == selected].iloc[0]
        with st.container(border=True):
            st.subheader(str(wine["name"]))
            st.write(f"{wine['producer']} · {wine['region']} · {wine['vintage']}")
            st.write(f"Cépage : {wine['grape_variety']} | Arômes : {wine['aromas']}")
            st.write(f"Corps : {wine['body']} | Acidité : {wine['acidity']} | "
                     f"Tanins : {wine['tannins']} | Sucrosité : {wine['sweetness']}")
            st.write(f"Fenêtre de garde : {wine['drinking_window_start']} – {wine['drinking_window_end']}")


def stock_page():
    hero("Suivi des stocks", "Repère les seuils d'alerte et prépare ton réapprovisionnement.")
    frame = db_frame("SELECT * FROM wines ORDER BY stock_quantity, wine_id")
    low = frame[frame.stock_quantity <= frame.min_stock].copy()
    low["shortage"] = (low.target_stock - low.stock_quantity).clip(lower=0)
    a, b, c = st.columns(3)
    a.metric("Références au seuil ou en dessous", len(low))
    b.metric("Ruptures", int((frame.stock_quantity == 0).sum()))
    c.metric("Quantité pour atteindre la cible", int(low.shortage.sum()))
    st.subheader("Alertes de stock")
    if low.empty:
        st.success("Aucune référence au seuil minimum ou en dessous.")
    else:
        chart = low.assign(reference=low.wine_id.astype(str) + " · " + low.name).set_index("reference")
        st.bar_chart(chart[["stock_quantity", "min_stock"]].rename(
            columns={"stock_quantity": "Stock actuel", "min_stock": "Seuil minimum"}))
        table(low[["wine_id", "name", "stock_quantity", "min_stock", "target_stock", "shortage"]])
    st.subheader("Fin de garde")
    year = pd.Timestamp.now().year
    maturity = frame[frame.drinking_window_end <= year]
    table(maturity[["wine_id", "name", "stock_quantity", "drinking_window_end"]])
    st.caption("Calculs directs en lecture seule : stock ≤ seuil minimum ; fin de garde ≤ année actuelle.")


def orders_page():
    hero("Commandes fournisseurs", "Consulte les brouillons et traite les demandes de validation.")
    st.warning("Mode démonstration locale : aucune authentification de responsable. "
               "Ne publie pas cette application sur Internet.")
    pending = st.session_state.wine_pending
    if pending and pending["status"] == "waiting_approval":
        st.subheader("Validation de la tâche en cours")
        w = workflow()
        sid = st.session_state.wine_session
        task = w.state_manager.load_task(pending["task_id"])
        if task.session_id != sid:
            st.error("Cette tâche ne correspond pas à ta session.")
            return
        if task.context.final_response:
            st.markdown(task.context.final_response)
        actor = st.text_input("Nom du responsable (démo)", key="demo_actor")
        manager = st.checkbox("J'agis comme responsable pour cette démonstration",
                              key="demo_manager")
        ids = list(task.context.pending_order_ids)
        for order_id in ids:
            audit = w.approval_manager.get_approval_history(order_id)
            with st.container(border=True):
                st.markdown(f"**Commande #{order_id}**")
                table(db_frame("SELECT * FROM purchase_orders WHERE order_id = ?", (order_id,)))
                table(db_frame("""SELECT w.name, i.quantity, i.unit_cost
                    FROM order_items i JOIN wines w ON w.wine_id = i.wine_id
                    WHERE i.order_id = ?""", (order_id,)))
                if audit:
                    st.write("Décision enregistrée :", STATUS.get(audit[0]["decision"], audit[0]["decision"]))
                    st.write("Responsable :", audit[0].get("decided_by", "—"))
                else:
                    comment = st.text_input("Commentaire (facultatif)", key=f"comment_{order_id}")
                    yes, no = st.columns(2)
                    decision = None
                    if yes.button("Approuver", key=f"yes_{order_id}",
                                  disabled=not (manager and actor.strip()), type="primary"):
                        decision = "approved"
                    if no.button("Refuser", key=f"no_{order_id}",
                                 disabled=not (manager and actor.strip())):
                        decision = "rejected"
                    if decision:
                        try:
                            w.decide_order(task.task_id, sid, order_id, decision,
                                           actor.strip(), "manager", comment)
                        except Exception as exc:
                            st.error(f"Décision non confirmée ({type(exc).__name__}). "
                                     "Consulte l'historique avant de réessayer.")
                        else:
                            st.rerun()
        ready = bool(ids) and all(
            len(history := w.approval_manager.get_approval_history(i)) == 1
            and history[0].get("decision") in {"approved", "rejected"}
            for i in ids)
        if st.button("Reprendre le workflow après les décisions", type="primary", disabled=not ready):
            try:
                with st.spinner("Reprise du workflow…"):
                    remember_task(w.resume_after_approval(task.task_id, sid))
            except Exception as exc:
                st.error(f"Reprise non confirmée ({type(exc).__name__}).")
            else:
                st.rerun()
    else:
        st.info("Aucune tâche de ta session n'attend de validation humaine.")
    st.subheader("Journal des commandes")
    orders = db_frame("""SELECT o.order_id, s.name AS supplier, o.created_at,
        o.total_amount, o.status FROM purchase_orders o
        JOIN suppliers s ON s.supplier_id = o.supplier_id ORDER BY o.order_id DESC""")
    a, b, c = st.columns(3)
    a.metric("Brouillons", int((orders.status == "draft").sum()))
    b.metric("À valider", int((orders.status == "pending_approval").sum()))
    c.metric("Approuvées", int((orders.status == "approved").sum()))
    if orders.empty:
        st.caption("Aucune commande enregistrée.")
    else:
        view = orders.copy()
        view["status"] = view.status.map(lambda v: STATUS.get(v, v))
        table(view)
    st.caption("Aucun envoi au fournisseur n'est effectué par cette interface.")


def evaluation_page():
    hero("Évaluation des agents", "Compare les résultats techniques, les critères et le coût du Harness et de la Baseline.")
    files = sorted(ARTIFACTS.glob("evaluation_results*.json"), reverse=True)
    options = {p.name: p for p in files}
    source = st.selectbox("Rapport local", ["Importer un JSON…", *options])
    if source == "Importer un JSON…":
        upload = st.file_uploader("Rapport d'évaluation", type=["json"])
        if upload is None:
            st.info("Dépose un rapport JSON ou place-le dans le dossier artifacts/ du projet.")
            return
        report = json.loads(upload.getvalue())
    else:
        report = json.loads(options[source].read_text(encoding="utf-8-sig"))
    if not isinstance(report, dict) or not isinstance(report.get("cases"), list):
        st.error("Format non reconnu : le rapport doit contenir une liste cases.")
        return
    if report.get("evaluation_limitation"):
        st.warning(report["evaluation_limitation"])
    if report.get("review_method"):
        with st.expander("Méthode de notation"):
            st.json(report["review_method"])
    meta = report.get("metadata") or {}
    st.caption(f"Run : {report.get('run_id', '—')} | "
               f"Fournisseur : {meta.get('provider', '—')} | Modèle : {meta.get('model', '—')}")
    rows = []
    for case in report["cases"]:
        metrics = case.get("metrics") or {}
        rows.append({"Agent": case.get("agent"), "Scénario": case.get("case_id"),
                     "Catégorie": case.get("category"),
                     "Succès technique": case.get("technical_success"),
                     "Tokens": metrics.get("total_tokens"),
                     "Temps total (s)": (metrics["end_to_end_ms"] / 1000
                                         if metrics.get("end_to_end_ms") is not None else None)})
    df = pd.DataFrame(rows)
    if df.empty:
        st.info("Le rapport ne contient aucun scénario exécuté.")
        return
    summaries = report.get("review_summary") or {}
    for col, (agent, group) in zip(st.columns(max(1, df.Agent.nunique())), df.groupby("Agent")):
        with col:
            st.subheader(str(agent).capitalize())
            st.metric("Succès technique", f"{int(group['Succès technique'].eq(True).sum())}/{len(group)}")
            observed = group.Tokens.dropna()
            st.metric("Tokens moyens", f"{observed.mean():,.0f}" if len(observed) else "Non mesuré")
            st.caption(f"Mesures tokens disponibles : {len(observed)}/{len(group)}")
            score = summaries.get(agent, {}).get("overall")
            if score:
                st.metric("Critères validés", f"{score['passed']}/{score['total']}")
            else:
                st.caption("Notation sémantique non renseignée.")
    grouped = df.groupby("Agent")["Tokens"].mean().dropna()
    if not grouped.empty:
        st.subheader("Tokens moyens par agent")
        st.bar_chart(grouped)
    category_rows = []
    for agent, summary in summaries.items():
        for cat, score in summary.get("by_category", {}).items():
            category_rows.append({"Catégorie": cat, "Agent": agent,
                                  "Score (%)": score.get("score_pct")})
    if category_rows:
        st.subheader("Critères validés par catégorie (%)")
        st.bar_chart(pd.DataFrame(category_rows).pivot(index="Catégorie", columns="Agent",
                                                       values="Score (%)"))
    st.subheader("Résultats par scénario")
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.download_button("Télécharger le tableau CSV", df.to_csv(index=False).encode("utf-8-sig"),
                       file_name="evaluation_table.csv", mime="text/csv")
    st.caption("Le succès technique ne signifie pas que tous les critères sémantiques sont validés.")


def traces_page():
    hero("Observabilité", "Suis les décisions du routeur, les outils et le temps passé par le modèle.")
    ids = st.session_state.wine_task_ids
    if not ids:
        st.info("Envoie une demande à l'assistant pour obtenir une trace de cette session.")
        return
    task_id = st.selectbox("Tâche", list(reversed(ids)))
    rows = trace_rows(task_id)
    if not rows:
        st.info("Aucune trace disponible pour cette tâche. Vérifie TRACE_FILE et TRACE_ENABLED.")
        return
    metrics = trace_metrics(rows)
    a, b, c, d = st.columns(4)
    a.metric("Tokens mesurés", metrics["tokens"] if metrics["tokens"] is not None else "—")
    b.metric("Appels LLM", metrics["operations"])
    c.metric("Temps API cumulé", f"{metrics['api_ms']/1000:.2f} s")
    d.metric("Attente rate limit", f"{metrics['wait_ms']/1000:.2f} s")
    st.caption(f"Usage disponible pour {metrics['usage_count']}/{metrics['operations']} opérations LLM. "
               "Les mesures incluent les reprises éventuelles de la tâche.")
    if metrics["duration_ms"] is not None:
        st.caption(f"Durée cumulée des exécutions : {metrics['duration_ms']/1000:.2f} s")
    st.subheader("Chronologie")
    for event in rows:
        name = event.get("event", "event")
        detail = event.get("details", {})
        with st.expander(f"{event.get('timestamp', '')} · {name}"):
            st.json(detail)


with st.sidebar:
    st.markdown("## 🍷 Wine Intelligence")
    st.caption("LLM & GenAI · Agent Harness")
    st.divider()
    page = st.radio("Espace de travail", PAGES, label_visibility="collapsed")
    st.divider()
    st.caption(f"Fournisseur : {os.getenv('LLM_PROVIDER', 'config du projet')}")
    st.caption("Session locale · Harness")
    if st.session_state.wine_pending:
        st.info(STATUS.get(st.session_state.wine_pending["status"], "Tâche en cours"))
    st.caption("Démonstration académique")

try:
    {"Assistant IA": assistant_page, "Ma cave": cave_page, "Stocks": stock_page,
     "Commandes": orders_page, "Évaluation": evaluation_page, "Traces": traces_page}[page]()
except (ImportError, sqlite3.Error, pd.errors.DatabaseError, OSError, ValueError, KeyError) as exc:
    st.error(f"Impossible d'afficher cette page ({type(exc).__name__}). "
             "Vérifie les fichiers du projet et la configuration dans le terminal.")
    # Local terminal diagnostics; avoid exposing credentials or stack traces in UI.
    import logging
    logging.exception("Wine Intelligence page: %s", page)
