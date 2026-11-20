"""Researcher dashboard. Implements FR1 to FR6."""
import io

import pandas as pd
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Descriptors

from validators import validate_smiles, validate_fasta
from naming import parse_compound_lines, parse_fasta_name, describe_target
from predict import (predict_pairs, load_model, affinity_available,
                     regimes_available, target_info)
from dta_model import load_dta_model

st.set_page_config(page_title="AI Drug Discovery System",
                   layout="wide", page_icon="🧬")

st.markdown("""
<style>
  .block-container { padding-top: 2.2rem; max-width: 1400px; }
  .hero {
      background: linear-gradient(120deg, #1e3a5f 0%, #2d5a87 55%, #3d7ea6 100%);
      border-radius: 14px; padding: 1.6rem 1.9rem; margin-bottom: 1.6rem;
      box-shadow: 0 2px 14px rgba(30,58,95,.22);
  }
  .hero h1 { color:#fff; font-size:1.85rem; font-weight:650;
             letter-spacing:-.02em; margin:0 0 .3rem 0; padding:0; }
  .hero p { color:rgba(255,255,255,.80); margin:0; font-size:.95rem; }
  .chips { margin-top:.9rem; }
  .chip { display:inline-block; padding:.22rem .7rem; border-radius:999px;
          font-size:.76rem; font-weight:600; letter-spacing:.02em;
          margin-right:.45rem; border:1px solid rgba(255,255,255,.28);
          color:#fff; background:rgba(255,255,255,.14); }
  .chip.off { background:rgba(255,120,120,.22);
              border-color:rgba(255,150,150,.45); }
  .sect { font-size:1.15rem; font-weight:650; letter-spacing:-.01em;
          margin:1.9rem 0 .5rem 0; padding-bottom:.45rem;
          border-bottom:2px solid rgba(128,128,128,.18); }
  .sect span { opacity:.45; font-weight:500; margin-right:.5rem; }
  [data-testid="stMetricValue"] { font-size:1.6rem; font-weight:650; }
  [data-testid="stMetricLabel"] { opacity:.65; font-size:.8rem; }
  [data-testid="stMetric"] { background:rgba(128,128,128,.07);
      border-radius:10px; padding:.85rem 1rem;
      border:1px solid rgba(128,128,128,.14); }
  .note { font-size:.83rem; opacity:.72; line-height:1.55; margin-top:.4rem; }
  .rtag { font-weight:650; font-size:.95rem; margin-top:.6rem; }
  .mnote { font-size:.74rem; opacity:.62; line-height:1.4;
           margin:.35rem .2rem 0 .2rem; }
  .summary { background:rgba(128,128,128,.07);
             border-left:3px solid rgba(61,126,166,.55);
             border-radius:6px; padding:.85rem 1.1rem; margin:.9rem 0 1.1rem 0;
             font-size:.9rem; line-height:1.65; }
  .subject { font-size:.9rem; opacity:.8; margin:-.2rem 0 .9rem 0; }
</style>
""", unsafe_allow_html=True)

REGIME_TITLE = {'warm': 'Known pair', 'cold_drug': 'New compound',
                'cold_protein': 'New target',
                'cold_both': 'New compound and target'}

# A one-line plain-language gloss shown beneath every reported figure.
# Added after user testing, where participants could read the numbers but
# could not say what they meant.
METRIC_HELP = {
    "Compounds screened":
        "Valid compounds in this submission.",
    "Predicted binders":
        "Compounds flagged as interacting at the current threshold.",
    "Outside warm regime":
        "Compounds or targets the models did not see during training.",
    "Threshold applied":
        "Probability at or above which a pair is called a binder.",
    "Precision":
        "Of the pairs flagged as binding, the share that truly bind. "
        "Higher means fewer wasted experiments.",
    "Recall":
        "Of the pairs that truly bind, the share the system finds. "
        "Higher means fewer missed candidates.",
    "F1 score":
        "One number balancing precision and recall.",
    "PR-AUC":
        "Ranking quality for the rare binding class, across all thresholds. "
        "Chance level equals the share of true binders, about 0.08 here.",
    "ROC-AUC":
        "Ranking quality across both classes. 0.5 is chance, 1.0 is perfect.",
    "MSE":
        "Mean squared error of the predicted affinity. Lower is better; "
        "predicting the dataset average scores 0.82.",
    "RMSE":
        "Typical size of the error, in pKd units.",
    "MAE":
        "Average size of the error, in pKd units.",
    "Agreement":
        "Whether the interaction and affinity models reach the same verdict "
        "on this pair. They read different features, so where they part "
        "company is where both are least reliable.",
    "Concordance index":
        "Chance that any two compounds are placed in the correct order. "
        "0.5 is a coin flip, 1.0 is perfect.",
}


def metric_tile(column, label, value):
    """A metric with its meaning stated beneath it."""
    gloss = METRIC_HELP.get(label, "")
    column.metric(label, value, help=gloss or None)
    if gloss:
        column.markdown(f"<div class='mnote'>{gloss}</div>",
                        unsafe_allow_html=True)


def describe_results(results, ctx, threshold):
    """Narrate the ranked table in prose, for a reader who skips tables."""
    target = (ctx.get('target_name')
              or (ctx['target_names'][0] if ctx.get('target_names') else None)
              or "the submitted target")
    n = len(results)
    flagged = [r for r in results if r['interaction']]
    sentences = []

    opening = (f"{n} compound{'s' if n != 1 else ''} "
               f"{'were' if n != 1 else 'was'} screened against "
               f"<b>{target}</b>. At a threshold of {threshold:.1f} the "
               f"system predicts {len(flagged) or 'none'} of them to bind")
    top = results[0]
    if top.get('predicted_pkd') is not None:
        opening += (f", and ranks <b>{top['name']}</b> highest at a predicted "
                    f"pKd of {top['predicted_pkd']:.2f} with an interaction "
                    f"probability of {top['probability']:.3f}")
    else:
        opening += (f", and ranks <b>{top['name']}</b> highest with an "
                    f"interaction probability of {top['probability']:.3f}")
    sentences.append(opening + ".")

    if n > 1:
        weakest = results[-1]
        sentences.append(
            f"{weakest['name']} is placed last and is not predicted to "
            f"interact.")

    counts = ctx.get('regime_counts', {})
    if len(counts) == 1:
        only = next(iter(counts))
        sentences.append(
            f"Every pair falls into the {REGIME_TITLE.get(only, only).lower()} "
            f"category, so one set of performance figures applies to the "
            f"whole submission.")
    elif counts:
        described = "; ".join(
            f"{v} in {REGIME_TITLE.get(k, k).lower()}" for k, v in counts.items())
        sentences.append(
            f"The submission spans more than one evaluation category "
            f"({described}), so the evidence below is reported separately "
            f"for each.")

    flagged_only = [r['name'] for r in results
                    if r['agreement'] == 'Interaction only']
    affinity_only = [r['name'] for r in results
                     if r['agreement'] == 'Affinity only']
    if flagged_only or affinity_only:
        clauses = []
        if flagged_only:
            clauses.append(
                f"{', '.join(flagged_only)} "
                f"{'is' if len(flagged_only) == 1 else 'are'} flagged by the "
                f"interaction model but placed below the binding threshold by "
                f"the affinity model")
        if affinity_only:
            clauses.append(
                f"{', '.join(affinity_only)} "
                f"{'is' if len(affinity_only) == 1 else 'are'} placed above "
                f"the binding threshold by the affinity model but not flagged "
                f"by the interaction model")
        sentences.append(
            "The two models do not agree on every compound: "
            + "; ".join(clauses) +
            ". Compounds near that boundary are where both are least "
            "reliable, so the Agreement column records where they part "
            "company rather than resolving it.")

    unscored = [r for r in results if r.get('predicted_pkd') is None]
    if unscored:
        sentences.append(
            f"{len(unscored)} compound(s) received no affinity estimate "
            f"because they are longer than the affinity model can read.")

    return " ".join(sentences)

dta_ok = affinity_available()
reg_ok = regimes_available()
st.markdown(f"""
<div class="hero">
  <h1>AI Drug Discovery System</h1>
  <p>Drug–target interaction and binding affinity prediction</p>
  <div class="chips">
    <span class="chip">Interaction · XGBoost</span>
    <span class="chip{'' if dta_ok else ' off'}">
      Affinity · CNN{'' if dta_ok else ' — not loaded'}</span>
    <span class="chip{'' if reg_ok else ' off'}">
      {'Three evaluation regimes' if reg_ok else 'Warm split only'}</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("#### Submit screening job")
    sequence_raw = st.text_area(
        "Target protein (FASTA or raw sequence)", height=150,
        placeholder=">ABL1 Tyrosine-protein kinase\nPFWKILNPLLERGTYYYFMGQQPGK...",
        help="A FASTA header line is used as the target's display name.")
    compounds_raw = st.text_area(
        "Candidate compounds — one per line", height=160,
        placeholder="imatinib, Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1N...\n"
                    "dasatinib, Cc1nc(Nc2ncc(C(=O)Nc3c(C)cccc3Cl)s2)cc(N...")
    st.caption("Write `name, SMILES` to label a compound. A line holding "
               "only a SMILES string is numbered instead.")
    uploaded = st.file_uploader("Or upload a compound file",
                                type=['csv', 'smi', 'txt'])
    st.divider()
    threshold = st.slider(
        "Interaction threshold", 0.1, 0.9, 0.3, 0.1,
        help="Probability at or above which a pair is classified as "
             "interacting. The right value depends on the regime — see the "
             "performance section.")
    sort_by = st.selectbox(
        "Rank results by", ["affinity", "probability"],
        format_func=lambda s: {"affinity": "Predicted affinity (pKd)",
                               "probability": "Interaction probability"}[s])
    show_smiles = st.toggle("Show SMILES column", value=True,
                            help="Turn off for a compact table of names only.")
    run = st.button("Run prediction", type="primary", use_container_width=True)

if uploaded is not None:
    compounds_raw = ((compounds_raw or "") + "\n"
                     + uploaded.getvalue().decode('utf-8',
                                                  errors='replace')).strip()
submitted = parse_compound_lines(compounds_raw or "")

# ----------------------------------------------------------------- FR1 + FR2
if run:
    if not sequence_raw.strip():
        st.error("No target protein entered.")
        st.stop()
    if not submitted:
        st.error("No candidate compounds entered.")
        st.stop()

    seq_ok, sequence, seq_msg = validate_fasta(sequence_raw)
    if not seq_ok:
        st.error(f"Target protein rejected — {seq_msg}")
        st.stop()

    header_name = parse_fasta_name(sequence_raw)
    known, names_in_data = target_info(sequence)
    description = describe_target(header_name, known, names_in_data)

    if known:
        extra = (f"  ·  {len(names_in_data)} labelled variants share this "
                 f"sequence" if len(names_in_data) > 1 else "")
        st.success(f"Target accepted — {seq_msg}  ·  {description}{extra}")
    else:
        st.info(f"Target accepted — {seq_msg}  ·  {description}, "
                f"so cold-target figures apply.")

    with st.status("Validating compounds...", expanded=False) as status:
        valid, invalid, name_of = [], [], {}
        for display_name, raw_smiles, labelled in submitted:
            ok, canonical, msg = validate_smiles(raw_smiles)
            if ok:
                valid.append(canonical)
                name_of[canonical] = display_name
            else:
                invalid.append((display_name, raw_smiles, msg, labelled))
        status.update(label=f"{len(valid)} of {len(submitted)} compounds "
                            f"validated", state="complete")

    if invalid:
        with st.expander(f"⚠  {len(invalid)} compound(s) rejected by input "
                         f"validation", expanded=True):
            for display_name, raw_smiles, msg, labelled in invalid:
                label = f"**{display_name}** — " if labelled else ""
                st.warning(f"{label}`{raw_smiles[:60]}` — {msg}")

    if not valid:
        st.error("No valid compounds to process.")
        st.stop()

    with st.spinner(f"Predicting {len(valid)} drug–target pairs..."):
        results, skipped, ctx = predict_pairs(valid, sequence,
                                              threshold=threshold,
                                              sort_by=sort_by,
                                              names=name_of,
                                              target_name=header_name)

    st.session_state.update(results=results, context=ctx, threshold=threshold,
                            skipped=skipped)

# ------------------------------------------------------------- FR4 + display
if 'results' in st.session_state:
    results = st.session_state['results']
    ctx = st.session_state['context']
    shown = st.session_state['threshold']
    skipped = st.session_state.get('skipped', [])
    has_pkd = any(r['predicted_pkd'] is not None for r in results)

    st.markdown('<div class="sect"><span>2</span>Ranked results</div>',
                unsafe_allow_html=True)

    subject = ctx.get('target_name')
    if not subject and ctx.get('target_names'):
        subject = ctx['target_names'][0]
    if subject:
        st.markdown(
            f"<div class='subject'>{len(results)} compound"
            f"{'s' if len(results) != 1 else ''} screened against "
            f"<b>{subject}</b> · {ctx['sequence_length']} residues</div>",
            unsafe_allow_html=True)

    n_binders = sum(1 for r in results if r['interaction'])
    n_outside = sum(1 for r in results if r['regime'] != 'warm')
    c1, c2, c3, c4 = st.columns(4)
    metric_tile(c1, "Compounds screened", len(results))
    metric_tile(c2, "Predicted binders", n_binders)
    metric_tile(c3, "Outside warm regime", n_outside)
    metric_tile(c4, "Threshold applied", f"{shown:.1f}")

    st.markdown(f"<div class='summary'>{describe_results(results, ctx, shown)}"
                f"</div>", unsafe_allow_html=True)

    def mw(smi):
        m = Chem.MolFromSmiles(smi)
        return round(Descriptors.MolWt(m), 1) if m else None

    df = pd.DataFrame([{
        "Rank": r['rank'],
        "Compound": r['name'],
        "SMILES": r['smiles'],
        "MW": mw(r['smiles']),
        "Interaction": "● Binds" if r['interaction'] else "○ No",
        "Probability": r['probability'],
        "Predicted pKd": r['predicted_pkd'],
        "Agreement": r['agreement'],
        "Regime": r['regime_label'],
    } for r in results])

    cfg = {
        "Rank": st.column_config.NumberColumn(width="small"),
        "Compound": st.column_config.TextColumn(
            width="medium",
            help="The name this compound was submitted under."),
        "SMILES": st.column_config.TextColumn(
            width="medium",
            help="Canonical SMILES. Click a cell for the full string."),
        "MW": st.column_config.NumberColumn("MW (g/mol)", width="small",
                                            format="%.1f"),
        "Interaction": st.column_config.TextColumn(width="small"),
        "Probability": st.column_config.ProgressColumn(
            "Interaction probability", min_value=0.0, max_value=1.0,
            format="%.4f", width="medium"),
        "Agreement": st.column_config.TextColumn(
            width="small",
            help="Whether the interaction and affinity models reach the same "
                 "verdict. They read different features, so a disagreement "
                 "marks a compound near the decision boundary."),
        "Regime": st.column_config.TextColumn(
            width="small",
            help="Which evaluation regime this row falls in, and therefore "
                 "which measured performance applies to it."),
    }
    if has_pkd:
        cfg["Predicted pKd"] = st.column_config.ProgressColumn(
            "Predicted pKd", min_value=4.5, max_value=11.0,
            format="%.2f", width="medium")
    else:
        df = df.drop(columns=["Predicted pKd"])
    if not show_smiles:
        df = df.drop(columns=["SMILES"])
        cfg.pop("SMILES")

    st.dataframe(df, use_container_width=True, hide_index=True,
                 column_config=cfg)

    export = pd.DataFrame([{
        "rank": r['rank'],
        "compound_name": r['name'],
        "smiles": r['smiles'],
        "target_name": ctx.get('target_name') or "",
        "target_names_in_training": "; ".join(ctx.get('target_names') or []),
        "interaction": int(r['interaction']),
        "interaction_probability": r['probability'],
        "predicted_pkd": r['predicted_pkd'],
        "model_agreement": r['agreement'],
        "regime": r['regime'],
        "compound_in_training": int(r['in_training_set']),
        "target_in_training": int(r['target_known']),
        "threshold_applied": shown,
    } for r in results])
    buf = io.StringIO()
    export.to_csv(buf, index=False)
    st.download_button("⬇  Export ranked results (CSV)", buf.getvalue(),
                       file_name="screening_results.csv", mime="text/csv")

    if skipped:
        st.warning(f"{len(skipped)} compound(s) could not be featurised.")
    if not has_pkd:
        st.info("Affinity model not loaded — predicted pKd unavailable.")

    # ------------------------------------------- FR6 applicable evidence
    st.markdown('<div class="sect"><span>3</span>Evidence applicable to this '
                'submission</div>', unsafe_allow_html=True)

    have_regime_metrics = bool(ctx['metrics']) and any(
        v is not None for v in ctx['metrics'].values())

    if not have_regime_metrics:
        _, meta, _ = load_model()
        th = meta['thresholds'].get(f"{round(shown, 1):.1f}")
        if th:
            a, b, c, d = st.columns(4)
            metric_tile(a, "Precision", f"{th['precision']:.3f}")
            metric_tile(b, "Recall", f"{th['recall']:.3f}")
            metric_tile(c, "F1 score", f"{th['f1']:.3f}")
            metric_tile(d, "PR-AUC", f"{meta['pr_auc']:.3f}")
            st.markdown("<div class='note'>Warm-split figures only — this "
                        "model's metadata predates regime evaluation.</div>",
                        unsafe_allow_html=True)
    else:
        for g in ctx['regimes_present']:
            mm = ctx['metrics'].get(g)
            n = ctx['regime_counts'][g]
            rec = ctx['recommended'].get(g)
            members = [r['name'] for r in results if r['regime'] == g]
            listed = ", ".join(members[:5])
            if len(members) > 5:
                listed += f" and {len(members) - 5} more"
            st.markdown(
                f"<div class='rtag'>{REGIME_TITLE.get(g, g)} — {n} compound"
                f"{'s' if n != 1 else ''}</div>"
                f"<div class='note'>{listed}</div>", unsafe_allow_html=True)
            if not mm:
                st.info("No measured metrics for this regime.")
                continue
            a, b, c, d = st.columns(4)
            metric_tile(a, "Precision", f"{mm['precision']:.3f}")
            metric_tile(b, "Recall", f"{mm['recall']:.3f}")
            metric_tile(c, "F1 score", f"{mm['f1']:.3f}")
            metric_tile(d, "PR-AUC", f"{mm['pr_auc']:.3f}")
            msg = (f"At threshold {mm['threshold']}, flags {mm['flagged']} of "
                   f"{mm['n_test']} held-out pairs and misses {mm['missed']} "
                   f"of {mm['n_test_binders']} true binders. "
                   f"ROC-AUC {mm['roc_auc']:.3f}. {mm['note']}")
            if mm['borrowed']:
                msg += (f" No separate evaluation exists for this "
                        f"combination, so figures are taken from the "
                        f"<code>{mm['metrics_from']}</code> regime.")
            st.markdown(f"<div class='note'>{msg}</div>",
                        unsafe_allow_html=True)
            if rec and abs(rec[0] - shown) > 1e-6:
                st.warning(
                    f"The current threshold of {shown:.1f} was chosen on "
                    f"warm-split data. For this regime **{rec[0]:.1f}** "
                    f"maximises F1, reaching {rec[1]:.3f}. Score "
                    f"distributions shift when a submission leaves the "
                    f"training distribution, so the balance point moves "
                    f"with them.")
            st.write("")

# --------------------------------------------------- full evaluation matrix
st.markdown('<div class="sect"><span>4</span>Model evaluation</div>',
            unsafe_allow_html=True)

_, meta, _ = load_model()
regimes = meta.get('regimes')

st.markdown("**Interaction model** — XGBoost classifier")
if regimes:
    st.markdown(
        "<div class='summary'>The table below reports the same model measured "
        "three ways. The first row withholds random pairs, so both the "
        "compound and the target are familiar. The second withholds whole "
        "targets and the third withholds whole compounds, so the model is "
        "tested on something it has never seen. Reading down the table, both "
        "figures fall, and at a fixed threshold the larger loss is in recall: "
        "against a compound it has never seen the model misses most of the "
        "true binders unless the threshold is lowered, which is what the "
        "recommendation beside a cold result advises.</div>",
        unsafe_allow_html=True)
    key = f"{round(threshold, 1):.1f}"
    rows = []
    for g, title in [('warm', 'Warm — known pair'),
                     ('cold_protein', 'Cold-protein — unseen target'),
                     ('cold_drug', 'Cold-drug — unseen compound')]:
        blk = regimes.get(g)
        if not blk:
            continue
        th = blk['thresholds'].get(key, {})
        rows.append({
            "Regime": title,
            "ROC-AUC": blk['roc_auc'],
            "PR-AUC": blk['pr_auc'],
            f"Precision @{key}": th.get('precision'),
            f"Recall @{key}": th.get('recall'),
            "Held-out": str(blk.get('held_out_entities') or "—"),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True,
                 hide_index=True)
    st.markdown(
        "<div class='note'>All three models share identical features and "
        "hyperparameters and differ only in how the data was partitioned, so "
        "the figures are directly comparable. The deployed model is the warm "
        "one; the cold rows describe how it is expected to behave on "
        "submissions outside its training distribution. Precision and recall "
        "are reported in place of accuracy, which is misleading at a class "
        f"imbalance of {meta.get('imbalance_ratio', 0):.1f} to 1.</div>",
        unsafe_allow_html=True)
else:
    th = meta['thresholds'].get(f"{round(threshold, 1):.1f}")
    if th:
        a, b, c, d = st.columns(4)
        metric_tile(a, "Precision", f"{th['precision']:.3f}")
        metric_tile(b, "Recall", f"{th['recall']:.3f}")
        metric_tile(c, "F1 score", f"{th['f1']:.3f}")
        metric_tile(d, "PR-AUC", f"{meta['pr_auc']:.3f}")

st.write("")
st.markdown("**Affinity model** — convolutional neural network")
if dta_ok:
    _, dta_meta = load_dta_model()
    dm, bl = dta_meta['metrics'], dta_meta.get('baseline', {})
    a, b, c, d = st.columns(4)
    metric_tile(a, "MSE", f"{dm['mse']:.3f}")
    metric_tile(b, "RMSE", f"{dm['rmse']:.3f}")
    metric_tile(c, "MAE", f"{dm['mae']:.3f}")
    metric_tile(d, "Concordance index", f"{dm['ci']:.3f}")

    strat = dta_meta.get('stratified')
    if strat:
        band_rows = []
        for k_, lbl in [("censored", "At detection limit (pKd = 5.0)"),
                        ("middle", "Weak to moderate (5 < pKd < 7)"),
                        ("binders", "Binders (pKd ≥ 7)")]:
            s = strat.get(k_)
            if s:
                band_rows.append({"Affinity band": lbl, "Pairs": s['n'],
                                  "Model MSE": round(s['mse'], 4),
                                  "Baseline MSE": round(s['baseline_mse'], 4)})
        if band_rows:
            st.markdown("<div class='note'>Error by affinity band. Aggregate "
                        "error is dominated by pairs at the assay detection "
                        "limit, which form the majority of the dataset.</div>",
                        unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(band_rows), use_container_width=True,
                         hide_index=True)

    conf = dta_meta.get('affinity_confusion')
    if conf:
        st.markdown(
            f"<div class='note'>Of {conf['n_true_binders']} true binders in "
            f"the held-out set, {conf['false_negatives_at_7']} are predicted "
            f"below pKd 7.0. A constant baseline predicting the training mean "
            f"of {bl.get('value', 0):.2f} achieves MSE {bl.get('mse', 0):.3f} "
            f"and a concordance index of 0.500.</div>",
            unsafe_allow_html=True)
else:
    st.info("Not loaded.")