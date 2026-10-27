"""Researcher dashboard. Implements FR1 to FR6."""
import io

import pandas as pd
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Descriptors

from validators import validate_smiles, validate_fasta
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
</style>
""", unsafe_allow_html=True)

REGIME_TITLE = {'warm': 'Known pair', 'cold_drug': 'New compound',
                'cold_protein': 'New target',
                'cold_both': 'New compound and target'}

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
        placeholder=">ABL1\nPFWKILNPLLERGTYYYFMGQQPGK...")
    compounds_raw = st.text_area(
        "Candidate compounds — one SMILES per line", height=150,
        placeholder="CC1=C(C(=CC=C1)Cl)NC(=O)C2=CN=C(S2)...")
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
    run = st.button("Run prediction", type="primary", use_container_width=True)

if uploaded is not None:
    compounds_raw = ((compounds_raw or "") + "\n"
                     + uploaded.getvalue().decode('utf-8',
                                                  errors='replace')).strip()
compound_lines = [ln.strip() for ln in (compounds_raw or "").splitlines()
                  if ln.strip()]

# ----------------------------------------------------------------- FR1 + FR2
if run:
    if not sequence_raw.strip():
        st.error("No target protein entered.")
        st.stop()
    if not compound_lines:
        st.error("No candidate compounds entered.")
        st.stop()

    seq_ok, sequence, seq_msg = validate_fasta(sequence_raw)
    if not seq_ok:
        st.error(f"Target protein rejected — {seq_msg}")
        st.stop()

    known, names = target_info(sequence)
    if known:
        extra = (f"  ·  {len(names)} labelled variants share this sequence"
                 if len(names) > 1 else "")
        st.success(f"Target accepted — {seq_msg}  ·  recognised as "
                   f"**{', '.join(names[:4])}**"
                   f"{'…' if len(names) > 4 else ''}{extra}")
    else:
        st.info(f"Target accepted — {seq_msg}  ·  this target is **not in the "
                f"training data**, so cold-target figures apply.")

    with st.status("Validating compounds...", expanded=False) as status:
        valid, invalid = [], []
        for line in compound_lines:
            ok, canonical, msg = validate_smiles(line)
            if ok:
                valid.append(canonical)
            else:
                invalid.append((line, msg))
        status.update(label=f"{len(valid)} of {len(compound_lines)} compounds "
                            f"validated", state="complete")

    if invalid:
        with st.expander(f"⚠  {len(invalid)} compound(s) rejected by input "
                         f"validation", expanded=True):
            for raw, msg in invalid:
                st.warning(f"`{raw[:60]}` — {msg}")

    if not valid:
        st.error("No valid compounds to process.")
        st.stop()

    with st.spinner(f"Predicting {len(valid)} drug–target pairs..."):
        results, skipped, ctx = predict_pairs(valid, sequence,
                                              threshold=threshold,
                                              sort_by=sort_by)

    st.session_state.update(results=results, context=ctx, threshold=threshold)

# ------------------------------------------------------------- FR4 + display
if 'results' in st.session_state:
    results = st.session_state['results']
    ctx = st.session_state['context']
    shown = st.session_state['threshold']
    has_pkd = any(r['predicted_pkd'] is not None for r in results)

    st.markdown('<div class="sect"><span>2</span>Ranked results</div>',
                unsafe_allow_html=True)

    n_binders = sum(1 for r in results if r['interaction'])
    n_outside = sum(1 for r in results if r['regime'] != 'warm')
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Compounds screened", len(results))
    c2.metric("Predicted binders", n_binders)
    c3.metric("Outside warm regime", n_outside)
    c4.metric("Threshold applied", f"{shown:.1f}")

    def mw(smi):
        m = Chem.MolFromSmiles(smi)
        return round(Descriptors.MolWt(m), 1) if m else None

    df = pd.DataFrame([{
        "Rank": r['rank'],
        "Compound (SMILES)": r['smiles'],
        "MW": mw(r['smiles']),
        "Interaction": "● Binds" if r['interaction'] else "○ No",
        "Probability": r['probability'],
        "Predicted pKd": r['predicted_pkd'],
        "Regime": r['regime_label'],
    } for r in results])

    cfg = {
        "Rank": st.column_config.NumberColumn(width="small"),
        "Compound (SMILES)": st.column_config.TextColumn(
            width="large",
            help="Canonical SMILES. Click a cell for the full string."),
        "MW": st.column_config.NumberColumn("MW (g/mol)", width="small",
                                            format="%.1f"),
        "Interaction": st.column_config.TextColumn(width="small"),
        "Probability": st.column_config.ProgressColumn(
            "Interaction probability", min_value=0.0, max_value=1.0,
            format="%.4f", width="medium"),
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

    st.dataframe(df, use_container_width=True, hide_index=True,
                 column_config=cfg)

    export = pd.DataFrame([{
        "rank": r['rank'], "smiles": r['smiles'],
        "interaction": int(r['interaction']),
        "interaction_probability": r['probability'],
        "predicted_pkd": r['predicted_pkd'],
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
            a.metric("Precision", f"{th['precision']:.3f}")
            b.metric("Recall", f"{th['recall']:.3f}")
            c.metric("F1 score", f"{th['f1']:.3f}")
            d.metric("PR-AUC", f"{meta['pr_auc']:.3f}")
            st.markdown("<div class='note'>Warm-split figures only — this "
                        "model's metadata predates regime evaluation.</div>",
                        unsafe_allow_html=True)
    else:
        for g in ctx['regimes_present']:
            mm = ctx['metrics'].get(g)
            n = ctx['regime_counts'][g]
            rec = ctx['recommended'].get(g)
            st.markdown(
                f"<div class='rtag'>{REGIME_TITLE.get(g, g)} — {n} compound"
                f"{'s' if n != 1 else ''}</div>", unsafe_allow_html=True)
            if not mm:
                st.info("No measured metrics for this regime.")
                continue
            a, b, c, d = st.columns(4)
            a.metric("Precision", f"{mm['precision']:.3f}")
            b.metric("Recall", f"{mm['recall']:.3f}")
            c.metric("F1 score", f"{mm['f1']:.3f}")
            d.metric("PR-AUC", f"{mm['pr_auc']:.3f}")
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
            "Held-out": blk.get('held_out_entities') or "—",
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
        a.metric("Precision", f"{th['precision']:.3f}")
        b.metric("Recall", f"{th['recall']:.3f}")
        c.metric("F1 score", f"{th['f1']:.3f}")
        d.metric("PR-AUC", f"{meta['pr_auc']:.3f}")

st.write("")
st.markdown("**Affinity model** — convolutional neural network")
if dta_ok:
    _, dta_meta = load_dta_model()
    dm, bl = dta_meta['metrics'], dta_meta.get('baseline', {})
    a, b, c, d = st.columns(4)
    a.metric("MSE", f"{dm['mse']:.3f}")
    b.metric("RMSE", f"{dm['rmse']:.3f}")
    c.metric("MAE", f"{dm['mae']:.3f}")
    d.metric("Concordance index", f"{dm['ci']:.3f}")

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