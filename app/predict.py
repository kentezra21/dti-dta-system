"""FR2 interaction prediction, FR3 affinity prediction, FR4 ranking,
FR6 evaluation-regime detection.

Every submitted pair falls into one of four regimes depending on whether
its compound and its target were present in the training data. The model
is the same in all four; what differs is the evidence available about how
it behaves, so each row is reported against the metrics measured for its
own regime rather than against warm-split figures throughout.
"""
import json
import os

import numpy as np
from xgboost import XGBClassifier

from features import build_pair_matrix
from dta_model import predict_affinity, load_dta_model

MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')

_dti = None
_meta = None
_training = None
_proteins = None

REGIME_LABEL = {
    'warm': 'Known pair',
    'cold_drug': 'New compound',
    'cold_protein': 'New target',
    'cold_both': 'New compound and target',
}

# cold_both has no measurement of its own; it is reported against the
# weaker of the two regimes it combines.
METRIC_SOURCE = {
    'warm': 'warm',
    'cold_drug': 'cold_drug',
    'cold_protein': 'cold_protein',
    'cold_both': 'cold_drug',
}

# The two models answer the same question by different routes: the
# interaction model classifies, the affinity model regresses and is read
# against the same chemical threshold used to label the training data.
# Where they part company the user is told, rather than being left to
# notice it by comparing two columns.
BINDING_PKD = 7.0

AGREEMENT_NOTE = {
    'Both: binds': "Both models call this a binder.",
    'Both: no': "Neither model calls this a binder.",
    'Interaction only': "Flagged by the interaction model, but the affinity "
                        "model places it below the binding threshold.",
    'Affinity only': "The affinity model places it above the binding "
                     "threshold, but the interaction model does not flag it.",
    'Not assessed': "No affinity estimate, so the two cannot be compared.",
}


def agreement_label(flagged, predicted_pkd):
    """Where the interaction and affinity models stand on one pair."""
    if predicted_pkd is None:
        return 'Not assessed'
    affinity_binder = predicted_pkd >= BINDING_PKD
    if flagged and affinity_binder:
        return 'Both: binds'
    if not flagged and not affinity_binder:
        return 'Both: no'
    return 'Interaction only' if flagged else 'Affinity only'


REGIME_NOTE = {
    'warm': "Both the compound and the target appeared in training.",
    'cold_drug': "This compound was not in the training data. Reported "
                 "figures are those measured when compounds are held out "
                 "entirely.",
    'cold_protein': "This target was not in the training data. Reported "
                    "figures are those measured when targets are held out "
                    "entirely.",
    'cold_both': "Neither the compound nor the target was in the training "
                 "data. No regime was measured for this combination, so the "
                 "weaker of the two — held-out compounds — is reported.",
}


def _norm_seq(seq):
    return ''.join(seq.split()).upper()


def calibrate(probabilities, meta):
    """Map raw model scores to calibrated probabilities.

    The classifier is trained with the positive class weighted against an
    eleven to one imbalance, which inflates its raw scores: a raw 0.55
    did not mean a 55 per cent chance. Platt scaling, fitted on the
    validation fold at training time and stored as two parameters in the
    metadata, corrects that. The transformation is monotonic, so every
    ranking and every area under a curve is unchanged; what changes is
    that the number now means what a reader assumes it means.
    """
    block = (meta or {}).get('calibration')
    if not block or 'A' not in block or 'B' not in block:
        return probabilities
    p = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-6, 1 - 1e-6)
    z = block['A'] * np.log(p / (1.0 - p)) + block['B']
    return 1.0 / (1.0 + np.exp(-z))


def calibration_note():
    """One line on whether reported probabilities are calibrated."""
    _, meta, _ = load_model()
    block = meta.get('calibration')
    if not block:
        return None
    return (f"Probabilities are calibrated by {block.get('method', 'scaling')} "
            f"fitted on the validation fold, so a reported value is an "
            f"estimated likelihood rather than a ranking score.")


def load_model():
    """Load the XGBoost model, metadata, and the training compound set."""
    global _dti, _meta, _training
    if _dti is not None:
        return _dti, _meta, _training

    _dti = XGBClassifier()
    _dti.load_model(os.path.join(MODEL_DIR, 'dti_xgboost.json'))
    with open(os.path.join(MODEL_DIR, 'model_metadata.json')) as f:
        _meta = json.load(f)
    with open(os.path.join(MODEL_DIR, 'training_compounds.json')) as f:
        _training = set(json.load(f))
    return _dti, _meta, _training


def load_training_proteins():
    """Map of normalised training sequence -> list of target names.

    Accepts both the single-name and list-of-names file formats, so an
    older training_proteins.json still loads.
    """
    global _proteins
    if _proteins is not None:
        return _proteins
    path = os.path.join(MODEL_DIR, 'training_proteins.json')
    if not os.path.exists(path):
        _proteins = {}
        return _proteins
    with open(path) as f:
        raw = json.load(f)
    _proteins = {_norm_seq(seq): (names if isinstance(names, list) else [names])
                 for seq, names in raw.items()}
    return _proteins


def affinity_available():
    """True when the trained CNN is present, so the UI can degrade gracefully."""
    try:
        load_dta_model()
        return True
    except Exception:
        return False


def regimes_available():
    """True when the metadata carries per-regime metrics."""
    _, meta, _ = load_model()
    return bool(meta.get('regimes'))


def target_info(sequence):
    """Return (known, names) for a submitted protein sequence.

    Davis stores one sequence for several labelled variants, so a known
    sequence can carry more than one name.
    """
    names = load_training_proteins().get(_norm_seq(sequence))
    return (names is not None), (names or [])


def regime_metrics(regime, threshold):
    """Metrics applicable to a regime at a given threshold.

    Returns None when the metadata predates regime evaluation.
    """
    _, meta, _ = load_model()
    all_regimes = meta.get('regimes')
    if not all_regimes:
        return None
    source = METRIC_SOURCE.get(regime, 'warm')
    block = all_regimes.get(source)
    if not block:
        return None
    key = f"{round(float(threshold), 1):.1f}"
    th = block['thresholds'].get(key)
    if not th:
        return None
    return {
        'regime': regime,
        'metrics_from': source,
        'borrowed': source != regime,
        'threshold': key,
        'precision': th['precision'],
        'recall': th['recall'],
        'f1': th['f1'],
        'flagged': th['flagged'],
        'missed': th['missed'],
        'roc_auc': block['roc_auc'],
        'roc_auc_sd': block.get('roc_auc_sd'),
        'pr_auc': block['pr_auc'],
        'pr_auc_sd': block.get('pr_auc_sd'),
        'evaluation': block.get('evaluation'),
        'n_test': block['n_test'],
        'n_test_binders': block['n_test_binders'],
        'held_out_entities': block.get('held_out_entities'),
        'note': REGIME_NOTE.get(regime, ''),
    }


def recommended_threshold(regime):
    """Threshold maximising F1 for the regime, from the stored tables.

    The default of 0.3 was chosen on warm-split data. Score distributions
    shift when a submission leaves that distribution, so the operating
    point that balanced precision and recall there is not the one that
    balances them here.
    """
    _, meta, _ = load_model()
    all_regimes = meta.get('regimes')
    if not all_regimes:
        return None
    block = all_regimes.get(METRIC_SOURCE.get(regime, 'warm'))
    if not block:
        return None
    best = max(block['thresholds'].items(), key=lambda kv: kv[1]['f1'])
    return float(best[0]), best[1]['f1']


def predict_pairs(smiles_list, sequence, threshold=0.3, sort_by='affinity',
                  names=None, target_name=None):
    """Run FR2 and FR3 over every compound, rank them (FR4), and tag each
    row with its evaluation regime (FR6).

    ``names`` maps a canonical SMILES string to the display name the user
    submitted it under; compounds absent from the map fall back to their
    position in the submission. ``target_name`` is the display name of the
    protein, recovered from a FASTA header where one was supplied.

    Returns (results, skipped, context).
    """
    model, meta, training = load_model()
    names = names or {}

    X, kept = build_pair_matrix(smiles_list, sequence)
    if X.shape[1] != meta['features']['total']:
        raise ValueError(
            f"Feature mismatch: built {X.shape[1]}, model expects "
            f"{meta['features']['total']}. Check features.py.")

    probs = calibrate(model.predict_proba(X)[:, 1], meta)

    pkds = None
    if affinity_available():
        pkds = predict_affinity(kept, sequence)

    target_known, target_names = target_info(sequence)

    results = []
    for i, smi in enumerate(kept):
        drug_known = smi in training
        if drug_known and target_known:
            regime = 'warm'
        elif drug_known and not target_known:
            regime = 'cold_protein'
        elif not drug_known and target_known:
            regime = 'cold_drug'
        else:
            regime = 'cold_both'

        pkd = (float(pkds[i])
               if pkds is not None and pkds[i] is not None else None)
        flagged = bool(probs[i] >= threshold)
        results.append({
            'name': names.get(smi, f"Compound {i + 1}"),
            'smiles': smi,
            'probability': float(probs[i]),
            'interaction': flagged,
            'in_training_set': drug_known,
            'target_known': target_known,
            'regime': regime,
            'regime_label': REGIME_LABEL[regime],
            'predicted_pkd': pkd,
            'agreement': agreement_label(flagged, pkd),
        })

    key = {
        'affinity': lambda r: (r['predicted_pkd'] if r['predicted_pkd']
                               is not None else -1e9),
        'probability': lambda r: r['probability'],
    }.get(sort_by, lambda r: r['probability'])

    results.sort(key=key, reverse=True)
    for rank, row in enumerate(results, start=1):
        row['rank'] = rank

    present = []
    for r in results:
        if r['regime'] not in present:
            present.append(r['regime'])

    context = {
        'target_known': target_known,
        'target_names': target_names,
        'target_name': target_name,
        'sequence_length': len(_norm_seq(sequence)),
        'regimes_present': present,
        'regime_counts': {g: sum(1 for r in results if r['regime'] == g)
                          for g in present},
        'agreement_counts': {lbl: sum(1 for r in results
                                      if r['agreement'] == lbl)
                             for lbl in ('Both: binds', 'Both: no',
                                         'Interaction only', 'Affinity only',
                                         'Not assessed')
                             if any(r['agreement'] == lbl for r in results)},
        'metrics': {g: regime_metrics(g, threshold) for g in present},
        'recommended': {g: recommended_threshold(g) for g in present},
        'threshold': float(threshold),
    }

    skipped = [s for s in smiles_list if s not in set(kept)]
    return results, skipped, context


# backwards-compatible alias used by the earlier FR2-only interface
def predict_interactions(smiles_list, sequence, threshold=0.3):
    results, _, _ = predict_pairs(smiles_list, sequence, threshold)
    return results