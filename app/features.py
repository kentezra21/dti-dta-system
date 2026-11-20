"""Feature extraction for the DTI model.

MUST produce features identical to those used during training.

Compound: RDKit molecular descriptors, selected and ordered by the
          names recorded in model_metadata.json         = 217
Protein:  20 amino acid composition + 400 dipeptide + 1 length =  421
Combined (compound first, then protein)                        = 638

Descriptors are used in place of a Morgan fingerprint because the
fingerprint model was found to memorise the training compounds: it fitted
them well and generalised poorly to compounds it had not seen. Continuous
physicochemical properties transfer across chemistry in a way that sparse
substructure bits do not.

The descriptor names are read from the model metadata rather than
hard-coded, because RDKit's descriptor list changes between versions. A
name the installed RDKit does not provide raises an error here rather
than silently producing a different feature vector.
"""

import json
import os

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')

MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')

# Beyond this a float64 descriptor value overflows when cast to float32
# and becomes infinity, which the model rejects. Ipc is the usual culprit.
F32_LIMIT = 1e30

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA)}
DIPEPTIDES = [a + b for a in AA for b in AA]
DI_IDX = {d: i for i, d in enumerate(DIPEPTIDES)}

_DESC_FN = dict(Descriptors._descList)
_names = None


def descriptor_names():
    """The descriptor names the deployed model was trained on, in order."""
    global _names
    if _names is not None:
        return _names
    path = os.path.join(MODEL_DIR, 'model_metadata.json')
    with open(path) as f:
        meta = json.load(f)
    names = meta.get('features', {}).get('descriptor_names')
    if not names:
        raise RuntimeError(
            f"{path} does not record descriptor_names. It predates the "
            f"descriptor-based model and does not match this code.")
    missing = [n for n in names if n not in _DESC_FN]
    if missing:
        raise RuntimeError(
            f"This RDKit build does not provide {len(missing)} descriptor(s) "
            f"the model was trained on: {missing[:5]}. Install the version "
            f"recorded in the metadata, or retrain.")
    _names = names
    return _names


def drug_features(smiles):
    """One descriptor vector for a compound, or None if unparseable."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    out = []
    for name in descriptor_names():
        try:
            value = float(_DESC_FN[name](mol))
        except Exception:
            value = 0.0
        if not np.isfinite(value):
            value = 0.0
        out.append(max(min(value, F32_LIMIT), -F32_LIMIT))
    return np.asarray(out, dtype=np.float32)


def protein_features(seq):
    """421 features for one protein, or None if too short."""
    seq = ''.join(c for c in seq.upper() if c in AA_IDX)
    n = len(seq)
    if n < 2:
        return None

    aac = np.zeros(20, dtype=np.float32)
    for c in seq:
        aac[AA_IDX[c]] += 1
    aac /= n

    dip = np.zeros(400, dtype=np.float32)
    for i in range(n - 1):
        pair = seq[i:i + 2]
        if pair in DI_IDX:
            dip[DI_IDX[pair]] += 1
    dip /= (n - 1)

    return np.concatenate([aac, dip, np.array([n], dtype=np.float32)])


def build_pair_matrix(smiles_list, sequence):
    """Returns (X, kept_smiles).

    One row per compound, all against one protein. Compound features
    first, then protein features, matching the order used in training.
    """
    pf = protein_features(sequence)
    if pf is None:
        raise ValueError("Protein sequence could not be featurised.")

    rows, kept = [], []
    for s in smiles_list:
        df_ = drug_features(s)
        if df_ is not None:
            rows.append(np.concatenate([df_, pf]))
            kept.append(s)

    if not rows:
        raise ValueError("No valid compounds to featurise.")

    X = np.vstack(rows).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=F32_LIMIT, neginf=-F32_LIMIT)
    return X, kept
