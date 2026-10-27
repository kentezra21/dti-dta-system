"""
Feature extraction for the DTI model.
MUST produce features identical to those used during training.
Drug:    1024 Morgan bits + 7 descriptors        = 1031
Protein: 20 AAC + 400 dipeptide + 1 length       =  421
Combined (drug first, then protein)              = 1452
"""

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')

N_BITS = 1024
RADIUS = 2

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA)}
DIPEPTIDES = [a + b for a in AA for b in AA]
DI_IDX = {d: i for i, d in enumerate(DIPEPTIDES)}


def drug_features(smiles):
    """1031 features for one compound, or None if unparseable."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=RADIUS, nBits=N_BITS)
    props = [
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        Descriptors.NumHDonors(mol),
        Descriptors.NumHAcceptors(mol),
        Descriptors.TPSA(mol),
        Descriptors.NumRotatableBonds(mol),
        Descriptors.RingCount(mol),
    ]
    return np.concatenate([np.array(fp, dtype=np.float32),
                           np.array(props, dtype=np.float32)])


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
    """
    Returns (X, kept_smiles). One row per compound, all against one protein.
    Drug features first, then protein features — same order as training.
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

    return np.vstack(rows).astype(np.float32), kept