"""FR3: drug-target affinity prediction. CNN architecture and encoding.

This module must mirror the training notebook exactly. Any change to the
layer sizes, the layer ordering or the character vocabularies will
invalidate the saved weights.
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn

MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')

_model = None
_meta = None


class DeepDTA(nn.Module):
    def __init__(self, n_smi=63, n_prot=26, emb=128, nf=32, p=0.2):
        super().__init__()
        self.emb_d = nn.Embedding(n_smi,  emb, padding_idx=0)
        self.emb_p = nn.Embedding(n_prot, emb, padding_idx=0)
        self.cnn_d = nn.Sequential(
            nn.Conv1d(emb,   nf,    4), nn.ReLU(),
            nn.Conv1d(nf,    nf*2,  6), nn.ReLU(),
            nn.Conv1d(nf*2,  nf*3,  8), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1))
        self.cnn_p = nn.Sequential(
            nn.Conv1d(emb,   nf,    4), nn.ReLU(),
            nn.Conv1d(nf,    nf*2,  8), nn.ReLU(),
            nn.Conv1d(nf*2,  nf*3, 12), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1))
        self.fc = nn.Sequential(
            nn.Linear(nf*6, 1024), nn.ReLU(), nn.Dropout(p),
            nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(p),
            nn.Linear(1024,  512), nn.ReLU(), nn.Dropout(p * 0.5),
            nn.Linear(512,     1))

    def forward(self, d, p):
        xd = self.cnn_d(self.emb_d(d).permute(0, 2, 1)).squeeze(-1)
        xp = self.cnn_p(self.emb_p(p).permute(0, 2, 1)).squeeze(-1)
        return self.fc(torch.cat([xd, xp], dim=1)).squeeze(-1)


def load_dta_model():
    """Load the trained CNN once and cache it. Returns (model, meta)."""
    global _model, _meta
    if _model is not None:
        return _model, _meta

    weights_path = os.path.join(MODEL_DIR, 'dta_cnn.pt')
    meta_path = os.path.join(MODEL_DIR, 'dta_meta.json')
    if not os.path.exists(weights_path) or not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"Affinity model not found in {MODEL_DIR}. Expected dta_cnn.pt "
            f"and dta_meta.json from the training notebook.")

    with open(meta_path) as f:
        _meta = json.load(f)

    m = DeepDTA()
    state = torch.load(weights_path, map_location='cpu')
    missing, unexpected = m.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Architecture does not match the saved weights.\n"
            f"  missing keys:    {list(missing)}\n"
            f"  unexpected keys: {list(unexpected)}\n"
            f"The class in this file must be identical to the one used in "
            f"the training notebook.")
    m.eval()
    _model = m
    return _model, _meta


def encode(text, charset, maxlen):
    out = np.zeros(maxlen, dtype=np.int64)
    for i, ch in enumerate(text[:maxlen]):
        out[i] = charset.get(ch, 0)
    return out


def predict_affinity(smiles_list, sequence):
    """Return predicted pKd for each compound against one protein.

    Returns a list the same length and order as smiles_list. An entry is
    None where the compound is longer than the window the model was
    trained to read: encode() would otherwise discard the tail of the
    string and the model would score a fragment of the molecule without
    anything indicating that it had done so.
    """
    model, meta = load_dta_model()
    enc = meta['encoding']
    smi_vocab = enc['smiles_vocab']
    prot_vocab = enc['protein_vocab']
    max_smi = enc['max_smiles_length']
    max_seq = enc['max_protein_length']

    scorable = [i for i, s in enumerate(smiles_list) if len(s) <= max_smi]
    results = [None] * len(smiles_list)
    if not scorable:
        return results

    d = np.stack([encode(smiles_list[i], smi_vocab, max_smi)
                  for i in scorable])
    p = np.tile(encode(sequence, prot_vocab, max_seq), (len(scorable), 1))

    with torch.no_grad():
        out = model(torch.from_numpy(d), torch.from_numpy(p))
    values = np.atleast_1d(out.numpy())

    for position, index in enumerate(scorable):
        results[index] = float(values[position])
    return results


def affinity_window():
    """Longest compound string the affinity model can read, in characters."""
    _, meta = load_dta_model()
    return meta['encoding']['max_smiles_length']