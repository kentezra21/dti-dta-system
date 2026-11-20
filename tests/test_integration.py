"""Integration tests for the interfaces between modules.

These exercise the three joins at which a defect would not be visible to
any single unit test: validation into feature extraction, feature
extraction into the interaction model, and the stored model artefacts
into the code that loads them.

Run from the project root:   pytest tests/ -v
"""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'app'))
MODEL_DIR = os.path.join(ROOT, 'models')

from validators import validate_smiles, validate_fasta
from features import build_pair_matrix
from predict import (load_model, load_training_proteins, target_info,
                     predict_pairs, affinity_available)
from dta_model import load_dta_model, predict_affinity

DASATINIB = "Cc1nc(Nc2ncc(C(=O)Nc3c(C)cccc3Cl)s2)cc(N2CCN(CCO)CC2)n1"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"

needs_affinity = pytest.mark.skipif(
    not affinity_available(), reason="affinity model not present")


@pytest.fixture(scope="module")
def abl1_sequence():
    """The ABL1 sequence as stored in the training data."""
    for sequence, names in load_training_proteins().items():
        if any("ABL1" in n.upper() for n in names):
            return sequence
    pytest.skip("no ABL1 entry in training_proteins.json")


# ------------------------------------------------------------------ IT1-IT2
def test_it1_validated_compound_reaches_feature_extraction(abl1_sequence):
    ok, canonical, _ = validate_smiles(DASATINIB)
    assert ok is True
    X, kept = build_pair_matrix([canonical], abl1_sequence)
    assert kept == [canonical], "the canonical form must survive unchanged"
    assert X.shape[0] == 1


def test_it2_feature_count_matches_what_the_model_expects(abl1_sequence):
    _, meta, _ = load_model()
    X, _ = build_pair_matrix([DASATINIB, ASPIRIN], abl1_sequence)
    assert X.shape[1] == meta['features']['total']


# ------------------------------------------------------------------ IT3-IT5
def test_it3_interaction_model_and_metadata_load_together():
    model, meta, training = load_model()
    assert model is not None
    f = meta['features']
    protein = f['protein_aac'] + f['protein_dipeptide'] + f['protein_length']
    assert f['total'] == f['drug'] + protein, (
        "the metadata's own feature counts must add up")
    assert protein == 421
    assert len(training) > 0
    for path in ('dti_xgboost.json', 'model_metadata.json',
                 'training_compounds.json', 'training_proteins.json'):
        assert os.path.exists(os.path.join(MODEL_DIR, path)), path


@needs_affinity
def test_it4_affinity_weights_load_into_the_declared_architecture():
    model, meta = load_dta_model()
    assert model is not None
    encoding = meta['encoding']
    assert encoding['max_smiles_length'] > 0
    assert encoding['max_protein_length'] > 0
    assert len(encoding['smiles_vocab']) > 0


@needs_affinity
def test_it5_stored_representation_matches_what_the_application_produces():
    """Guards the defect described in Section 4.4.2.

    The affinity model reads a compound character by character, so it
    must be given the same form of SMILES string it was trained on.
    """
    _, meta = load_dta_model()
    recorded = str(meta.get('smiles_representation', '')).lower()
    if not recorded:
        pytest.skip("model metadata predates representation recording")
    assert 'canonical' in recorded

    ok, canonical, _ = validate_smiles("O=C(O)c1ccccc1OC(C)=O")
    assert ok is True
    ok_again, twice, _ = validate_smiles(canonical)
    assert twice == canonical, (
        "the application must emit the same canonical form it stores")


# ------------------------------------------------------------------ IT6-IT9
@needs_affinity
def test_it6_system_discriminates_a_known_binder_from_a_non_binder(
        abl1_sequence):
    results, skipped, _ = predict_pairs([DASATINIB, ASPIRIN], abl1_sequence,
                                        threshold=0.3)
    assert skipped == []
    by_name = {r['smiles']: r for r in results}
    ok, dasatinib_canonical, _ = validate_smiles(DASATINIB)
    ok, aspirin_canonical, _ = validate_smiles(ASPIRIN)

    binder = by_name[dasatinib_canonical]
    non_binder = by_name[aspirin_canonical]

    assert binder['probability'] > non_binder['probability']
    assert binder['predicted_pkd'] > non_binder['predicted_pkd']
    assert binder['predicted_pkd'] > 7.0, "a known inhibitor must clear 7.0"
    assert binder['rank'] < non_binder['rank']


def test_it7_recognised_target_is_named_from_the_training_data(abl1_sequence):
    known, names = target_info(abl1_sequence)
    assert known is True
    assert len(names) > 1, (
        "several labelled ABL1 variants share this one sequence")
    assert any("ABL1" in n.upper() for n in names)


def test_it8_unrecognised_target_is_reported_as_new():
    invented = "MKV" + ("ACDEFGHIKLMNPQRSTVWY" * 10)
    known, names = target_info(invented)
    assert known is False
    assert names == []


@needs_affinity
def test_it9_over_long_compound_scores_an_interaction_but_no_affinity(
        abl1_sequence):
    """Verifies the fix described in Section 4.4.1.

    The interaction model reads a fingerprint and is unaffected by the
    length of the string. The affinity model reads the string itself and
    returns nothing rather than scoring a truncated fragment.
    """
    _, dta_meta = load_dta_model()
    window = dta_meta['encoding']['max_smiles_length']

    long_compound = "C" * (window + 40)
    ok, canonical, _ = validate_smiles(long_compound)
    assert ok is True and len(canonical) > window

    values = predict_affinity([canonical, DASATINIB], abl1_sequence)
    assert values[0] is None, "an over-long compound must not be scored"
    assert values[1] is not None

    results, _, _ = predict_pairs([canonical, DASATINIB], abl1_sequence)
    rows = {r['smiles']: r for r in results}
    assert rows[canonical]['predicted_pkd'] is None
    assert 0.0 <= rows[canonical]['probability'] <= 1.0


def test_it10_identical_submissions_return_identical_results(abl1_sequence):
    first, _, _ = predict_pairs([DASATINIB, ASPIRIN], abl1_sequence)
    second, _, _ = predict_pairs([DASATINIB, ASPIRIN], abl1_sequence)
    assert [r['probability'] for r in first] == \
           [r['probability'] for r in second]
    assert [r['predicted_pkd'] for r in first] == \
           [r['predicted_pkd'] for r in second]
