"""Unit tests for input validation and feature extraction.

These two modules are tested in isolation because a defect in either
propagates silently into every prediction the system makes, and because
both have outputs that can be stated in advance.

Run from the project root:   pytest tests/ -v
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'app'))

import json

from validators import validate_smiles, validate_fasta, validate_batch
from features import drug_features, protein_features, build_pair_matrix

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
IMATINIB = "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"

PROTEIN = ("MKWVTFISLLLLFSSAYSRGVFRRDTHKSEIAHRFKDLGEEHFKGLVLIAFSQYLQQ"
           "CPFDEHVKLVNELTEFAKTCVADESHAGCEKSLHTLFGDELCKVASLRETYGDMAD")

# Read from the deployed model's metadata rather than hard-coded, so the
# tests check that the code and the shipped model agree rather than that
# both match a number written here.
with open(os.path.join(ROOT, 'models', 'model_metadata.json')) as _f:
    _META = json.load(_f)
N_DRUG_FEATURES = _META['features']['drug']
N_PROTEIN_FEATURES = (_META['features']['protein_aac']
                      + _META['features']['protein_dipeptide']
                      + _META['features']['protein_length'])
N_TOTAL_FEATURES = _META['features']['total']


# --------------------------------------------------------------- UT1 to UT3
def test_ut1_valid_smiles_accepted_and_canonicalised():
    ok, canonical, message = validate_smiles(ASPIRIN)
    assert ok is True
    assert canonical
    assert "atoms" in message
    # canonicalisation is idempotent: re-validating returns the same string
    ok_again, canonical_again, _ = validate_smiles(canonical)
    assert ok_again is True
    assert canonical_again == canonical


@pytest.mark.parametrize("bad,reason", [
    ("C1CCCC", "unclosed ring"),
    ("CC(C)(C)(C)(C)C", "exceeded valence"),
    ("not_a_molecule", "nonsense text"),
])
def test_ut2_malformed_smiles_rejected_with_message(bad, reason):
    ok, canonical, message = validate_smiles(bad)
    assert ok is False, f"{reason} should be rejected"
    assert canonical is None
    assert message and isinstance(message, str)


@pytest.mark.parametrize("empty", ["", "   ", "\n", None])
def test_ut3_empty_compound_rejected(empty):
    ok, canonical, message = validate_smiles(empty)
    assert ok is False
    assert canonical is None
    assert "No compound" in message


# --------------------------------------------------------------- UT4 to UT7
def test_ut4_standard_sequence_accepted():
    ok, sequence, message = validate_fasta(PROTEIN)
    assert ok is True
    assert sequence == PROTEIN
    assert str(len(PROTEIN)) in message


def test_ut5_fasta_header_stripped_and_named():
    ok, sequence, message = validate_fasta(f">TEST Example protein\n{PROTEIN}")
    assert ok is True
    assert sequence == PROTEIN
    assert "TEST" in message


@pytest.mark.parametrize("bad", [
    PROTEIN + "123",
    PROTEIN + "@@@",
    PROTEIN.replace("MKW", "MJW"),      # J is not an amino acid code
])
def test_ut6_sequence_with_non_amino_acid_characters_rejected(bad):
    ok, sequence, message = validate_fasta(bad)
    assert ok is False
    assert sequence is None
    assert "not amino acids" in message or "not\namino acids" in message \
        or "amino acids" in message


def test_ut7_fasta_header_without_sequence_rejected():
    ok, sequence, message = validate_fasta(">ABL1 Tyrosine-protein kinase")
    assert ok is False
    assert sequence is None
    assert "no sequence" in message.lower()


def test_ut8_sequence_below_minimum_length_rejected():
    ok, sequence, message = validate_fasta("MKWVTFISLL")
    assert ok is False
    assert sequence is None
    assert "too short" in message.lower()


# -------------------------------------------------------------- UT8 to UT10
def test_ut9_compound_feature_vector_length():
    vector = drug_features(ASPIRIN)
    assert vector is not None
    assert vector.shape == (N_DRUG_FEATURES,)
    assert np.isfinite(vector).all()


def test_ut10_unparseable_compound_yields_no_features():
    assert drug_features("C1CCCC") is None


def test_ut11_protein_feature_vector_length():
    vector = protein_features(PROTEIN)
    assert vector is not None
    assert vector.shape == (N_PROTEIN_FEATURES,)
    # composition fractions sum to one; dipeptide fractions sum to one
    assert vector[:20].sum() == pytest.approx(1.0, abs=1e-5)
    assert vector[20:420].sum() == pytest.approx(1.0, abs=1e-5)
    assert vector[420] == float(len(PROTEIN))


def test_ut12_combined_matrix_matches_trained_feature_count():
    X, kept = build_pair_matrix([ASPIRIN, CAFFEINE, IMATINIB], PROTEIN)
    assert X.shape == (3, N_TOTAL_FEATURES)
    assert kept == [ASPIRIN, CAFFEINE, IMATINIB]
    assert X.dtype == np.float32


# ------------------------------------------------------------- UT11 to UT14
def test_ut13_feature_extraction_is_deterministic():
    first, _ = build_pair_matrix([ASPIRIN, IMATINIB], PROTEIN)
    second, _ = build_pair_matrix([ASPIRIN, IMATINIB], PROTEIN)
    assert np.array_equal(first, second)


def test_ut14_invalid_compound_skipped_not_fatal():
    X, kept = build_pair_matrix([ASPIRIN, "C1CCCC", CAFFEINE], PROTEIN)
    assert X.shape == (2, N_TOTAL_FEATURES)
    assert "C1CCCC" not in kept


def test_ut15_submission_of_only_invalid_compounds_raises():
    with pytest.raises(ValueError):
        build_pair_matrix(["C1CCCC", "not_a_molecule"], PROTEIN)


def test_ut16_batch_validation_separates_valid_from_invalid():
    valid, errors = validate_batch(
        f"{ASPIRIN}\nC1CCCC\n{CAFFEINE}\n\nCC(C)(C)(C)(C)C")
    assert len(valid) == 2
    assert len(errors) == 2
    assert all(e.startswith("Line ") for e in errors)


def test_ut17_ambiguity_codes_are_accepted_and_their_loss_disclosed():
    """Ambiguity codes are admitted, but the user is told they are ignored.

    validate_fasta admits the codes B, X, Z and U, while protein_features
    retains only the twenty standard residues, so the sequence reaching
    the model is shorter than the one submitted. The validator therefore
    states how many codes were found and how many residues will actually
    be used.
    """
    submitted = PROTEIN + "XXBZ"
    ok, sequence, message = validate_fasta(submitted)
    assert ok is True
    assert len(sequence) == len(PROTEIN) + 4
    assert "ambiguity" in message.lower()
    assert "ignored" in message.lower()
    assert str(len(PROTEIN)) in message, (
        "the usable residue count must be reported to the user")

    vector = protein_features(sequence)
    assert vector[420] == float(len(PROTEIN))


def test_ut18_encoder_produces_a_fixed_length_window():
    """The encoder always emits exactly maxlen positions.

    A compound shorter than the window is padded and one longer than it
    is cut. That cut is why predict_affinity refuses to score an
    over-long compound at all; the refusal is verified in the
    integration tests.
    """
    from dta_model import encode

    charset = {c: i + 1 for i, c in enumerate("CON()=#@+-[]/\\123456789cno")}
    window = 85

    assert len(encode("CCO", charset, window)) == window
    assert len(encode("C" * (window + 40), charset, window)) == window


def test_ut19_validator_admits_compounds_longer_than_the_encoder_window():
    """Validation and affinity encoding have deliberately different limits.

    The interaction model reads a fingerprint and is unaffected by the
    length of the string, so validation admits compounds of up to
    MAX_SMILES_LEN characters. The affinity model reads the string
    itself and cannot. The two limits differ by design, and the affinity
    model declines to score rather than silently truncating.
    """
    from validators import MAX_SMILES_LEN

    window = 85
    assert MAX_SMILES_LEN > window

    long_but_valid = "C" * (window + 40)
    ok, canonical, _ = validate_smiles(long_but_valid)
    assert ok is True
    assert len(canonical) > window
