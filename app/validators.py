from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")
AMBIGUOUS   = set("BXZU")          # accepted with a warning
MIN_PROTEIN_LEN = 20
MAX_SMILES_LEN  = 500


def validate_smiles(raw):
    """
    Returns (ok, canonical_smiles, message).
    FR1: rejects chemically invalid structures before prediction.
    """
    if raw is None or not raw.strip():
        return False, None, "No compound entered."

    s = raw.strip()

    if len(s) > MAX_SMILES_LEN:
        return False, None, (f"Compound string exceeds {MAX_SMILES_LEN} "
                             f"characters ({len(s)} given).")

    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return False, None, ("Not a valid chemical structure. Check for "
                             "unclosed rings or incorrect valences.")

    if mol.GetNumAtoms() == 0:
        return False, None, "Structure contains no atoms."

    canonical = Chem.MolToSmiles(mol)
    return True, canonical, f"Valid: {mol.GetNumAtoms()} atoms."


def validate_fasta(raw):
    """
    Returns (ok, sequence, message).
    FR1: accepts FASTA with or without a header line.
    """
    if raw is None or not raw.strip():
        return False, None, "No protein sequence entered."

    lines = [l.strip() for l in raw.strip().splitlines() if l.strip()]
    name = None
    if lines and lines[0].startswith(">"):
        name = lines[0][1:].strip()
        lines = lines[1:]

    if not lines:
        return False, None, "FASTA header present but no sequence follows."

    seq = "".join(lines).upper().replace(" ", "")

   
    invalid = sorted(set(seq) - AMINO_ACIDS - AMBIGUOUS)
    if invalid:
        return False, None, (f"Sequence contains characters that are not "
                             f"amino acids: {', '.join(invalid)}")

    if len(seq) < MIN_PROTEIN_LEN:
        return False, None, (f"Sequence too short: {len(seq)} residues. "
                             f"Minimum is {MIN_PROTEIN_LEN}.")

    

    ambiguous = sorted(set(seq) & AMBIGUOUS)
    label = name if name else "sequence"
    msg = f"Valid: {label}, {len(seq)} residues."
    if ambiguous:
        n_ambiguous = sum(1 for c in seq if c in AMBIGUOUS)
        msg += (f" Contains {n_ambiguous} ambiguity code(s) "
                f"({', '.join(ambiguous)}), which are ignored during feature "
                f"extraction; {len(seq) - n_ambiguous} residues will be used.")

    return True, seq, msg


def validate_batch(raw_block):
    """
    Returns (valid_list, errors_list).
    FR1: processes valid entries and reports invalid ones, rather than
    rejecting the whole submission.
    """
    valid, errors = [], []
    for i, line in enumerate(raw_block.strip().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        ok, canonical, msg = validate_smiles(line)
        if ok:
            valid.append(canonical)
        else:
            errors.append(f"Line {i}: {msg}")
    return valid, errors