"""Human-readable labelling of compound and protein input (FR1, FR5).

The models work on SMILES strings and amino acid sequences, neither of
which a reader can identify at a glance. This module lets a researcher
attach a name to each input and recovers names from FASTA headers, so
that results are presented in the terms the user submitted them in.
"""
import re

_SEPARATORS = (",", "\t", ";")
_NAME_HEADERS = {"name", "compound", "id", "label", "drug", "ligand"}
_SMILES_HEADERS = {"smiles", "smile", "structure", "canonical_smiles"}


def _looks_like_header(name, smiles):
    return (name.strip().lower() in _NAME_HEADERS
            or smiles.strip().lower() in _SMILES_HEADERS)


def parse_compound_lines(raw):
    """Split pasted or uploaded compound text into (name, smiles, labelled).

    Accepted per line:
        imatinib, CC1=C(C=C...)     name first, comma / tab / semicolon
        imatinib: CC1=C(C=C...)     name first, colon followed by a space
        CC1=C(C=C...)               bare SMILES, named Compound n

    ``labelled`` is False where the name was generated rather than given.
    A leading spreadsheet header row is discarded, and blank or commented
    lines are ignored.
    """
    pairs = []
    position = 0
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        name, smiles = None, line
        for separator in _SEPARATORS:
            if separator in line:
                left, right = line.split(separator, 1)
                if left.strip() and right.strip():
                    name, smiles = left.strip(), right.strip()
                break
        else:
            # Only ": " — a bare colon may be an atom map, as in [CH3:1].
            if ": " in line:
                left, right = line.split(": ", 1)
                if left.strip() and right.strip():
                    name, smiles = left.strip(), right.strip()

        if name and not pairs and _looks_like_header(name, smiles):
            continue

        position += 1
        pairs.append((name or f"Compound {position}", smiles, bool(name)))
    return pairs


def parse_fasta_name(raw):
    """Recover a display name from pasted FASTA, or None for a bare sequence.

    Understands UniProt headers of the form
    ``>sp|P00519|ABL1_HUMAN Tyrosine-protein kinase ABL1 OS=Homo sapiens``
    and plain headers such as ``>ABL1(E255K)``.
    """
    lines = [l.strip() for l in raw.strip().splitlines() if l.strip()]
    if not lines or not lines[0].startswith(">"):
        return None

    header = lines[0][1:].strip()
    if not header:
        return None

    if "|" in header:
        parts = header.split("|")
        accession = parts[1].strip() if len(parts) > 2 else ""
        remainder = parts[-1].strip()
        entry, _, description = remainder.partition(" ")
        description = re.split(r"\s+(?:OS|OX|GN|PE|SV)=", description)[0].strip()
        label = description or entry
        return f"{label} ({accession})" if accession else label

    return re.split(r"\s+(?:OS|OX|GN|PE|SV)=", header)[0].strip() or None


def describe_target(header_name, known, dataset_names, max_shown=4):
    """One sentence naming the submitted target and its training status."""
    if known and dataset_names:
        shown = ", ".join(dataset_names[:max_shown])
        remaining = len(dataset_names) - max_shown
        if remaining > 0:
            shown += f" and {remaining} more"
        if header_name:
            return f"**{header_name}** — recognised in the training data as {shown}"
        return f"Recognised target — {shown}"
    if header_name:
        return f"**{header_name}** — not present in the training data"
    return "Unnamed target — not present in the training data"