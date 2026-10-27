"""Unit tests for FR1: Molecular Input Acceptance."""

from validators import validate_smiles, validate_fasta, validate_batch

SEQ = ("MKKFFDSRREQGGSGLGSGSSGGGGSTSGLGSGYIGRVFGIGRQQVTVDEVLAEGGFAIVF"
       "LVRTSNGMKCALKRMFVNNEHDLQVCKREIQIMRDLSGHKNIVGYIDSSINNVSSGDVWEV")

print("SMILES VALIDATION")
print("-" * 72)
smiles_cases = [
    ("CCO",                        "ethanol, valid"),
    ("CC(=O)OC1=CC=CC=C1C(=O)O",   "aspirin, valid"),
    ("OCC",                        "ethanol written backwards, valid"),
    ("C1CC",                       "unclosed ring, should fail"),
    ("C(C)(C)(C)(C)C",             "five-bond carbon, should fail"),
    ("notamolecule",               "nonsense, should fail"),
    ("",                           "empty, should fail"),
]
for s, note in smiles_cases:
    ok, canon, msg = validate_smiles(s)
    flag = "PASS" if ok else "FAIL"
    extra = f"  [canonical: {canon}]" if ok else ""
    print(f"[{flag}] {note:36} -> {msg}{extra}")

print("\nFASTA VALIDATION")
print("-" * 72)
fasta_cases = [
    (SEQ,                                   "valid sequence"),
    (">AAK1\n" + SEQ,                       "with FASTA header, valid"),
    ("MKKFFDSRREXQGGSGLGSGSSGGGGS",         "ambiguity code X, should pass"),
    ("MKKFFDSRRE123QGGSGLGSGSSGGG",         "digits, should fail"),
    ("MKKFFDSRREJJOOQGGSGLGSGSSGG",         "invalid letters, should fail"),
    ("MKK",                                 "too short, should fail"),
    (">AAK1",                               "header only, should fail"),
    ("",                                    "empty, should fail"),
]
for s, note in fasta_cases:
    ok, out, msg = validate_fasta(s)
    flag = "PASS" if ok else "FAIL"
    print(f"[{flag}] {note:36} -> {msg}")

print("\nBATCH VALIDATION")
print("-" * 72)
batch = "CCO\nCC(=O)OC1=CC=CC=C1C(=O)O\nC1CC\nbadinput\nCCN"
valid, errors = validate_batch(batch)
print(f"Submitted 5 compounds: {len(valid)} accepted, {len(errors)} rejected")
for v in valid:
    print(f"   accepted: {v}")
for e in errors:
    print(f"   {e}")