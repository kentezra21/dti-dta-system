"""Diagnose target recognition for the PfCDPK1 sequence."""
import sys

sys.path.insert(0, 'app')
from validators import validate_fasta
from predict import target_info, load_training_proteins, _norm_seq

RAW = """>sp|P62344|CDPK1_PLAF7 Calcium-dependent protein kinase 1
MGCSQSSNVKDFKTRRSKFTNGNNYGKSGNNKNSEDLAINPGMYVRKKEGKIGESYFKVRK
LGSGAYGEVLLCREKHGHGEKAIKVIKKSQFDKMKYSITNKIECDDKIHEEIYNEISLLKS
LDHPNIIKLFDVFEDKKYFYLVTEFYEGGELFEQIINRHKFDECDAANIMKQILSGICYLH
KHNIVHRDIKPENILLENKHSLLNIKIVDFGLSSFFSKDNKLRDRLGTAYYIAPEVLRKKY
NEKCDVWSCGVILYILLCGYPPFGGQNDQDIIKKVEKGKYYFDFNDWKNISEEAKELIKLM
LTYDYNKRITAKEALNSKWIKKYANNINKSDQKTLCGALSNMRKFEGSQKLAQAAILFIGS
KLTTLEERKELTDIFKKLDKNGDGQLDKKELIEGYNILRSFKNELGELKNVEEEVDNILKE
VDFDKNGYIEYSEFISVCMDKQILFSEERLRDAFNLFDTDKSGKITKEELANLFGLTSISE
QMWNEVLGEADKNKDNMIDFDEFVNMMHKICDNKSS"""

ok, sequence, message = validate_fasta(RAW)
print(f"validate_fasta ok : {ok}  ({message})")
print(f"returned length   : {len(sequence)}")
print(f"first 60 residues : {sequence[:60]}")
print(f"last 30 residues  : {sequence[-30:]}")

catalogue = load_training_proteins()
print(f"training sequences: {len(catalogue)}")

key = _norm_seq(sequence)
print(f"normalised length : {len(key)}")
print(f"key in catalogue  : {key in catalogue}")

known, names = target_info(sequence)
print(f"target_info known : {known}")
print(f"names returned    : {names[:5]}")

same_length = [n for s, n in catalogue.items() if len(s) == len(key)]
print(f"training seqs of same length: {len(same_length)}")
if key in catalogue:
    print(f"MATCHED ENTRY     : {catalogue[key][:5]}")