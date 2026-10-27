"""Smoke test for FR1 to FR6. Run before any demo."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'app'))

from validators import validate_smiles, validate_fasta
from predict import (predict_pairs, load_model, affinity_available,
                     regimes_available, target_info, regime_metrics,
                     recommended_threshold)
from dta_model import load_dta_model

TARGET = "ABL1(E255K)"
SEQ = (
    "PFWKILNPLLERGTYYYFMGQQPGKVLGDQRRPSLPALHFIKGAGKKESSRHGGPHCNVFVEHEALQRPVASDF"
    "EPQGLSEAARWNSKENLLAGPSENDPNLFVALYDFVASGDNTLSITKGEKLRVLGYNHNGEWCEAQTKNGQGWV"
    "PSNYITPVNSLEKHSWYHGPVSRNAAEYLLSSGINGSFLVRESESSPGQRSISLRYEGRVYHYRINTASDGKLY"
    "VSSESRFNTLAELVHHHSTVADGLITTLHYPAPKRNKPTVYGVSPNYDKWEMERTDITMKHKLGGGQYGEVYEG"
    "VWKKYSLTVAVKTLKEDTMEVEEFLKEAAVMKEIKHPNLVQLLGVCTREPPFYIITEFMTYGNLLDYLRECNRQ"
    "EVNAVVLLYMATQISSAMEYLEKKNFIHRDLAARNCLVGENHLVKVADFGLSRLMTGDTYTAHAGAKFPIKWTA"
    "PESLAYNKFSIKSDVWAFGVLLWEIATYGMSPYPGIDLSQVYELLEKDYRMERPEGCPEKVYELMRACWQWNPS"
    "DRPSFAEIHQAFETMFQESSISDEVEKELGKQGVRGAVSTLLQAPELPTKTRTSRRAAEHRDTTDVPEMPHSKG"
    "QGESDPLDHEPAVSPLLPRKERGPPEGGLNEDERLLPKDKKTNLFSALIKKKKKTAPTPPKRSSSFREMDGQPE"
    "RRGAGEEEGRDISNGALAFTPLDTADPAKSPKPSNGAGVPNGALRESGGSGFRSPHLWKKSSTLTSSRLATGEE"
    "EGGGSSSKRFLRSCSASCVPHGAKDTEWRSVTLPRDLQSTGRQFDSSTFGGHKSEKPALPRKRAGENRSDQVTR"
    "GTVTPPPRLVKKNEEAADEVFKDIMESSPGSSPPNLTPKPLRRQVTVAPASGLPHKEEAGKGSALGTPAAAEPV"
    "TPTSKAGSGAPGGTSKGPAEESRVRRHKHSSESPGRDKGKLSRLKPAPPPPPAASAGKAGGKPSQSPSQEAAGE"
    "AVLGAKTKATSLVDAVNSDAAKPSQPGEGLKKPVLPATPKPQSAKPSGTPISPAPVPSTLPSASSALAGDQPSS"
    "TAFIPLISTRVSLRKTRQPPERIASGAITKGVVLDSTEALCLAISRNSEQMASHSAVLEAGKNLYTFCVSYVDS"
    "IQQMRNKFAFREAINKLENNLRELQICPATAGSGPAATQDFSKLLSSVKEISDIVQR"
)

COMPOUNDS = [
    ("bosutinib-like (true pKd 10.33)",
     "CN1CCN(CC1)CCCOC2=C(C=C3C(=C2)N=CC(=C3NC4=CC(=C(C=C4Cl)Cl)OC)C#N)OC"),
    ("dasatinib (true pKd 10.33)",
     "CC1=C(C(=CC=C1)Cl)NC(=O)C2=CN=C(S2)NC3=NC(=NC(=C3)N4CCN(CC4)CCO)C"),
    ("Davis non-binder (true pKd 5.00)",
     "C1=CC=C2C(=C1)C(=NN=C2NC3=CC=C(C=C3)Cl)CC4=CC=NC=C4"),
    ("aspirin (not in Davis)",
     "CC(=O)OC1=CC=CC=C1C(=O)O"),
    ("invalid — unclosed ring", "C1CC"),
    ("invalid — not parseable", "notamolecule"),
]

THRESHOLD = 0.3

print("=" * 76)
print(f"FR1 — input validation   target: {TARGET}  ({len(SEQ)} aa)")
print("=" * 76)

ok, sequence, msg = validate_fasta(SEQ)
print(f"  protein: {'ACCEPTED' if ok else 'REJECTED'}  — {msg}")
if not ok:
    sys.exit("Protein sequence failed validation — check validate_fasta.")

valid, labels = [], []
for label, raw in COMPOUNDS:
    ok, canon, msg = validate_smiles(raw)
    print(f"  {'OK  ' if ok else 'FAIL'}  {label:36s} {msg}")
    if ok:
        valid.append(canon)
        labels.append(label)

print()
print("=" * 76)
print("FR2 / FR3 — models")
print("=" * 76)
_, meta, training = load_model()
print(f"  DTI: {meta.get('algorithm', 'XGBoost')} "
      f"v{meta.get('version', '?')}, {meta['features']['total']} features, "
      f"{len(training)} known compounds")
if affinity_available():
    _, dmeta = load_dta_model()
    m = dmeta['metrics']
    print(f"  DTA: MSE {m['mse']:.4f}  RMSE {m['rmse']:.4f}  "
          f"MAE {m['mae']:.4f}  CI {m['ci']:.4f}")
else:
    print("  DTA: NOT LOADED")

known, name = target_info(sequence)
print(f"  target: {'KNOWN — ' + str(name) if known else 'NOT in training data'}")
print(f"  regime metrics: {'available' if regimes_available() else 'ABSENT'}")

print()
print("=" * 76)
print(f"FR4 — ranked results (affinity order, threshold {THRESHOLD})")
print("=" * 76)
results, skipped, ctx = predict_pairs(valid, sequence,
                                      threshold=THRESHOLD, sort_by="affinity")

lookup = dict(zip(valid, labels))
print(f"  {'#':<3}{'prob':>8}{'pKd':>9}  {'binds':<6}{'regime':<24} compound")
print("  " + "-" * 72)
for r in results:
    pkd = f"{r['predicted_pkd']:.3f}" if r['predicted_pkd'] is not None else "—"
    print(f"  {r['rank']:<3}{r['probability']:>8.4f}{pkd:>9}  "
          f"{'yes' if r['interaction'] else 'no':<6}"
          f"{r['regime_label'] + ' (' + r['regime'] + ')':<24} "
          f"{lookup.get(r['smiles'], r['smiles'][:28])}")
if skipped:
    print(f"\n  could not featurise: {skipped}")

print()
print("=" * 76)
print("FR6 — evidence applicable to each regime present")
print("=" * 76)
for g in ctx['regimes_present']:
    n = ctx['regime_counts'][g]
    mm = ctx['metrics'].get(g)
    rec = ctx['recommended'].get(g)
    print(f"\n  {g}  ({n} compound{'s' if n != 1 else ''})")
    if not mm:
        print("    no regime metrics in metadata")
        continue
    print(f"    precision {mm['precision']:.3f}   recall {mm['recall']:.3f}   "
          f"F1 {mm['f1']:.3f}   PR-AUC {mm['pr_auc']:.3f}")
    print(f"    flags {mm['flagged']} of {mm['n_test']} held-out pairs, "
          f"misses {mm['missed']} of {mm['n_test_binders']} binders")
    if mm['borrowed']:
        print(f"    (figures borrowed from '{mm['metrics_from']}')")
    if rec:
        print(f"    threshold maximising F1 for this regime: {rec[0]:.1f} "
              f"(F1 {rec[1]:.3f})")
    print(f"    {mm['note']}")

print("\n" + "=" * 76)
print("All six requirements exercised.")
print("=" * 76)