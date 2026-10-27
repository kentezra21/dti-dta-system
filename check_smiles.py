import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'app'))

from rdkit import Chem
from dta_model import predict_affinity
from test_system import SEQ

davis = "CC1=C(C(=CC=C1)Cl)NC(=O)C2=CN=C(S2)NC3=NC(=NC(=C3)N4CCN(CC4)CCO)C"
rdkit_form = Chem.MolToSmiles(Chem.MolFromSmiles(davis))

print("Davis form :", davis)
print("RDKit form :", rdkit_form)
print("same string:", davis == rdkit_form)
print()
print("pKd from Davis form :", predict_affinity([davis], SEQ)[0])
print("pKd from RDKit form :", predict_affinity([rdkit_form], SEQ)[0])
print("(true pKd is 10.33)")