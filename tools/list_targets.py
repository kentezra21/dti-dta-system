"""List training targets, optionally filtered by name."""
import json
import sys

with open('models/training_proteins.json') as f:
    data = json.load(f)

query = sys.argv[1].lower() if len(sys.argv) > 1 else None

rows = []
for sequence, names in data.items():
    names = names if isinstance(names, list) else [names]
    if query is None or any(query in n.lower() for n in names):
        rows.append((names, len(sequence)))

for names, length in sorted(rows):
    print(f"{', '.join(names)}  [{length} residues]")
print(f"\n{len(rows)} of {len(data)} distinct sequences")