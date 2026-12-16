from __future__ import annotations

from pathlib import Path

import nbformat

path = Path(__file__).resolve().parents[1] / "notebooks" / "02_final_report.ipynb"
nb = nbformat.read(path, as_version=4)
code_cells = [c for c in nb.cells if c.cell_type == "code"]
print("code cells", len(code_cells))
for i, c in enumerate(code_cells):
    outs = c.get("outputs", [])
    print(
        f"cell {i}: exec={c.get('execution_count')} outputs={len(outs)} "
        f"types={[o.get('output_type') for o in outs[:6]]}"
    )

for c in code_cells:
    for o in c.get("outputs", []):
        if o.get("output_type") != "stream":
            continue
        text = "".join(o.get("text", []))
        if "tfidf_logreg_full" in text and "precision" in text:
            print("--- sample baseline report ---")
            print(text[:900])
        if "roberta-base | live" in text and "precision" in text:
            print("--- sample roberta report ---")
            print(text[:900])
