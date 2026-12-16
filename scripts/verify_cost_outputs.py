from pathlib import Path

import nbformat

nb = nbformat.read(
    Path(__file__).resolve().parents[1] / "notebooks" / "02_final_report.ipynb",
    as_version=4,
)
for cell in nb.cells:
    if cell.cell_type != "code" or "peak_gpu" not in cell.source:
        continue
    print("exec", cell.execution_count, "outputs", len(cell.outputs))
    for o in cell.outputs:
        if o.get("output_type") == "stream":
            print("".join(o.get("text", [])))
        if o.get("output_type") == "execute_result":
            data = o.get("data", {})
            text = data.get("text/plain", "")
            if isinstance(text, list):
                text = "".join(text)
            print(text[:1500])
