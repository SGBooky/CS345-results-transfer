"""Re-execute report notebook cells except the slow live-transformer report cell."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient

NB = Path(__file__).resolve().parents[1] / "notebooks" / "02_final_report.ipynb"


def main() -> None:
    nb = nbformat.read(NB, as_version=4)
    # Skip the live transformer classification_report cell (slow); keep its outputs.
    for cell in nb.cells:
        if cell.cell_type == "code" and "transformer_classification_report(" in cell.source:
            cell.metadata["tags"] = list(
                set(cell.metadata.get("tags", []) + ["skip-execution"])
            )

    client = NotebookClient(
        nb,
        timeout=600,
        kernel_name="cs345-results",
        resources={"metadata": {"path": str(NB.parent)}},
        skip_cells_with_tag="skip-execution",
    )
    client.execute()
    nbformat.write(nb, NB)
    print("Re-executed notebook (skipped live transformer report cell)")


if __name__ == "__main__":
    main()
