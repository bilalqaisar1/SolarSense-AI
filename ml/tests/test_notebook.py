import json
import re
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "train_rgb_condition_colab.ipynb"


def test_every_notebook_code_cell_compiles():
    cells = [c for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    for i, cell in enumerate(cells):
        # shell (!) and magic (%) lines are IPython, not Python: swap them for `pass`, keeping indentation
        src = re.sub(r"^(\s*)[!%].*$", r"\1pass", "".join(cell["source"]), flags=re.M)
        compile(src, f"code cell {i}", "exec")
