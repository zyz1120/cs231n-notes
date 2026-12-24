import nbformat
from nbclient import NotebookClient

code = (
    "import sys, numpy as np, torch\n"
    "print('python:', sys.executable)\n"
    "print('numpy:', np.__version__)\n"
    "print('torch:', torch.__version__)\n"
    "a = np.arange(3)\n"
    "print('计算:', (a * 2).sum())\n"
)

nb = nbformat.v4.new_notebook()
nb.cells = [nbformat.v4.new_code_cell(code)]
client = NotebookClient(nb, kernel_name="cs231n2026", timeout=180)
client.execute()
for o in nb.cells[0].outputs:
    print(o.get("text", "").strip())
