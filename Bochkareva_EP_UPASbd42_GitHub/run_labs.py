from pathlib import Path
import sys
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parent
failed = []
for number in map(int, sys.argv[1:] or range(1, 7)):
    path = root / f'Lab{number:02}' / 'report.ipynb'
    print(f'Executing {path.parent.name}', flush=True)
    notebook = nbformat.read(path, as_version=4)
    try:
        NotebookClient(notebook, timeout=1800, kernel_name='python3', resources={'metadata': {'path': str(path.parent)}}).execute()
        nbformat.write(notebook, path)
    except Exception as exc:
        failed.append(number)
        print(f'Lab {number} failed: {exc}', flush=True)
if failed:
    sys.exit(f'Failed labs: {failed}')
