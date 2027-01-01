"""Execute all notebooks in fresh kernels without modifying the source files."""

from pathlib import Path
import nbformat
from nbclient import NotebookClient

for path in sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb")):
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    NotebookClient(book, timeout=300, kernel_name="python3").execute(cwd=str(path.parent))
    print("PASS", path.name)
