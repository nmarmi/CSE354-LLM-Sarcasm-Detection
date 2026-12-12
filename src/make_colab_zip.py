"""Zip what Colab needs (code, prompts, data) into project_colab.zip.
Leaves out .env (API keys), .venv and outputs."""
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent.parent
with zipfile.ZipFile(root / "project_colab.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for folder in ["src", "prompts", "data"]:
        for p in (root / folder).rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                z.write(p, p.relative_to(root))
print("wrote", root / "project_colab.zip")
