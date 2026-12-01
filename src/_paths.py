"""Project paths so scripts in src/ read and write at the project root."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data.npz")
RESULTS = os.path.join(ROOT, "results")
LOGS = os.path.join(ROOT, "logs")
DOCS = os.path.join(ROOT, "docs")
for d in (RESULTS, LOGS, DOCS):
    os.makedirs(d, exist_ok=True)
