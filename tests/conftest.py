import sys
from pathlib import Path

# Ensure the package under test is importable when pytest is run from the
# repo root without an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
