import sys
from pathlib import Path

# The analysis scripts import each other by name, so the tests need their folder on the path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
