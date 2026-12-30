import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent

APP_DIR = PROJECT_DIR / "app"

sys.path.insert(0, str(APP_DIR))