import json
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")

# Tests load the real model from ./model (the pipeline extracts model.tar.gz there first) and use
# the same needs-review threshold the deploy step will ship, read from config.json.
with open(os.path.join(ROOT, "config.json")) as f:
    CONFIG = json.load(f)
os.environ.setdefault("MODEL_DIR", os.path.join(ROOT, "model"))
os.environ["THRESHOLD"] = str(CONFIG["threshold"])
sys.path.insert(0, os.path.join(ROOT, "app"))
