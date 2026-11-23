from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments import run


if __name__ == "__main__":
    run(task="graph", experiment="label_budget")
