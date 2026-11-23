"""Run the Node label-budget experiment through the shared parser."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if __name__ == '__main__':
    from experiments import run
    run(task='node', experiment='label_budget')
