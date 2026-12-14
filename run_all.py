"""Run the full study: data -> verification -> validation -> experiments -> model comparison."""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
env = dict(os.environ, PYTHONPATH=HERE)
for step in ["arrival_profile.py", "verify.py", "validate.py", "experiments.py", "model_comparison.py"]:
    t = time.time()
    print(f"\n=== {step} ===", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, step)], cwd=HERE, env=env, check=True)
    print(f"({time.time() - t:.0f} s)", flush=True)
print("\nDone. Figures in figures/, numbers in results/.")
