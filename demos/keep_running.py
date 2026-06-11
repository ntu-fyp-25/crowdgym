import gc
import subprocess
import os

TIMES_TO_RESTART = 1000

# Path to the virtual environment python
if os.name == "nt":  # Windows
    VENV_PYTHON = os.path.join(".venv", "Scripts", "python.exe")
else:  # Linux / macOS
    VENV_PYTHON = os.path.join(".venv", "bin", "python")

SCRIPT_B = [VENV_PYTHON, "demos/rl_test_exit_nav_new.py"]


def run_script_b():
    for _ in range(TIMES_TO_RESTART):
        print(f"Starting {SCRIPT_B[-1]} with {SCRIPT_B[0]}")
        process = subprocess.Popen(SCRIPT_B)
        exit_code = process.wait()
        print(f"script_b exited with code {exit_code}")
        print("Restarting...")
        gc.collect()


if __name__ == "__main__":
    run_script_b()