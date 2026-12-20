"""Два прогона выбранного ансамбля и побайтовая проверка обеих выдач."""
import argparse
from pathlib import Path
import subprocess
import sys

from inference.verify import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("extra75", "yeti65", "yeti28", "yeti31"), default="extra75")
    model = parser.parse_args().model
    root = Path("artifacts/submission")
    first = root / model
    repeat = root / f"{model}_repeat"
    cmd = [sys.executable, "-u", "predict.py", "--config", f"configs/{model}.json"]
    for folder, options in [(first, []), (repeat, ["--no-cache"])]:
        print("Запуск", folder, flush=True)
        subprocess.run([*cmd, "--output", str(folder), *options], check=True)
    verify(first, repeat)


if __name__ == "__main__":
    main()
