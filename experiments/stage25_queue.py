"""Последовательный запуск с продолжением от готовых блоков и моделей."""
from pathlib import Path
import subprocess
import sys
import time

OUT = Path("artifacts/experiments/stage25")


def execute(module, *args):
    print(time.ctime(),module,*args,flush=True)
    subprocess.run([sys.executable,"-u","-m","experiments."+module,*args],check=True)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    if not (OUT/"grid.csv").exists():
        execute("stage25")
    if not (OUT/"blocks/ready").exists():
        execute("stage25_data")
    if not (OUT/"yeti65.parquet").exists():
        execute("stage25_check")
    import torch
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        execute("stage25_train","--device",device)
    except subprocess.CalledProcessError:
        if device=="cpu":
            raise
        execute("stage25_train","--device","cpu")
    execute("stage25_report")
    print(time.ctime(),"Готовы все варианты",flush=True)


if __name__=="__main__":
    main()
