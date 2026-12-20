"""Локальный прогон 13.2.1–13.4 на готовых весах. Запускать из корня проекта."""
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

OUT = Path("artifacts/experiments/stage13_rank")
LOCAL = Path("artifacts/transformer/recovered")


def run(*args):
    print(time.ctime(), *args, flush=True)
    subprocess.run([sys.executable, "-u", *args], check=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for day in ("26","27","25","24"):
            if not all((LOCAL/f"day{day}.{ext}").exists() for ext in ("json","parquet")):
                run("export_transformer.py","--checkpoint","best.pt","--out",str(LOCAL),"--days",day)
        if not (OUT/"items.npy").exists():
            run("-m","experiments.stage13_faiss","--embed",str(OUT/"items.tmp.npy"),"--days","24")
            (OUT/"items.tmp.npy").replace(OUT/"items.npy")
        for day in ("26","27","25","24"):
            run("-m","experiments.stage13_rows",day)
        failures = []
        for variant in ("scores","nine"):
            try:
                run("-m","experiments.stage13_train",variant,"full")
            except subprocess.CalledProcessError:
                failures.append(variant)
                print("Не завершён полный прогон",variant,flush=True)
                try:
                    run("-m","experiments.stage13_train",variant,"one")
                except subprocess.CalledProcessError:
                    print("Не завершён запасной прогон",variant,flush=True)
        if failures:
            raise RuntimeError(f"Проверить полные прогоны {failures}")
        print(time.ctime(),"Обе модели готовы")


if __name__=="__main__":
    main()
