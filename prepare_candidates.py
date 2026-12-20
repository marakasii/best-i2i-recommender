"""16.4–16.5. Последовательный запуск на Mac с возобновлением после остановки."""
import argparse
import fcntl
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("artifacts/inference/day28")
STAGES = ("original", "typed", "split", "generate", "pack")


def run(stage):
    from inference.data import initialize
    q = initialize()
    if not (ROOT/"ready").exists():
        raise RuntimeError("Нужны статистики prepare_inference.py")
    if stage in ("original", "typed"):
        from src.ranking_build import corpus, train_vectors
        if not any((ROOT / stage / name).exists() for name in ("vectors.kv", "vectors.kv.txt")):
            if not (ROOT/f"{stage}.txt").exists():
                print("Сборка корпуса", stage, flush=True)
                corpus(ROOT, 0, stage)
            train_vectors(ROOT, stage, False, lambda: None)
    else:
        from inference import candidates
        getattr(candidates, stage)(q)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, help="Выполнить только один этап")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT/"generate.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for job in ("stage13_rank", "stage14"):
            path = Path("artifacts/experiments")/job/"run.lock"
            if path.exists():
                print(time.ctime(), "Ожидание завершения", job, flush=True)
                with path.open("r") as other:
                    fcntl.flock(other, fcntl.LOCK_SH)
        for stage in ([args.stage] if args.stage else STAGES):
            if shutil.disk_usage(ROOT).free < 8 * 2**30:
                raise RuntimeError("Осталось меньше 8 ГиБ. Освободи место и повтори запуск")
            print(time.ctime(), "Начало", stage, flush=True)
            # У каждого этапа отдельный процесс, чтобы вернуть всю память системе.
            subprocess.run([sys.executable, "-u", "-c",
                            "from prepare_candidates import run; import sys; run(sys.argv[1])",
                            stage], check=True)
            print(time.ctime(), "Готово", stage, flush=True)


if __name__ == "__main__":
    main()
