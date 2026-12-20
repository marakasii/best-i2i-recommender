"""14.1. Два прогона на том же пуле, что и у модели E. На Mac запускаются по очереди."""
import fcntl
import subprocess
import sys
import time
from pathlib import Path

OUT = Path("artifacts/experiments/stage14")


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(time.ctime(),"Ожидание освобождения памяти после 13.3 и 13.4",flush=True)
        other = OUT.parent/"stage13_rank/run.lock"
        if other.exists():
            with other.open("a") as previous:
                fcntl.flock(previous,fcntl.LOCK_SH)
        subprocess.run([sys.executable,"-u","-m","experiments.stage14_features"],check=True)
        failures = []
        for name in ("relative","all"):
            print(time.ctime(),name,flush=True)
            result = subprocess.run([sys.executable,"-u","-m","experiments.stage14_train",name])
            if result.returncode:
                failures.append(name)
        if failures:
            raise RuntimeError(f"Проверить {failures}")
        print(time.ctime(),"Обе модели 14.1 готовы")


if __name__=="__main__":
    main()
