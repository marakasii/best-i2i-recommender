"""Ночной запуск из корня проекта. Повторный запуск пропускает готовые блоки."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

OUT = Path("artifacts/experiments/stage12")


def run(module, *args):
    print(time.ctime(), module, *args, flush=True)
    subprocess.run([sys.executable,"-u","-m","experiments.stage12_"+module,*args],check=True)


def prepare(day):
    run("sources",str(day))
    run("rows",str(day))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--one",action="store_true")
    parser.add_argument("--wait-pid",type=int)
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"night.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.wait_pid:
            print("Ожидание подготовки дня 26, PID",args.wait_pid)
            while True:
                try:
                    os.kill(args.wait_pid,0)
                except ProcessLookupError:
                    break
                time.sleep(10)
        prepare(26)
        prepare(27)
        if args.one:
            run("train","one")
            return
        try:
            prepare(25)
            prepare(24)
            run("train","full")
        except subprocess.CalledProcessError as e:
            print("Ошибка полного запуска",e,"Запасной вариант на одном срезе")
            run("train","one")
            raise
        print(time.ctime(),"Полный прогон завершён")


if __name__=="__main__":
    main()
