"""Очередь HNM после текущих экспериментов и сборки тестового пула."""
import csv
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("artifacts/experiments")
OUT = ROOT/"stage15"
MODES = ("random40","mix40","hard40","mix100","weight3","weight5")


def choose():
    path = OUT/"choice.json"
    if not path.exists():
        options = {"E":ROOT/"classifiers/full/E",
                   **{k:ROOT/"stage14/full"/k for k in ("relative","all")}}
        scores = {k:json.loads((p/"result.json").read_text())["NDCG@10"]
                  for k,p in options.items() if (p/"result.json").exists() and (p/"metrics.parquet").exists()}
        if "E" not in scores:
            raise RuntimeError("Нет базовой модели E")
        data = {"scores":scores,"variant":max(scores,key=scores.get)}
        path.with_suffix(".tmp").write_text(json.dumps(data,indent=2))
        path.with_suffix(".tmp").replace(path)
    return json.loads(path.read_text())


def report(choice):
    base = OUT/"full"/choice["variant"]
    rows = []
    for mode in MODES:
        path = base/mode/"result.json"
        if path.exists():
            rows.append({"mode":mode,**json.loads(path.read_text())})
    if not rows:
        return
    with (OUT/"comparison.tmp").open("w") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT/"comparison.tmp").replace(OUT/"comparison.csv")
    best = max(rows,key=lambda r:r["NDCG@10"])
    config = json.loads(Path("configs/E.json").read_text())
    if best["delta"]>0:
        config["model_dir"] = str(base/best["mode"])
    elif choice["variant"]!="E":
        config["model_dir"] = str(ROOT/"stage14/full"/choice["variant"])
    (OUT/"best.tmp").write_text(json.dumps(config,indent=2))
    (OUT/"best.tmp").replace(OUT/"best.json")


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for path in (ROOT/"stage13_rank/run.lock",ROOT/"stage14/run.lock",
                     Path("artifacts/inference/day28/generate.lock")):
            if path.exists():
                print(time.ctime(),"Ожидание",path,flush=True)
                with path.open("r") as other:
                    fcntl.flock(other,fcntl.LOCK_SH)
        choice = choose()
        print(time.ctime(),choice,flush=True)
        failed = []
        for mode in ("random40","25","26",*MODES[1:]):
            if mode in ("25","26") and (OUT/"oof"/f"day{mode}"/"count").exists():
                continue
            if mode in MODES[1:] and any(d in failed for d in ("25","26")):
                break
            print(time.ctime(),"Запуск",mode,flush=True)
            result = subprocess.run([sys.executable,"-u","-m","experiments.stage15_train",choice["variant"],mode])
            if result.returncode:
                failed.append(mode)
                print("Ошибка",mode,result.returncode,flush=True)
            report(choice)
        if failed:
            raise RuntimeError(f"Проверить запуски {failed}")
        print(time.ctime(),"Готовы все шесть вариантов",flush=True)


if __name__=="__main__":
    main()
