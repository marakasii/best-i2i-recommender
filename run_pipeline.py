"""Запуск из корня проекта. По умолчанию нужен явный выбор режима."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)


def sample(root):
    import pandas as pd
    import pyarrow.parquet as pq
    folder = root / "sample"
    folder.mkdir(exist_ok=True)
    if not (folder / "catalog.parquet").exists():
        parts = []
        for batch in pq.ParquetFile("public_dataset/history.parquet").iter_batches(batch_size=250_000):
            # Оставляем историю каждого двухсотого покупателя по остатку ID.
            chunk = batch.to_pandas()
            parts.append(chunk.loc[chunk.user_id % 200 == 0])
        events = pd.concat(parts, ignore_index=True)
        catalog = pd.read_parquet("public_dataset/catalog.parquet")
        events.to_parquet(folder / "history.parquet", index=False)
        catalog.loc[catalog.item_id.isin(events.item_id)].to_parquet(folder / "catalog.tmp", index=False)
        (folder / "catalog.tmp").replace(folder / "catalog.parquet")
    from src import data
    data.DATA_DIR = folder


def worker(root, job, smoke, check):
    if job.startswith("day"):
        if smoke:
            sample(root)
        from src.ranking_build import build
        build(root / job, int(job[3:]), smoke, check)
    else:
        from src.ranking_train import train
        name, count = job.split("-")
        train(root, name, int(count), smoke, check)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="малая проверка")
    mode.add_argument("--full", action="store_true", help="полный прогон")
    parser.add_argument("--time-limit", type=float, help="минуты до остановки")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--memory-gb", type=float, default=9, help="лимит RSS при обучении на трёх срезах")
    args = parser.parse_args()
    if args.worker:
        def check():
            if time.time() >= float(os.environ["RANK_DEADLINE"]):
                sys.exit(75)
        try:
            worker(Path(os.environ["RANK_ROOT"]), args.worker, args.smoke, check)
        except MemoryError:
            sys.exit(76)
        return
    if args.memory_gb <= 0 or (args.time_limit is not None and args.time_limit <= 0):
        parser.error("Лимиты должны быть положительными")
    deadline = time.time() + args.time_limit * 60 if args.time_limit else float("inf")
    mode = "--smoke" if args.smoke else "--full"
    root = Path("artifacts/ranking") / ("smoke_users" if args.smoke else "full")
    root.mkdir(exist_ok=True, parents=True)
    lock = (root / "lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("Этот режим уже запущен в другом процессе.")
    files = list(Path("public_dataset").glob("*.parquet"))
    if args.full:
        files += [Path("artifacts/corpus/5.4.kv"), Path("artifacts/corpus/5.4.kv.vectors.npy")]
    signature = {str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in files}
    signature["pipeline"] = hashlib.sha256(b"".join(
        path.read_bytes() for path in sorted(Path("src").glob("*.py"))
    )).hexdigest()
    manifest = root / "inputs.json"
    if manifest.exists() and json.loads(manifest.read_text()) != signature:
        sys.exit("Входные данные изменились. Перенеси старую папку запуска в архив.")
    if not manifest.exists():
        tmp = manifest.with_suffix(".tmp")
        tmp.write_text(json.dumps(signature))
        tmp.replace(manifest)
    os.environ.update(RANK_ROOT=str(root.resolve()), RANK_DEADLINE=str(deadline))
    from src.ranking_config import EXPERIMENTS
    try:
        for day in (26, 27, 25, 24):
            if not (root / f"day{day}/files.txt").exists():
                run(root, mode, f"day{day}", deadline, args.memory_gb)
        count = 1 if (root / "fallback").exists() else 3
        for name in EXPERIMENTS:
            if (root / f"{name}-3/result.json").exists():
                continue
            if count == 3 and not run(root, mode, f"{name}-3", deadline, args.memory_gb):
                count = 1
                (root / "fallback").touch()
                print("Лимит памяти. Переход на день 26.", flush=True)
            if count == 1 and not (root / f"{name}-1/result.json").exists():
                run(root, mode, f"{name}-1", deadline, args.memory_gb)
        import pandas as pd
        table = pd.DataFrame([json.loads(f.read_text()) for f in sorted(root.glob("*/result.json"))])
        table.to_csv(root / "metrics.csv", index=False)
        print(table.to_string(index=False))
    except (KeyboardInterrupt, TimeoutError):
        print("Пауза. Повтори команду для продолжения с последнего сохранения.")


def run(root, mode, job, deadline, memory):
    if time.time() >= deadline:
        raise TimeoutError
    log = root / f"{job}.log"
    print(time.strftime("%H:%M:%S"), job, log, flush=True)
    with log.open("ab") as stream, log.open("r", errors="replace") as progress:
        progress.seek(0, 2)
        heartbeat = time.monotonic()
        process = subprocess.Popen([sys.executable, "-u", __file__, mode, "--worker", job],
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                update = progress.read()
                if update:
                    print(update, end="", flush=True)
                    heartbeat = time.monotonic()
                elif time.monotonic() - heartbeat >= 60:
                    print(time.strftime("%H:%M:%S"), job, "выполняется", flush=True)
                    heartbeat = time.monotonic()
                if time.time() >= deadline:
                    raise TimeoutError
                if job.endswith("-3"):
                    rss = subprocess.run(["ps", "-o", "rss=", "-p", str(process.pid)],
                                         capture_output=True, text=True).stdout.strip()
                    if rss and int(rss) > memory * 2**20:
                        return False
                time.sleep(1)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        progress_tail = progress.read()
    if process.returncode == 75:
        raise TimeoutError
    if process.returncode:
        tail = log.read_text(errors="replace")[-2000:]
        if job.endswith("-3") and (process.returncode in (76, -signal.SIGKILL)
                                  or "out of memory" in tail.lower() or "bad_alloc" in tail):
            return False
        sys.exit(tail)
    print(progress_tail, end="", flush=True)
    return True


if __name__ == "__main__":
    main()
