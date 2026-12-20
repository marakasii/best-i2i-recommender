#!/bin/sh
# Запуск из корня проекта. При сбое базового обучения второй прогон не стартует.
set -eu
pid=${1:?Передай PID базового обучения}
root=artifacts/experiments
while kill -0 "$pid" 2>/dev/null; do
    sleep 10
done
test -s "$root/pairlogit-3/result.json" || { echo "Нет результатов 10.1"; exit 1; }
exec .venv/bin/python -u -m experiments.ranker --extra
