# Воспроизведение Yeti65

[Основной запуск](../README.md) выполняется из корня репозитория. Все команды ниже используют окружение из `solution/requirements.txt`. Для исследования моделей есть [отдельная инструкция](../docs/reproduction.md).

| Шаг | Что происходит |
|---|---|
| [reproduce.py](reproduce.py) | Загрузка и проверка [фиксированного комплекта весов](weights/yeti65.json) |
| [prepare_inference.py](../prepare_inference.py) | Подготовка запросов, истории и статистики до момента отсечения |
| [prepare_candidates.py](../prepare_candidates.py) | Подготовка блоков кандидатов, из которых Yeti65 использует пять источников |
| [predict.py](../predict.py) | Расчёт оценок и запись двух CSV в `results/yeti65/` |
| [check_submission.py](check_submission.py) | Сравнение с эталонами и проверка формата, группы, каталога, якоря и контактов |

## Если веса уже скачаны

В каталоге должны лежать файлы из [GitHub Releases](https://github.com/marakasii/best-i2i-recommender/releases/tag/yeti65-weights) с исходными именами по SHA-256.

```bash
python solution/reproduce.py --weights /path/to/weights
```

При повторном запуске используются готовые части подготовки и кандидаты. Оценки всегда пересчитываются. При смене исходных данных нужна чистая копия. Эталонные CSV в корне используются только для сверки после расчёта.

## Проверка без повторного ранжирования

Выполнить после расчёта в той же копии, где сохранились данные для проверки ограничений.

```bash
python -m solution.check_submission results/yeti65
```

Чтобы независимо сравнить две выдачи, можно задать второй путь через `--output results/repeat` и выполнить `python -m inference.verify results/yeti65 results/repeat`.

## Исследовательские варианты

Для `--model extra75`, `--model yeti28` и `--model yeti31` нужен свой локальный комплект через `--weights`. Публичный комплект относится только к Yeti65. [Сравнение моделей](../docs/experiments.md).
