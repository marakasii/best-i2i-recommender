# Исследования

Для локальных ноутбуков подойдёт запуск из корня проекта или из папки ноутбука. Первая ячейка находит корень, чтобы импорты и пути к данным работали одинаково. Ноутбуки с суффиксом `_colab` запускаются отдельно в Colab по инструкции внутри.

Для части экспериментов нужны результаты предыдущих запусков. Порядок подготовки описан в [инструкции](../docs/reproduction.md), выводы — в [карте экспериментов](../docs/experiments.md). Чтобы получить CSV, запускать исследования не требуется.

## Базовые модели

- [DecayPop — первый бейзлайн](01_baselines/decaypop.ipynb)
- [Item2Vec по опорному объявлению и истории покупателя](01_baselines/item2vec.ipynb)

## Генерация кандидатов

- [2. Повторные рекомендации](02_candidate_generation/repeat_history.ipynb)
- [3. Co-visitation — какие связи между объявлениями видны в истории](02_candidate_generation/covisitation.ipynb)
- [4. RRF — как собрать одну сотню из трёх списков](02_candidate_generation/rrf.ipynb)
- [5. Item2Vec — что изменится, если собрать корпус по-другому](02_candidate_generation/item2vec_corpus.ipynb)
- [6.0. Сколько целей доступно CatBoost](02_candidate_generation/candidate_pool.ipynb)

## Признаки, ранжирование и анализ ошибок

- [Признаки для CatBoost](03_ranking/ranking_features.ipynb)
- [7. Где теряются релевантные объявления](03_ranking/error_analysis.ipynb)
- [8.2–8.3. В каких микрокатегориях покупатели ведут себя похоже?](03_ranking/category_profiles.ipynb)
- [9.3–9.5. Можно ли найти объявление без единого события?](03_ranking/cold_geo.ipynb)
- [14.1. Что означают пять просмотров](03_ranking/behavior.ipynb)
- [15.1. Какие объявления мешают целям попасть в десятку?](03_ranking/hard_negatives.ipynb)
- [17. Что использует CatBoost и помогут ли другие модели?](03_ranking/model_analysis.ipynb)

## Трансформер

Ноутбуки этапов 11 и 13 сохранены как отчёты. Для их полного перезапуска нужны учебный код NeuralRec и модули первого трансформера, которые не распространяются в этой версии. Итоговый Yeti65 от них не зависит.

- [11.1–11.2. Как из лога получается запрос к трансформеру](04_transformer/transformer_data.ipynb)
- [11.3–11.7. От одного запроса до сотни кандидатов](04_transformer/transformer.ipynb)
- [11.8. Обучение I2I Transformer на одной T4](04_transformer/transformer_colab.ipynb)
- [13. Что Transformer добавляет к восьми источникам](04_transformer/transformer_overlap.ipynb)

## Нейросетевые ранжировщики и ансамбли

- [23. MLP для ранжирования объявлений](05_ensembles/mlp_colab.ipynb)
- [23.6–23.7 на CPU · Residual MLP + CatBoost](05_ensembles/mlp_blend_cpu.ipynb)

## Контекстное ранжирование

- [33. Transformer над сотней и историей покупателя](06_context/stage33_colab.ipynb). Отдельное исследование на GPU, для воспроизведения Yeti65 и Yeti31 оно не требуется.
- [34. Усреднение по seed, DCNv2 и поправка к ранжированию](06_context/stage34_colab.ipynb). Нужны оба архива этапов 33 и 34.
