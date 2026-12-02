# Эксперимент с LoRA на татарском

Нижняя и верхняя LoRA обучаются на одинаковом числе параметров и на одних и тех же пакетах при каждом seed. Общая исходная модель обучена на русской части SIB-200. Вариант LoRA во всех блоках распределяет тот же бюджет при меньшем ранге. Основная метрика — парная разница татарского macro-F1 «верхние блоки минус нижние».

## Повторение

Среда использует Python 3.12, MLX и Metal на Apple Silicon. Точные версии библиотек указаны в `environment.txt`.
Запускайте команды из каталога репозитория статьи.

~~~bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r experiments/tatar_lora/environment.txt
HF_HUB_DISABLE_XET=1 .venv/bin/python experiments/tatar_lora/download.py --root .runs/tatar-lora
.venv/bin/python experiments/tatar_lora/prepare.py --root .runs/tatar-lora
.venv/bin/python experiments/tatar_lora/train.py --root .runs/tatar-lora source
.venv/bin/python experiments/tatar_lora/run.py --root .runs/tatar-lora pilot
.venv/bin/python experiments/tatar_lora/run.py --root .runs/tatar-lora main
.venv/bin/python experiments/tatar_lora/evaluate.py --root .runs/tatar-lora
~~~

Подготовка читает тексты публичных наборов и сохраняет метки только для русских train и validation. Итоговый скрипт открывает тестовые метки после проверки всех запусков и хешей. Версии данных, правила фильтрации и размеры выборок записываются в манифест. При возобновлении адаптации загружаются веса и состояние оптимизатора с последнего сохранённого шага.

В каталоге результатов находятся сводка, конфигурация серии и предсказания по идентификаторам SIB-200. Сырые исходные корпуса скачиваются отдельно.
