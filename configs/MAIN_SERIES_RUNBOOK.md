# Исполняемый комплект основной серии (Runbook)

Документ фиксирует воспроизводимый порядок запуска основной факторной серии
(протокол, §7.6–§7.9, §8), структуру 105 обучений, списки сидов, правило сохранения
последнего чекпойнта и привязку каждой обученной единицы к SHA-256 конкретной модели.

## 1. Фиксация кода и конфигурации

- Конфигурация основной серии: `configs/main_series.json`
- Предсерийная проба бюджета: `configs/budget_probe_plan.json`
- Режим работы `train`: по умолчанию `experiments.main_series train` **отклоняет запуск при
  наличии незафиксированных изменений в git** (`dirty=True`) и записывает точный `HEAD` коммита
  и `config_sha256` в `manifest.json` и каждый `summary.json`.
- Перед запуском основной серии фиксируется чистый коммит (и аннотированный тег, например
  `main-series-launch`), проверяемый командой:

```bash
git rev-parse HEAD && git status --short
python -m experiments.main_series plan --config configs/main_series.json --out runs/main_series/plan
```

## 2. Каталог 105 обучений и структура сидов

- Сиды инициализации сети и буфера (табл. 5): `42, 101, 2024, 777, 999` (5 единиц на ячейку).
- Плотности: `D ∈ {10, 25, 40}`; уровни фильтра: `ρ ∈ {0.1, 0.2, 0.4, 0.6, 1.0}` с
  (`{0.4, 0.6, 1.0}` — область `ρ ≥ τ_eff` для H2/H3; `{0.6, 1.0}` — первичные H1a IUT;
  `{0.1, 0.2}` — только описательно).
- Состав 105 запусков обучения (по `budget_steps = 100 000` шагов решений каждый):
  - **Baseline 1 (`arm = B1`, `run_index = 0..14`, 15 запусков):** `D ∈ {10, 25, 40} × 5` сидов,
    без фильтра, награда `R_v`, `model_id = B1:{D}:{seed}`, `checkpoint_path = models/B1_D{D}_s{seed}/final_model.npz`.
    В **Режиме А** (`mode = A`, `unit = A:{D}:{seed}`, отображение очереди `obs_mode_a = True`)
    **один и тот же чекпойнт** `B1:{D}:{seed}` (и один и тот же `model_sha256`) используется при
    всех предусмотренных `ρ ∈ {0.1, 0.2, 0.4, 0.6, 1.0}` с для данной пары `(D, seed)`.
  - **Proposed / Режим Б (`arm = B`, `run_index = 15..89`, 75 запусков):** отдельный независимый
    запуск для каждой комбинации `(D, ρ, seed)`, фильтр `MAIN_SERIES`, награда `R_v`,
    `unit = model_id = B:{D}:{rho}:{seed}`, `checkpoint_path = models/B_D{D}_rho{rho}_s{seed}/final_model.npz`.
    У каждой комбинации `(D, ρ, seed)` — собственный файл чекпойнта и собственный уникальный `model_sha256`.
  - **Baseline 2 (`arm = B2`, `run_index = 90..104`, 15 запусков):** `D ∈ {10, 25, 40} × 5` сидов,
    без фильтра, награда `R_RS`, `unit = model_id = B2:{D}:{seed}`,
    `checkpoint_path = models/B2_D{D}_s{seed}/final_model.npz`.

- Непересекающиеся диапазоны `episode_seed`:
  - **Обучение основной серии:** `1 000 000 + run_index * 100 000` (блок по 100 000 уникальных
    сидов на запуск, диапазон `1 000 000..11 499 999`; сиды внутри запуска не зацикливаются).
  - **Валидация (`S_conv`):** `10 000..10 019` (20 фиксированных сценариев каждые 5000 шагов, `ε = 0`, `exact_step = True`).
  - **Dev:** `20 000..20 499` (500 эпизодов на плотность).
  - **Тест (назначенные эпизоды, зафиксированы до открытия `test`):** `100 000..100 999`
    (1000 назначенных эпизодов для Режима А, Режима Б и Baseline 1) и `100 000..101 499`
    (1500 назначенных эпизодов для Baseline 2).
  - **Пилот:** `900 000..900 303`.
  - **Предсерийная проба бюджета 100k:** `20 000 000..20 499 999` (5 блоков по 100 000 сидов).

## 3. Правило сохранения последнего чекпойнта и манифест весов

- Правило: `checkpoint_rule = "last_checkpoint_exact_budget_no_val_selection"`.
- Каждый запуск обучения останавливается строго на `agent.steps == budget_steps` (последний
  эпизод ограничивается через `run_episode(..., max_steps = budget_steps - agent.steps)`,
  перелёт шагов исключён даже на эпизодах Baseline 1/2 переменной длины).
- Промежуточные валидационные прогоны (`5 000, 10 000, ..., 100 000`) **не сохраняют и не
  отбирают веса**; сохраняется исключительно последний чекпойнт `final_model.npz` на шаге
  `budget_steps`.
- Сразу после сохранения вычисляются и записываются в `manifest.json` и `models_manifest.csv`:
  - `model_sha256` — SHA-256 файла `final_model.npz`;
  - `weights_sha256` — детерминированный SHA-256 тензоров весов Q-сети (`q0..qN`, `<f8`).
- На этапах `eval-dev` и `eval-test` перед загрузкой каждого `.npz` сверяются оба хэша с
  `manifest.json`, а в каждую строку выходной таблицы эпизодов (`dev_episodes.csv`,
  `test_episodes.csv`) пишутся `model_id`, `checkpoint_path`, `model_sha256` и `weights_sha256`.
- Валидатор `analysis/design.py:validate_model_manifest` (вызывается в `analysis.run --config ... --manifest ... --verify-checkpoints`)
  подтверждает и выводит в `analysis.md` / `analysis.json` по-единичную таблицу `unit ↔ model_id ↔ model_sha256 ↔ weights_sha256`:
  1. строгую биекцию `unit ↔ model_sha256` и уникальность тензорного хэша `weights_sha256` по всем обученным моделям (исключает повторное использование весов под разными `.npz`-файлами);
  2. тождественность файла чекпойнта, `model_sha256` и `weights_sha256` Режима А (`arm = B1`, `rho_train = None`)
     при всех `ρ` внутри `(D, seed)` (и в сопутствующей таблице неэкранированного Baseline 1 `--b1-out`);
  3. уникальность запуска, файла чекпойнта, `model_sha256` и `weights_sha256` Режима Б (`arm = B`, `rho_train = ρ`)
     для каждой комбинации `(D, ρ, seed)` с каноническим форматом `B_D{D}_rho{rho}_s{seed}` (`rho ∈ {0.1, 0.2, 0.4, 0.6, 1.0}`);
  4. единый для всего манифеста `budget_steps` (запрет выборочного увеличения бюджета), точное завершение `actual_steps == budget_steps`, `checkpoint_rule`, полноту манифеста, совпадение `config_sha256` с `configs/main_series.json`, отсутствие выхода `checkpoint_path` за пределы `run_root` и перехэширование как файлов `.npz`, так и тензоров `q0..qN` на диске.

## 4. Команды запуска (полный цикл)

Все команды выполняются из корня репозитория `rss-shield-highway` при активированном `.venv`
(на macOS долгие расчёты запускаются под `caffeinate -i`):

```bash
# 0. Обязательная верификация фильтра и ускорителя (до обучения)
PYTHON=.venv/bin/python ./run_all.sh
.venv/bin/python -m pytest -q sim/test_fast_road.py
.venv/bin/python sim/bench.py fast 40

# 1. Аудит стартовых состояний dev и пересчёт мощности H1a / H1b (до открытия test)
.venv/bin/python -m experiments.main_series audit-dev-starts \
    --config configs/main_series.json --out runs/dev_start_audit --workers 12
.venv/bin/python -m analysis.power --config configs/main_series.json \
    --starts runs/dev_start_audit/dev_start_states.csv \
    --out runs/dev_start_audit/dev_power.md

# 2. Предсерийный пробный запуск 100 000 шагов (ворота достаточности бюджета, до основной серии)
caffeinate -i .venv/bin/python -m experiments.main_series budget-probe \
    --plan configs/budget_probe_plan.json --out runs/budget_probe_100k --workers 5

# 3. Фиксация каталога 105 запусков и обучение основной серии (с поддержкой дозапуска)
.venv/bin/python -m experiments.main_series plan --config configs/main_series.json --out runs/main_series/plan
caffeinate -i .venv/bin/python -m experiments.main_series train \
    --config configs/main_series.json --out runs/main_series --workers 12

# 4. Оценка на dev (A, B, B2 + сопутствующий неэкранированный Baseline 1 для аудита) и заморозка ρ*(D) строго на dev
caffeinate -i .venv/bin/python -m experiments.main_series eval-dev \
    --config configs/main_series.json --run-root runs/main_series \
    --out runs/main_series/dev/dev_episodes.csv \
    --b1-out runs/main_series/dev/baseline1_episodes.csv
.venv/bin/python -m experiments.main_series select-rho \
    --config configs/main_series.json \
    --dev-episodes runs/main_series/dev/dev_episodes.csv \
    --out runs/main_series/dev

# 5. Однократная оценка на test (187 500 эпизодов: 75k A + 75k B + 22.5k B2 + 15k неэкранированный B1;
#    только после фиксации manifest.json и selected_rho.json)
caffeinate -i .venv/bin/python -m experiments.main_series eval-test \
    --config configs/main_series.json --run-root runs/main_series \
    --out runs/main_series/test/test_episodes.csv \
    --b1-out runs/main_series/test/baseline1_episodes.csv

# 6. Подтверждающий статистический анализ H1–H3 + отдельная оценка перенесённого ρ*_dev(D)
.venv/bin/python -m analysis.run \
    --episodes runs/main_series/test/test_episodes.csv \
    --out runs/main_series/test/stats \
    --config configs/main_series.json \
    --manifest runs/main_series/manifest.json \
    --run-root runs/main_series \
    --verify-checkpoints \
    --selected-rho runs/main_series/dev/selected_rho.json \
    --design main --boot 1000 --boot-sens 2000 --boot-diff 10000
```
