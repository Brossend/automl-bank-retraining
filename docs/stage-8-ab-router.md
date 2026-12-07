# Этап 8. Flask REST API для A/B-маршрутизации моделей

В этапе 13 добавлены [динамические доли и журнал входных признаков](stage-13-final-audit.md).
Ниже описана исходная реализация этапа 8.

## Архитектура и переиспользование модулей

Flask A/B Router (`http://127.0.0.1:8000`) обеспечивает детерминированное распределение
запросов между Production-моделью **A** (`ExtraTreesClassifier`, v1, `@champion`) и
Staging-моделью **B** (`LightGBM`, v2, `@challenger`) в рамках модели
`bank-marketing-response` без изменения её версий, стадий, алиасов и артефактов.

Разделение ответственности:

- [config/ab_router.json](../config/ab_router.json) — параметры HTTP-сервера, путь SQLite
  (`.runtime/ab/experiments.sqlite3`), MLflow Registry (`http://127.0.0.1:5000`),
  лимит тела запроса (`65536` байт), проверка топологии на `/predict` и шаблон
  протокола этапа 9.
- [src/ab_config.py](../src/ab_config.py) — строгая валидация `RouterSettings`,
  неизменяемая конфигурация `ExperimentConfig` с каноническим `config_fingerprint`,
  подготовка `ReleaseBinding` для последующего этапа 9 и черновик
  `evaluation_protocol_draft`.
- [src/ab_assignment.py](../src/ab_assignment.py) — воспроизводимая SHA-256 маршрутизация
  по 10 000 бакетам (`[0, 9999]`).
- [src/ab_store.py](../src/ab_store.py) — постоянное хранилище SQLite в режиме `WAL`
  (`experiments`, `assignments`, `predictions`, `request_failures`), транзакционная
  идемпотентность и детерминированный экспорт в CSV/JSON.
- [src/ab_models.py](../src/ab_models.py) — разрешение актуальной пары версий
  (`Production` + `Staging`), проверка сигнатуры, `data_fingerprint`, SHA-256 артефактов,
  `predict_proba` и порядка классов `(0, 1)`, кеш предзагруженных моделей `RouterModelCache`
  и контроль неизменности топологии Registry.
- [src/ab_service.py](../src/ab_service.py) — строгая валидация контракта `/predict`
  через [src/schema.py](../src/schema.py) (`prediction_frame`, 15 признаков без `duration`
  и `y`), расчёт предсказаний через [src/inference.py](../src/inference.py) и журналирование.
- [src/ab_api.py](../src/ab_api.py) — Flask application factory (`create_app`) и CLI запуска
  сервера (`debug=False`, `use_reloader=False`, `threaded=True`).
- [src/manage_ab.py](../src/manage_ab.py) — CLI управления A/B-экспериментами
  (`create-demo`, `show`, `activate`, `close`, `status`, `export`,
  `evaluation-draft`, `log-demo-mlflow`).
- [scripts/flask.sh](../scripts/flask.sh) — управление жизненным циклом фонового процесса
  Flask в WSL (`start`, `stop`, `status`) по аналогии с `scripts/mlflow.sh`.
- [tools/demo_ab_traffic.py](../tools/demo_ab_traffic.py) — выполнение демонстрационных
  сценариев 50/50 и 70/30, проверка идемпотентности, конфликтов, ошибок валидации,
  перезапуска сервиса, логирования в MLflow и построение графиков.

## Детерминированная маршрутизация и закрепление версий

Назначение группы вычисляется функцией `assign_group` детерминированно без `random`:

1. Формируется строка `"{experiment_id}\0{assignment_seed}\0{assignment_unit_id}"` в UTF-8.
2. Вычисляется `SHA-256`; первые 8 байт интерпретируются как big-endian `uint64` по модулю
   `10 000`, давая `bucket` в диапазоне `[0, 9999]`.
3. Граница отсечения `cutoff = traffic_weight_a * 100`: при `bucket < cutoff` запрос
   идёт в группу **A**, иначе в группу **B**.

В конфигурации эксперимента жёстко фиксируются числовые версии (`"1"` и `"2"`), их
`run_id`, SHA-256 `model.pkl`, `data_fingerprint`, `training_fingerprint`,
`schema_version="1.0.0"`, `positive_class=1`, `threshold=0.5`, веса трафика и
`assignment_seed=42`. При старте Flask и при запросах модели не перезагружаются на каждый
запрос и не обращаются к плавающим алиасам `champion`/`challenger` как к источнику инференса;
помимо этого `verify_registry_topology` проверяет, что в MLflow не изменились активные
версии, их статус `READY` и алиасы (при дрейфе топологии роутер безопасно отклоняет
запросы с HTTP `503` без fallback).

## Хранилище SQLite и структура таблиц

База `.runtime/ab/experiments.sqlite3` открывается с `PRAGMA journal_mode=WAL`,
`PRAGMA synchronous=NORMAL`, `PRAGMA busy_timeout=5000` и `PRAGMA foreign_keys=ON`:

- `experiments` — неизменяемая конфигурация, `config_fingerprint`, статус
  (`created`, `active`, `closed`) и временные метки жизненного цикла.
- `assignments` — устойчивая фиксация `(experiment_id, assignment_unit_id)` -> группа и
  числовая версия модели.
- `predictions` — журнал ответов с уникальным индексом `(experiment_id, request_id)`,
  частичным уникальным индексом `(experiment_id, row_id)` при `row_id IS NOT NULL`,
  `input_fingerprint`, вероятностью положительного класса, бинарным прогнозом и серверной
  задержкой `latency_ms`.
- `request_failures` — журнал отклонённых и аварийных вызовов (`error_code`,
  `http_status`, `message`).

Повторный `POST /predict` с тем же `(experiment_id, request_id)`, `assignment_unit_id` и
`input_fingerprint` возвращает сохранённый ответ `200 OK` без повторного инференса и
без дублирования записи. Изменение признаков или `assignment_unit_id` под тем же
`request_id` (или повторный `row_id` с другим `request_id`) отклоняется с HTTP `409 Conflict`.

## HTTP-контракт и обработка ошибок

- `GET /health` — проверка процесса (`200`).
- `GET /ready` — проверка SQLite, активных экспериментов, кеша моделей и топологии MLflow
  (`200` или `503`).
- `GET /experiments/<experiment_id>` — публичная конфигурация и статус эксперимента (`200`,
  `404`, `422`).
- `GET /experiments/<experiment_id>/stats` — распределение по группам и версиям моделей,
  ошибки по кодам и статистика задержек (`200`, `404`).
- `POST /predict` — строго JSON (`Content-Type: application/json`, лимит `65536` байт):
  - `experiment_id`, `request_id`, `assignment_unit_id`, опциональный `row_id`, и объект
    `features` (ровно 15 признаков из `schema.json`; передача `duration`, `y`, отсутствующих
    признаков, нечисловых `age`/`balance`/`day`/`campaign`/`pdays`/`previous` или неизвестных
    категорий даёт `422`).
  - битый JSON или неверный `Content-Type` -> `400`;
  - превышение размера тела -> `413`;
  - несуществующий эксперимент -> `404`;
  - неактивный/закрытый эксперимент или конфликт `request_id`/`row_id` -> `409`;
  - недоступная модель или изменение топологии Registry -> `503` (без fallback с B на A).

## Результаты демонстрационных сценариев

Проверки выполнены без открытия `data/holdout/` на синтетическом потоке `tools/demo_ab_traffic.py`:

| Режим | Hash 10 000 (A / B) | HTTP 400 (A / B) | Версии в SQLite | Server latency `p50 / p95 / max` | Client HTTP `p50 / p95 / max` |
| --- | --- | --- | --- | --- | --- |
| `demo-50-50` | `49.42% / 50.58%` | `52.50% / 47.50%` | `v1: 211, v2: 191` | `26.00 / 61.63 / 175.07 ms` | `207.72 / 251.32 / 393.16 ms` |
| `demo-70-30` | `70.21% / 29.79%` | `65.00% / 35.00%` | `v1: 260, v2: 140` | `20.10 / 61.12 / 121.91 ms` | `201.53 / 268.74 / 453.16 ms` |

Агрегированные итоги демонстрации залогированы в MLflow-эксперимент
`bank-marketing-ab-router-demo` (`run_id` `1a7f1a15703f42f1bdfb604d2263c364` для `50/50`
и `fd6b986b4d83460784a678715d146bca` для `70/30`), а экспорт журналов в
`reports/ab/demo/demo-50-50/` и `reports/ab/demo/demo-70-30/` воспроизводим по SHA-256.
Сверка `registry_before.json` и `registry_after.json` подтвердила полную неизменность
Production v1 (`@champion`) и Staging v2 (`@challenger`).

## Ограничения текущей реализации и черновик протокола этапа 9

- Демонстрационный поток носит исключительно инфраструктурный характер: **выборка A/B Test
  в `data/holdout/` не открывалась**, статистическое сравнение качества не выполнялось, и
  текущий этап **не утверждает превосходство LightGBM над ExtraTrees**.
- Локальный Flask (`app.run(threaded=True)`) и SQLite подходят для односерверного учебного
  контура; для многопроцессного промышленного serving потребуются внешний WSGI/ASGI-сервер
  и внешняя СУБД с пулом соединений.
- Включённая опция `verify_topology_on_predict=true` добавляет синхронный сетевой запрос к
  MLflow на каждом `/predict` (около ~180 мс к `p50` клиентской задержки) ради гарантии
  немедленной остановки при изменении Registry.
- Подготовлен черновик конфигурации для этапа 9 (`reports/ab/demo/evaluation_protocol_draft.json`):
  `experiment_type="evaluation"`, `sample_size=6785`, `50/50`, `assignment_seed=42`,
  `assignment_unit="feature_group_id"`, `observation_unit="row_id"`, `primary_metric="f1"`,
  `fixed_horizon=true`, `early_stopping_allowed=false`. Активация `evaluation`-экспериментов
  на этапе 8 программно заблокирована до утверждения статистического протокола на этапе 9.
