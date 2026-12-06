# Этап 7. Оркестрация переобучения в Apache Airflow

## Архитектура и разделение окружений

Оркестрация объединяет мониторинг Data Drift (этап 4), воспроизводимое переобучение
PyCaret (этап 5) и управление версиями в MLflow Model Registry (этап 6) через
раздельные окружения в WSL (Python `3.11.18`):

- **Окружение Airflow** (`/home/bross/.automl-bank-stage1/airflow`, `apache-airflow==2.11.2`,
  официальные constraints Python `3.11`) — отвечает только за расписание, ветвление,
  XCom-метаданные и управление запусками.
- **Окружение ML** (`/home/bross/.automl-bank-stage1/ml`, `pycaret==3.3.2`,
  `mlflow==2.17.2`) — запускается дочерними процессами через `subprocess.run(..., shell=False)`.
- **Разделение слоёв кода:**
  - [config/airflow.json](../config/airflow.json) — расписание, таймауты, допустимые
    сценарии, ожидаемые версии и конфигурация изолированных целевых сред (`workspace` и `demo`).
  - [orchestration/config.py](../orchestration/config.py) — загрузка и строгая валидация
    конфигурации и интерпретатора ML Python.
  - [orchestration/contracts.py](../orchestration/contracts.py) — детерминированная
    генерация идентификаторов (`pipeline_run_id`, `check_id`, `retraining_id`), проверка
    безопасности аргументов CLI, компактного XCom-контракта (до 32 КиБ) и сборка
    атомарного итогового отчёта запуска.
  - [orchestration/tasks.py](../orchestration/tasks.py) — адаптеры для задач DAG без
    импорта `pycaret`, `lightgbm`, `sklearn`, `pandas`, `mlflow` и `numpy`.
  - [orchestration/demo.py](../orchestration/demo.py) — инициализация и управление
    изолированным демонстрационным контуром на порту `5001`.
  - [dags/bank_marketing_retraining.py](../dags/bank_marketing_retraining.py) — описание
    DAG `bank_marketing_retraining`.
  - [scripts/airflow.sh](../scripts/airflow.sh) — управление локальной службой Airflow
    (`init`, `start`, `stop`, `status`).

Использованы уже проверенные существующие окружения `/home/bross/.automl-bank-stage1/airflow`
и `/home/bross/.automl-bank-stage1/ml` без повторного разворачивания тяжёлых ML-зависимостей
и дублирования виртуальных окружений; в `scripts/airflow.sh` и `orchestration/config.py`
поддержано переопределение через `AIRFLOW_PYTHON` / `ML_PYTHON` и `.venv-*`.

## Конфигурация Airflow и расписание

- `AIRFLOW_HOME`: `.runtime/airflow`
- База метаданных: SQLite (`.runtime/airflow/airflow.db`), `load_examples=false`
- Исполнитель: `SequentialExecutor`, `parallelism=1`, `max_active_tasks_per_dag=1`
- Веб-сервер: `http://127.0.0.1:8080`, `workers=1`; секреты (`FERNET_KEY`, `SECRET_KEY`,
  `admin_password`) генерируются локально при `init` в `.runtime/airflow/` с правами `600`
  и не публикуются в Git.
- DAG ID: `bank_marketing_retraining`
- Расписание: `0 3 * * *` (UTC), фиксированный `start_date = 2026-12-01T03:00:00+00:00`,
  `catchup=false`, `max_active_runs=1`, `dagrun_timeout=1800` с, `execution_timeout=900` с.
- Параметры (`Param` с ограниченным `enum`):
  - `scenario`: `no_drift` (по умолчанию) или `contact_drift`
  - `target`: `workspace` (по умолчанию, MLflow `:5000`) или `demo` (изолированный MLflow `:5001`)

**Ограничение учебного запуска:** плановый запуск ежедневно проверяет исторически
подготовленное окно `no_drift` (replay), а не реальные поступающие банковские звонки.

## Структура DAG, ветвление и контракты XCom

```text
preflight_checks -> monitor_drift -> evaluate_drift_branch
  ├── [no_drift] -> record_no_drift ----------------------------\
  ├── [awaiting_ab] -> record_awaiting_ab ----------------------\
  └── [drift_detected] -> train_candidate -> validate_candidate -> finalize_report
        ├── [eligible] -> register_candidate -------------------/
        └── [rejected] -> record_candidate_rejected ------------/
```

1. `preflight_checks` — проверяет доступность ML Python, версий (`3.11.18`, `2.17.2`,
   `3.3.2`), `/health` MLflow, конфигов, подготовленных окон развития (без чтения
   `data/holdout`), `data_fingerprint`, отсутствие незавершённых lifecycle-операций,
   согласованность `Production`/`champion` (при отсутствии Production завершается
   ошибкой без автообучения baseline) и `Staging`/`challenger`.
2. `monitor_drift` — вызывает `src.monitor_drift check <scenario>` с передачей
   `--decision-out` в каталог текущего запуска `reports/airflow/runs/<pipeline_run_id>/decision.json`,
   проверяет код выхода, `check_id`, `scenario`, допустимый статус (`ok_no_drift` /
   `ok_drift`), `dataset_fingerprint` и `current_window_fingerprint`.
3. `evaluate_drift_branch` — переводит задачи обучения и регистрации в `skipped` при
   `no_drift`; при наличии валидного `Staging` от **другого** цикла переводит поток в
   `record_awaiting_ab` без запуска AutoML; если `Staging` принадлежит **текущему**
   `retraining_id` (частичный повтор этого же DAG Run), безопасно продолжает цикл.
4. `train_candidate` — вызывает `src.train_candidate` с `--decision-file`, проверяет
   `execution_result.json`, `completed.json`, совпадение `current_window_fingerprint` и
   неизменность `Production`.
5. `validate_candidate` — отдельная видимая задача проверки допуска через
   `src.manage_registry review-candidate`: при невыполнении критериев направляет поток в
   `record_candidate_rejected` (успешное бизнес-завершение без регистрации), при
   повреждённой квитанции или расхождении метрик падает с ошибкой.
6. `register_candidate` — вызывает `src.manage_registry register-candidate`, проверяет
   stdout и неизменяемую квитанцию `reports/registry/registration/<operation_id>.json`,
   подтверждает сохранность `Production`/`champion`, статус `READY`, `Staging` и
   `challenger` новой версии.
7. `finalize_report` (`trigger_rule="none_failed_min_one_success"`) — собирает
   финальный отчёт `report.json` только при отсутствии реальных ошибок. При падении любой
   задачи `finalize_report` получает `upstream_failed`, DAG Run завершается `failed`, а
   отчёт об ошибке записывается атомарно через `on_failure_callback`.

Через XCom передаются только компактные словари (идентификаторы, статусы, fingerprints,
номер версии, пути к проверенным отчётам) без DataFrame, массивов и весов моделей.

## Обработка ошибок, retry, идемпотентность и конкурентность

- **Детерминированные ошибки** конфигурации, отсутствующего baseline, конфликтующих
  стадий/алиасов и нарушения целостности (`FatalOrchestrationError`) преобразуются в
  `AirflowFailException` и не уходят в бесконечные повторы.
- **Инфраструктурные/процессные ошибки** (`TransientOrchestrationError`, например
  повреждённая входная фикстура мониторинга или сбой процесса) вызывают `retries=1` с
  задержкой `retry_delay=15` с.
- **Идемпотентные идентификаторы:** `pipeline_run_id = run-<sha256[:16]>`,
  `check_id = chk-<sha256[:16]>`, `retraining_id = ret-<sha256[:16]>` от
  `(dag_id, airflow_run_id)`. Повтор задачи внутри одного DAG Run сохраняет те же ID и
  повторно использует `completed.json` (`reused=true`) без повторного AutoML и дубликата
  версии в Registry.
- **Конкурентность и блокировки:** задачи Airflow не удерживают файловые блокировки
  дочерних CLI (`.runtime/drift.lock`, `.runtime/retraining/<id>.lock`,
  `.runtime/mlflow/registry.lock`) во избежание повторного захвата невложенных локов.
  Изоляция от параллельных ручных запусков обеспечивается run-локальными копиями
  `decision.json` (`--decision-out` / `--decision-file`), проверками `check_id`,
  `current_window_fingerprint` и проверкой снимка `Production` до и после обучения.

## Изолированное демонстрационное окружение и результаты запусков

Так как рабочий MLflow (`http://127.0.0.1:5000`) уже содержит `Production v1` (`champion`)
и `Staging v2` (`challenger`), сквозное переобучение проверено в изолированном контуре:

- Демонстрационный каталог: `.runtime/demo/repo` (только окна разработки и схема;
  `data/holdout` и `data/raw` не копируются).
- Демонстрационный MLflow: `http://127.0.0.1:5001` с собственной SQLite и артефактами в
  `.runtime/demo/mlflow/`, инициализированный базовой моделью A (`run_id=834db3ad89264ba8893aebc71a0d989a`).

Фактические запуски через работающий планировщик Airflow (`reports/airflow/scenarios_summary.json`):

| Сценарий | `run_id` Airflow | `check_id` / `retraining_id` | Итог DAG | Бизнес-статус |
| --- | --- | --- | --- | --- |
| 6. Плановый `no_drift` (`workspace`) | `scheduled__2026-12-05T03:00:00+00:00` | `chk-1696991a28ad03c8` / `ret-1696991a28ad03c8` | `success` | `no_drift` (`train`/`register` = `skipped`) |
| 1. Ручной `no_drift` (`workspace`) | `manual__2026-12-06T20:29:09+00:00` | `chk-711b6705745c5ae9` / `ret-711b6705745c5ae9` | `success` | `no_drift` (`max_psi=0.008346`) |
| 2. Полный `contact_drift` (`demo`) | `manual__2026-12-06T20:30:04+00:00` | `chk-80581bf2815855c9` / `ret-80581bf2815855c9` | `success` | `candidate_registered` (демо v2 `Staging`, `challenger`, Run `3367d1f522ac4883bd3830cf2e20a7e4`) |
| 3. `contact_drift` при `Staging` (`demo`) | `manual__2026-12-06T20:34:29+00:00` | `chk-32c799319139b9f3` / `ret-32c799319139b9f3` | `success` | `awaiting_ab` (`train`/`register` = `skipped`) |
| 5. Повтор задачи (`tasks clear`, `demo`) | `manual__2026-12-06T20:30:04+00:00` | `chk-80581bf2815855c9` / `ret-80581bf2815855c9` | `success` | `candidate_registered` (`automl.reused=true`, `reg.status=reused`) |
| 4. Ошибка мониторинга (`demo` fixture) | `manual__2026-12-06T20:36:26+00:00` | `chk-820a018829652413` / `ret-820a018829652413` | `failed` | `failed` (`monitor_drift` try 1 → retry 15с → try 2 `failed`, `finalize_report=upstream_failed`) |

Рабочий Registry (`http://127.0.0.1:5000`) после всех прогонов остался полностью
неизменным: `Production v1` (`champion`, Run `7dbdada43fe440c2b2840612d49744e8`) и
`Staging v2` (`challenger`, Run `c20d2bacc1c54ccaaac93de03c278203`). Flask A/B Router,
статистический A/B-анализ и выпуск модели B в `Production` в рамках данного этапа не
выполнялись.
