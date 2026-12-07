# Этап 10 — Контейнерное развёртывание, исправление технического долга, интеграционное тестирование и CI/CD

## 1. Цели и границы этапа

Завершающий этап объединяет все компоненты MLOps-пайплайна (данные, мониторинг дрифта,
AutoML-переобучение в PyCaret, MLflow Model Registry, Apache Airflow и Flask A/B Router)
в воспроизводимую контейнерную сборку с полным сквозным тестированием и CI/CD в GitHub Actions.

При реализации сохранены неизменными:
- предфиксированный протокол A/B-эксперимента `config/ab_evaluation.json` (SHA-256 `3ccf83798d421a98167b9dba7d33b6a7e18493f52591b9f8c39c97a241e0baea`, коммит `6378eeb226c57552ac38fea79f265629ce801656`);
- завершённые результаты независимого A/B-теста этапа 9 (`ab-eval-stage9-50-50`, 6 785 наблюдений, `verdict = "inconclusive"`, `promote_allowed = false`);
- действующая модель `Production v1` (`@champion`, `ExtraTreesClassifier`, run `7dbdada43fe440c2b2840612d49744e8`) и кандидат `Staging v2` (`@challenger`, `LightGBM`, run `c20d2bacc1c54ccaaac93de03c278203`).

## 2. Исправление аудита `ArtifactReleaseVerifier` и оптимизация `cluster_bootstrap`

1. **Усиление fail-closed проверок в [`src/ab_release.py`](../src/ab_release.py):**
   - `ArtifactReleaseVerifier` перепроверяет якорь исторического протокола (`HISTORICAL_PROTOCOL_SHA256`), `protocol_snapshot.json`, состояние `closed` и журналы в SQLite `ABStore`, первичные `ab_test_features.csv` / `ab_test_labels.csv` и построчно сверяет собранный журнал с `joined_evaluation.csv`.
   - Подделка артефактов вместе с пересчётом `evidence_manifest.json` надёжно отклоняется с `RegistryError`.
   - Запрещён пропуск пересчёта статистик (`recompute_stats=False`) при выпуске; критерии допуска получают фактические вычисленные проверки (`integrity`, `traffic`, `srm`, `versions_verified`).
   - Добавлен метод `audit(...)` и CLI-команда `python -m src.manage_ab audit-evaluation`. Независимый аудит артефактов этапа 9 (`reports/integration/historical_ab_audit.json`) подтвердил `audit_passed: true`, `recomputed_verdict: "inconclusive"`, `promote_allowed: false`, `permutation_p_value: 0.3337666233376662`.
2. **Чанкированный `cluster_bootstrap` в [`src/ab_statistics.py`](../src/ab_statistics.py):**
   - Добавлена батч-обработка (`batch_size = 1000`) без изменения порядка расхода случайных чисел `Generator`.
   - Потребление памяти на 10 000 ресемплов для 6 785 строк снижено примерно в 5 раз (пик 105.26 MiB вместо 526.36 MiB) при побитово идентичных доверительных интервалах `[-0.027818610889284407; +0.07923279786124338]`.

## 3. Переносимость конфигурации, классификация ошибок и статус `candidate_retained`

1. **Устранение жёсткой привязки к локальной машине:**
   - В [`scripts/_common.sh`](../scripts/_common.sh), [`scripts/mlflow.sh`](../scripts/mlflow.sh), [`scripts/flask.sh`](../scripts/flask.sh) и [`scripts/airflow.sh`](../scripts/airflow.sh) удалены зашитые пути конкретного пользователя. Резолвинг интерпретаторов поддерживает переменные окружения (`ML_PYTHON`, `AIRFLOW_PYTHON`), `.venv-ml`/`.venv-airflow`, `/opt/venv/*` и `$HOME/.automl-bank-stage1/*`.
   - [`orchestration/config.py`](../orchestration/config.py), [`src/ab_config.py`](../src/ab_config.py) и [`src/inference.py`](../src/inference.py) поддерживают переопределение адресов и портов через `MLFLOW_TRACKING_URI`, `DEMO_MLFLOW_TRACKING_URI`, `AB_HOST`, `AB_PORT`, `AB_DB_PATH` при сохранении проверки изоляции путей внутри корня проекта.
   - [`src/train_baseline.py`](../src/train_baseline.py) и [`src/train_candidate.py`](../src/train_candidate.py) корректно работают в контейнере без каталога `.git` (через `GIT_SHA` / `"nogit"`).
   - Шаблон переменных вынесен в [`.env.example`](../.env.example).
2. **Разделение ошибок и статус после A/B в Airflow:**
   - В [`orchestration/tasks.py`](../orchestration/tasks.py) функция `classify_subprocess_failure` разделяет временные инфраструктурные сбои (`TransientOrchestrationError`, допускающие retry) и детерминированные ошибки схемы, конфигурации или целостности (`FatalOrchestrationError` → `AirflowFailException` без повтора).
   - Добавлена ветка [`record_candidate_retained`](../dags/bank_marketing_retraining.py) и бизнес-статус [`candidate_retained`](../orchestration/contracts.py) (`next_step = "awaiting_operator_decision"`): если A/B по текущей паре версий уже завершён с `inconclusive` или `retain_production`, DAG не запускает повторное обучение и не архивирует Staging-кандидата.

## 4. Контейнерная сборка и Docker Compose

- [`Dockerfile`](../Dockerfile) использует базовый образ `python:3.11.18-slim-bookworm`, `uv==0.6.14` и раздельные виртуальные окружения `/opt/venv/ml` (из `config/requirements-ml.lock.txt` с `--require-hashes`) и `/opt/venv/airflow` (из `config/requirements-airflow.txt` с `config/airflow-constraints-3.11.txt`). Итоговый размер контента образа `automl-bank-retraining:stage10` — `464 MB` (`0.432 GiB`), запуск от непривилегированного пользователя `mlops` (`UID 1000`).
- [`compose.yaml`](../compose.yaml) поднимает сеть `mlops_net`, именованные тома (`mlflow_data`, `airflow_data`, `flask_data`, `project_data`, `project_models`, `project_reports`, `mlflow_locks`) и сервисы `mlflow`, `airflow-init`, `airflow-webserver`, `airflow-scheduler`, `flask-router` с healthcheck-проверками и привязкой портов к `127.0.0.1`.
- Идемпотентный скрипт [`scripts/bootstrap.sh`](../scripts/bootstrap.sh) подготавливает данные (`45 211` строк), строит `reference_profile.json` + сценарии дрифта и обучает/регистрирует базовую модель `Production v1`. Повторный запуск переиспользует готовые артефакты (`data_preparation: "reused"`, `baseline_model: "reused"`).

## 5. Сквозное интеграционное тестирование (8 сценариев)

Полный прогон `scripts/docker-smoke.sh` (`tools/docker_smoke.py` + `tools/smoke_release_check.py`) выполнен в изолированном проекте `automl-bank-stage10-smoke` на портах `15000`, `18000`, `18080`:

| Сценарий | Что проверено | Результат |
| --- | --- | --- |
| 1. Чистое развёртывание и версии | `docker compose up -d --wait` (73.9 с), healthchecks, Python `3.11.18`, PyCaret `3.3.2`, MLflow `2.17.2`, Flask `3.1.3`, Airflow `2.11.2`, изоляция venv | Пройдено |
| 2. Инициализация и базовая модель | Первый `bootstrap.sh` (`created`), повторный (`reused`), `src.inference --version 1` (`prediction: 0`) | Пройдено |
| 3. Airflow `no_drift` | Запуск DAG через API, `state = success`, модель `v1` не изменена | Пройдено |
| 4. Airflow `contact_drift` | Переобучение LightGBM, регистрация `Staging v2` (`@challenger`), повторный запуск → `awaiting_ab` | Пройдено |
| 5. Flask A/B Router | Эксперименты `50/50` и `70/30` (25 запросов, `16/9`, средняя задержка 35.43 мс), идемпотентность, `409` и `422` | Пройдено |
| 6. `ArtifactReleaseVerifier` + promote/rollback | Синтетический `promote`, отказ при подмене `joined_evaluation.csv` с пересчитанным манифестом, `promote v2` → `rollback v1` | Пройдено |
| 7. Устойчивость к перезапуску | `docker compose down && up -d --wait`, идемпотентный replay после рестарта | Пройдено |
| 8. Имитация сбоя MLflow | Остановка `mlflow` → задача переходит в `up_for_retry` → запуск `mlflow` → автовосстановление до `success` | Пройдено |

Отчёты сохраняются локально в `reports/integration/` (`docker_build.json`, `compose_config_sanitized.yaml`, `service_versions.json`, `healthchecks.json`, `smoke_scenarios.json`, `resource_usage.json`, `release_verifier_checks.json`). Потребление RAM в простое: `mlflow` — `278.9 MiB`, `flask-router` — `262.6 MiB`, `airflow-webserver` — `304.1 MiB`, `airflow-scheduler` — `303.7 MiB`.

## 6. Удалённые проверки в GitLab CI/CD

GitHub остаётся основным репозиторием и remote `origin`. GitLab получает ту же ветку
`main` с полной историей через remote `gitlab` и выполняет удалённые проверки по
[`.gitlab-ci.yml`](../.gitlab-ci.yml). После публикации SHA сверяется на обеих площадках.
GitHub Actions ограничен на уровне аккаунта владельца, а
[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) сохранён для восстановления доступа.

| Задание | Проверки |
| --- | --- |
| `quality` | Ruff lint и format, mypy, синтаксис каждого shell-скрипта, тесты переносимости |
| `ml-tests` | Полный набор ML/A/B-тестов с зафиксированными зависимостями и проверкой их совместимости |
| `airflow-tests` | Полный набор тестов DAG и оркестрации в отдельном окружении Airflow |
| `docker-build` | Проверка Compose, сборка образа и проверка изоляции двух Python-окружений |
| `integration-smoke` | Контейнерные тесты и проверка после пересоздания стека с сохранёнными томами |

В заданиях закреплены Python 3.11.18 и uv 0.6.14. Контейнерные задания используют GitLab-hosted
Linux Runner с Docker-in-Docker в отдельной сети задания. Smoke сохраняет и перечитывает объект
MLflow с артефактом, переменную Airflow и запись Flask SQLite. В CI используются синтетические
фикстуры. Тест протокола в чистом checkout сверяет его с закреплённым SHA-256 без исторического
holdout и при наличии локального манифеста дополнительно сверяет его хеши. JUnit и диагностические
логи хранятся как artifacts 14 дней. Локальные базы, данные, модели и секреты исключены из образа
и из Git.

[Пайплайны GitLab для `main`](https://gitlab.com/Brossend2335/automl-bank-retraining/-/pipelines?ref=main).

## 7. Индекс визуальных доказательств (Этапы 1–10)

| Этап | Основные артефакты (локально в `reports/figures/`) | Документация этапа |
| --- | --- | --- |
| 1 | Аудит исходного набора и протокол очистки | [stage-1-audit.md](stage-1-audit.md) |
| 2 | `data/window_sizes.png`, `data/window_positive_shares.png`, `data/target_distribution.png` | [stage-2-data.md](stage-2-data.md) |
| 3 | `baseline/mlflow/01-experiment.png` … `07-version-details.png`, ROC/PR кривые | [stage-3-baseline.md](stage-3-baseline.md) |
| 4 | `drift/psi_comparison.png`, `drift/contact_distribution.png`, `drift/mlflow/*` | [stage-4-drift.md](stage-4-drift.md) |
| 5 | `retraining/stage5-main/*`, `retraining/mlflow/01-experiment-runs.png` … `06-leaderboard-figure.png` | [stage-5-automl.md](stage-5-automl.md) |
| 6 | `registry/01-registered-model.png` … `04-serving-run.png` | [stage-6-registry.md](stage-6-registry.md) |
| 7 | Снимки Airflow UI и отчёты прогонов DAG (`no_drift`, `contact_drift`, `awaiting_ab`) | [stage-7-airflow.md](stage-7-airflow.md) |
| 8 | `ab/distribution_50_50.png`, `ab/distribution_70_30.png`, `ab/screenshot_predict_model_a.png` и др. | [stage-8-ab-router.md](stage-8-ab-router.md) |
| 9 | `ab/evaluation/permutation_delta_f1.png`, `bootstrap_delta_f1.png`, `release_decision_summary.png`, `screenshot_*` | [stage-9-ab-evaluation.md](stage-9-ab-evaluation.md) |
| 10 | `integration/container_airflow_grid.png`, `container_mlflow_registry.png`, `container_flask_stats.png`, `docker_compose_status.png`, `integration_scenarios_summary.png` | [stage-10-integration.md](stage-10-integration.md) |

## 8. Дополнительная техническая приёмка

- При закрытом эксперименте анализ получает конфигурацию, исходные прогнозы и число ошибок
  в одной транзакции чтения SQLite. Экспорт сверяется с этим снимком по каждой строке.
  Для `probability_yes` и `threshold` используется абсолютный допуск `1e-12`.
  Пересчёт статистики использует исходные числовые значения из SQLite.
- Выпуск требует доступного MLflow Registry, совпадения Run ID, метаданных, сигнатур и SHA-256
  обеих моделей, базы SQLite из утверждённого протокола и доверенного SHA-256 протокола.
  Для исторического эксперимента хеш закреплён в коде. Для другого утверждённого протокола
  значение передаётся через `--expected-protocol-sha256` из независимой записи об утверждении
  протокола. Офлайн-аудит может воспроизвести статистический вывод, но не разрешает выпуск.
- Команда `python -m src.manage_ab audit-evaluation --output reports/integration/historical_ab_final_audit.json`
  сверила 6 785 прогнозов. Итог `inconclusive`, `promote_allowed=false`,
  permutation p-value `0.3337666233376662`, 95% CI `[-0.027818610889284407; 0.07923279786124338]`.
  Исторический протокол, база и файлы доказательств сохранили контрольные суммы.
- До переноса удалённых проверок GitHub API показывал активный workflow `CI` и разрешённые Actions на уровне репозитория.
  При ручном запуске от имени владельца API вернул HTTP 422
  `Actions has been disabled for this user.` Удалённые проверки перенесены в GitLab CI/CD.
