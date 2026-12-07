# ML-процесс от мониторинга до A/B-теста

Итоговое задание №5 по дисциплине «Бизнес-применение машинного обучения».
Студент — Лямцев Иван Алексеевич, группа РИМ-250921к. Преподаватель — Антон Кошелев.

Цель проекта — воспроизводимое переобучение классификатора отклика на срочный депозит при
обнаружении Data Drift. Airflow запускает проверку и обучение, PyCaret выбирает кандидата,
MLflow хранит эксперименты и версии, а Flask обслуживает сравнение моделей A и B.
Целевая переменная `y` кодируется как `no = 0`, `yes = 1`.

[Технический аудит и план эксперимента](docs/stage-1-audit.md).
[Подготовка данных и протокол эксперимента](docs/stage-2-data.md).
[Базовая модель A, MLflow и оценка мощности](docs/stage-3-baseline.md).
[Мониторинг Data Drift и контракт решения](docs/stage-4-drift.md).
[Автоматическое переобучение и оценка кандидата B](docs/stage-5-automl.md).
[Жизненный цикл моделей в MLflow Model Registry](docs/stage-6-registry.md).
[Оркестрация переобучения в Apache Airflow](docs/stage-7-airflow.md).
[Flask REST API для A/B-маршрутизации моделей](docs/stage-8-ab-router.md).
[Независимый A/B-тест и решение о выпуске кандидата](docs/stage-9-ab-evaluation.md).
[Контейнерное развёртывание, интеграционное тестирование и CI/CD](docs/stage-10-integration.md).
[Динамическая маршрутизация, журнал признаков и финальный аудит](docs/stage-13-final-audit.md).
[Агрегированные результаты экспериментов и скриншоты](evidence/README.md).

## Репозитории и удалённые проверки

Основной репозиторий проекта находится на [GitHub](https://github.com/Brossend/automl-bank-retraining)
и подключён как `origin`. Ветка `main` зеркально публикуется в
[GitLab](https://gitlab.com/Brossend2335/automl-bank-retraining) через remote `gitlab`.
Удалённые проверки выполняет GitLab CI/CD с конфигурацией `.gitlab-ci.yml`.
GitHub Actions ограничен на уровне аккаунта владельца, его workflow сохранён.

```bash
git push origin main
git push gitlab main
git rev-parse HEAD
git ls-remote origin refs/heads/main
git ls-remote gitlab refs/heads/main
```

[Пайплайны GitLab для `main`](https://gitlab.com/Brossend2335/automl-bank-retraining/-/pipelines?ref=main).

## Контейнерное развёртывание (Docker Compose, Этап 10)

Быстрый запуск полного стека (`mlflow`, `airflow-init`, `airflow-webserver`, `airflow-scheduler`,
`flask-router`) из корня репозитория:

```bash
cp .env.example .env
docker compose build
docker compose up -d --wait
docker compose exec airflow-scheduler bash /app/scripts/bootstrap.sh
```

Доступные сервисы (порты задаются через `.env`, по умолчанию):
- MLflow Model Registry & Tracking: `http://127.0.0.1:5000`
- Flask A/B Router: `http://127.0.0.1:8000` (`GET /health`, `GET /ready`, `POST /predict`)
- Apache Airflow Web UI: `http://127.0.0.1:8080`

Для изолированного сквозного прогона всех 8 интеграционных сценариев:

```bash
bash scripts/docker-smoke.sh
```

Подробности архитектуры контейнеров, аудит безопасности и CI/CD описаны в
[docs/stage-10-integration.md](docs/stage-10-integration.md).

## Независимый A/B-тест и оценка выпуска (Этап 9)

Перед открытием контрольной выборки протокол зафиксирован в
[config/ab_evaluation.json](config/ab_evaluation.json) и
[docs/ab-evaluation-protocol.md](docs/ab-evaluation-protocol.md). Для запуска анализа по
закрытому журналу или воспроизведения полной цепочки на изолированной БД `.runtime/ab/evaluation.sqlite3`:

```bash
.venv-ml/bin/python -m src.manage_ab create-evaluation
.venv-ml/bin/python -m src.manage_ab --db-path .runtime/ab/evaluation.sqlite3 activate --experiment-id ab-eval-stage9-50-50
AB_DB_PATH=.runtime/ab/evaluation.sqlite3 bash scripts/flask.sh start
.venv-ml/bin/python -m src.manage_ab run-evaluation-replay --workers 4
.venv-ml/bin/python -m src.manage_ab analyze-evaluation --close-if-complete
.venv-ml/bin/python -m src.manage_ab apply-evaluation-release
.venv-ml/bin/python -m src.manage_ab audit-evaluation
```

По результатам независимого replay (`6 785` запросов) наблюдался прирост F1 `+0.0254`
(`0.4466 -> 0.4720`), однако кластерный permutation test (`p = 0.3338`) и 95% кластерный
bootstrap CI (`[-0.0278; +0.0792]`) не подтвердили статистическую значимость, поэтому
вынесен `verdict = "inconclusive"`: действующая `Production v1` (`@champion`) и кандидат
`Staging v2` (`@challenger`) сохранены без promotion.

## Flask A/B Router

Веса демонстрационного эксперимента меняются без перезапуска Flask. Новые веса
действуют на новые назначения. Существующие участники сохраняют группы, а
конфигурация evaluation закреплена протоколом.

```bash
python -m src.manage_ab set-traffic --experiment-id demo-50-50 --weight-a 90 --weight-b 10
python -m src.manage_ab traffic-history --experiment-id demo-50-50
python -m src.manage_ab export-inputs --experiment-id demo-50-50 --output reports/ab/demo/inputs.jsonl
```

Локальный JSONL содержит признаки успешных запросов из SQLite. Для записей,
созданных до внедрения журнала, признаки обозначены `null`.

В WSL из корня проекта (при работающем MLflow на `http://127.0.0.1:5000`):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
bash scripts/flask.sh start
bash scripts/flask.sh status

.venv-ml/bin/python -m src.manage_ab create-demo --experiment-id demo-50-50 --weight-a 50 --weight-b 50
.venv-ml/bin/python -m src.manage_ab activate --experiment-id demo-50-50
curl -s http://127.0.0.1:8000/ready
curl -s http://127.0.0.1:8000/experiments/demo-50-50/stats
```

Для полного демонстрационного прогона (`50/50`, `70/30`, проверка идемпотентности,
ошибок валидации, перезапуска Flask, экспорта журналов, логирования в MLflow и графиков):

```bash
.venv-ml/bin/python -m tools.demo_ab_traffic
```

Сервис использует зафиксированные числовые версии из Model Registry (`v1` Production и
`v2` Staging), сохраняет журналы в `.runtime/ab/experiments.sqlite3`, экспортирует отчёты в
`reports/ab/` и **не открывает** `data/holdout/` на этапе 8. Активация `evaluation`
экспериментов заблокирована до этапа 9.

## Оркестрация в Apache Airflow

В WSL из корня проекта (при работающем локальном MLflow на `127.0.0.1:5000`):

```bash
bash scripts/airflow.sh init
bash scripts/airflow.sh start
bash scripts/airflow.sh status
```

Веб-интерфейс Airflow доступен на [http://127.0.0.1:8080](http://127.0.0.1:8080)
(пользователь `admin`, локальный пароль создаётся в `.runtime/airflow/admin_password` при `init`).

Для запуска демонстрационного контура на порту `5001`:

```bash
.venv-ml/bin/python -m orchestration.demo init
.venv-ml/bin/python -m orchestration.demo status
```

Проверка DAG, задач и ручной запуск через Airflow CLI (с переменными окружения из `scripts/airflow.sh`):

```bash
export AIRFLOW_HOME="$PWD/.runtime/airflow" AIRFLOW_BANK_ROOT="$PWD"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags" AIRFLOW__CORE__LOAD_EXAMPLES=false
export AIRFLOW__DATABASE__SQL_ALCHEMY_CONN="sqlite:///$PWD/.runtime/airflow/airflow.db"
set -a && source .runtime/airflow/airflow.env && set +a

airflow dags list-import-errors
airflow dags list
airflow tasks list bank_marketing_retraining
airflow dags unpause bank_marketing_retraining
airflow dags trigger bank_marketing_retraining --conf '{"scenario":"no_drift","target":"workspace"}'
airflow dags trigger bank_marketing_retraining --conf '{"scenario":"contact_drift","target":"demo"}'
airflow dags list-runs -d bank_marketing_retraining
```

Плановый запуск (`0 3 * * *` UTC) использует исторический replay `no_drift` на `workspace`.
При ручном запуске в UI или CLI выберите `scenario` (`no_drift` / `contact_drift`) и
`target` (`workspace` для MLflow `:5000` или `demo` для `:5001`). Отчёты запусков
сохраняются в `reports/airflow/runs/<pipeline_run_id>/report.json`.

## Управление Model Registry и инференс моделей

В Linux/WSL из корня проекта, при запущенном локальном MLflow (`http://127.0.0.1:5000`):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
.venv-ml/bin/python -m src.manage_registry list
.venv-ml/bin/python -m src.manage_registry status
.venv-ml/bin/python -m src.manage_registry register-candidate --retraining-id stage5-main
.venv-ml/bin/python -m src.manage_registry verify --version champion
.venv-ml/bin/python -m src.manage_registry verify --version challenger
.venv-ml/bin/python -m src.inference --version champion --input config/baseline-example.json
.venv-ml/bin/python -m src.inference --version challenger --input config/baseline-example.json
```

`register-candidate` принимает `--retraining-id` (а также общие флаги `--tracking-uri` и
`--project-root`), возвращает JSON со статусом `completed`, `reused`, `rejected` (код 0)
или `failed` (код 1) и сохраняет отчёты в `reports/registry/`.
Для `src.inference` поддерживаются числовые версии (`1`, `2`) и алиасы (`champion`,
`challenger`), возвращающие общий контракт `{prediction, probability_yes, model_version, threshold}`.

## Автоматическое переобучение кандидата B

В Linux/WSL из корня проекта, после запуска локального MLflow:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
.venv-ml/bin/python -m src.monitor_drift --local-only --check-id my-check-001 check contact_drift
.venv-ml/bin/python -m src.train_candidate --project-root . \
  --scenario contact_drift --expected-check-id my-check-001 --retraining-id my-retraining-001
```

При валидном `no_drift` команда переобучения возвращает `skipped`.
Для завершившегося цикла повторите команду с теми же ID: после проверок
контрольных сумм она вернёт `completed` и `reused=true`. Параметры
`--configuration config/automl.json` и `--tracking-uri http://127.0.0.1:5000`
имеют указанные значения по умолчанию. Актуальный результат доступен по пути
`reports/retraining/<retraining_id>/execution_result.json`. Его поле
`reports` указывает каталог конкретной попытки, а `serving.model_uri` —
проверенный MLflow-артефакт для будущей регистрации.

## Мониторинг Data Drift

В ML-окружении Python 3.11.18 из корня репозитория:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
bash scripts/mlflow.sh start
.venv-ml/bin/python -m src.monitor_drift run
```

Команды по отдельности и локальный запуск без Tracking Server:

```bash
.venv-ml/bin/python -m src.monitor_drift profile
.venv-ml/bin/python -m src.monitor_drift scenarios
.venv-ml/bin/python -m src.monitor_drift --local-only --check-id example-001 check no_drift
.venv-ml/bin/python -m src.monitor_drift --local-only run
```

Для текущего окна без меток используйте `check <имя> --current <путь>`.
CSV должен содержать ровно 15 модельных полей в порядке `schema.json`.
Профиль и окна сохраняются в `data/drift/`, PSI и решения — в `reports/drift/`,
графики — в `reports/figures/drift/`. Будущий DAG должен читать
`reports/drift/<сценарий>/decision.json` со своим уникальным `check_id` и
статусом `ok_no_drift` или `ok_drift` после нулевого кода выхода.

## Базовая модель A

Из корня репозитория в WSL или Linux с ML-окружением из раздела ниже:

```bash
bash scripts/mlflow.sh start
bash scripts/mlflow.sh status
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
.venv-ml/bin/python -m src.train_baseline
.venv-ml/bin/python -m src.inference --version 1 --input config/baseline-example.json
.venv-ml/bin/python -m src.inference --version champion --input config/baseline-example.json
```

Если окружение расположено вне проекта, задайте для скрипта `MLFLOW_PYTHON` с
абсолютным путём к Python. `bash scripts/mlflow.sh stop` останавливает
принадлежащий проекту сервер с сохранением базы и артефактов.
`python -m src.train_baseline --local-only` сохраняет результаты локального
обучения без подключения к Tracking Server. Обычный запуск создаёт запись
эксперимента и первоначальную версию либо проверяет совместимую Production-версию.

Модель и метаданные сохраняются в `models/baseline/`, JSON и CSV с метриками,
оценка мощности и сведения о Registry — в `reports/baseline/`, графики качества
и снимки MLflow — в `reports/figures/baseline/`.
[Локальный MLflow](http://127.0.0.1:5000)

## Установка ML-окружения и проверки

В Linux или WSL из корня репозитория, с установленным [uv](https://docs.astral.sh/uv/):

```bash
uv python install 3.11.18
uv venv --python 3.11.18 .venv-ml
uv pip sync --python .venv-ml/bin/python --require-hashes config/requirements-ml.lock.txt
uv pip check --python .venv-ml/bin/python

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
.venv-ml/bin/python -m ruff check src tools tests
.venv-ml/bin/python -m ruff format --check src tools tests
.venv-ml/bin/python -m mypy
.venv-ml/bin/python -m pytest
.venv-ml/bin/python -m pre_commit run --all-files
```

Тесты подготовки данных используют локальный CSV и вложенный ZIP. Интеграционный тест
этапа 1 поднимает временный Tracking Server на свободном loopback-порту,
обучает классификаторы на встроенной локальной фикстуре scikit-learn и проверяет Registry.
SQLite, артефакты и журнал сервера создаются во временном каталоге pytest.
В Windows для создания ML-окружения используется тот же lock-файл и путь
`.venv-ml/Scripts/python.exe`. Серверный тест запускается в WSL или Linux.

Отдельная проверка Airflow:

```bash
uv venv --python 3.11.18 .venv-airflow
uv pip install --python .venv-airflow/bin/python \
  -r config/requirements-airflow.txt -c config/airflow-constraints-3.11.txt
uv pip check --python .venv-airflow/bin/python
export AIRFLOW_HOME="$PWD/.stage1/airflow" AIRFLOW__CORE__LOAD_EXAMPLES=false
.venv-airflow/bin/airflow db migrate
.venv-airflow/bin/airflow db check
```

## Подготовка Bank Marketing

```bash
.venv-ml/bin/python -m src.prepare_data
.venv-ml/bin/python -m src.prepare_data --offline
```

В Windows используйте `.venv-ml/Scripts/python.exe`. Для воспроизведения на машине
с ограниченной RAM установите по одному потоку для OpenBLAS, OMP и MKL, как в блоке
проверок выше. Команда сохраняет валидный кеш в `data/raw/bank-marketing/`.
Повторный запуск с `--offline` использует только этот кеш. При несовпадении SHA-256
команда завершается с ошибкой. Параметры `--root` и `--cache-dir` позволяют писать
вывод в отдельный каталог и указать расположение уже проверенного кеша.

| Окно | Назначение |
| --- | --- |
| Historical Train | Обучение модели A |
| Reference | Эталон распределений для PSI |
| New Data Pool | Формирование контрольных и дрейфующих окон, обучение B |
| Validation | Сравнение A и B перед допуском кандидата |
| A/B Test | Итоговое независимое сравнение с заранее закреплёнными версиями и порогами |

В `src/` находятся контракт, загрузка, разбиение, графики и CLI подготовки.
`tools/audit_uci.py` использует то же разбиение для повторения аудита этапа 1.
Тесты находятся в `tests/`, требования к окружениям — в `config/`.

Четыре окна разработки, `schema.json`, `split_manifest.json` и
`window_assignments.csv` находятся в `data/processed/bank-marketing/`.
Признаки и метки A/B лежат в отдельных файлах в `data/holdout/bank-marketing/`.
Отчёт создаётся в `reports/data_preparation_report.json`, пять графиков — в
`reports/figures/data/`.

Прогноз относится к моменту перед запланированным звонком. В модель передаются
только 15 признаков из `schema.json`; `duration`, `y` и оба ID исключены из входа.
Масштабирование, кодирование и балансировка выполняются внутри будущих train/CV.
Обучающему контуру предоставляйте только нужные файлы разработки. Сырые файлы
и раздельные файлы A/B содержат данные для контрольной оценки.
У источника отсутствует ID клиента, а окна имитируют смену данных и не являются
хронологическим разделением.

Подготовлено 45 211 записей. Все окна совпали с ожидаемыми численностями,
пересечений по строкам и комбинациям признаков нет. В WSL прошли 30 тестов с учётом
проверки PyCaret и MLflow предыдущего этапа.

Для воспроизведения аудита данных:

```bash
mkdir -p .stage1
curl -fL 'https://archive.ics.uci.edu/static/public/222/bank%2Bmarketing.zip' \
  -o .stage1/bank-marketing.zip
.venv-ml/bin/python -m tools.audit_uci .stage1/bank-marketing.zip
```

Скрипт читает два CSV из архива для сравнения источников и выводит JSON со статистикой,
контрольными суммами и численностью пробных окон. Готовые датасеты, модели, базы и
отчёты относятся к локальным артефактам. Шаблон параметров окружения — в `.env.example`.
