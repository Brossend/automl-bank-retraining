# ML-процесс от мониторинга до A/B-теста

Итоговое задание №5 по дисциплине «Бизнес-применение машинного обучения».
Студент — Лямцев Иван Алексеевич, группа РИМ-250921к. Преподаватель — Антон Кошелев.

Цель проекта — воспроизводимое переобучение классификатора отклика на срочный депозит при
обнаружении Data Drift. Airflow запускает проверку и обучение, PyCaret выбирает кандидата,
MLflow хранит эксперименты и версии, а Flask обслуживает сравнение моделей A и B.
Целевая переменная `y` кодируется как `no = 0`, `yes = 1`.

[Технический аудит и план эксперимента](docs/stage-1-audit.md).

## Проверки этапа 1

В Linux или WSL из корня репозитория, с установленным [uv](https://docs.astral.sh/uv/):

```bash
uv python install 3.11.18
uv venv --python 3.11.18 .venv-ml
uv pip sync --python .venv-ml/bin/python --require-hashes config/requirements-ml.lock.txt
uv pip check --python .venv-ml/bin/python

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
.venv-ml/bin/python -m ruff check tools tests
.venv-ml/bin/python -m ruff format --check tools tests
.venv-ml/bin/python -m mypy
.venv-ml/bin/python -m pytest
.venv-ml/bin/python -m pre_commit run --all-files
```

Интеграционный тест поднимает временный Tracking Server на свободном loopback-порту,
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

Для воспроизведения аудита данных:

```bash
mkdir -p .stage1
curl -fL 'https://archive.ics.uci.edu/static/public/222/bank%2Bmarketing.zip' \
  -o .stage1/bank-marketing.zip
.venv-ml/bin/python tools/audit_uci.py .stage1/bank-marketing.zip
```

Скрипт читает два CSV из архива и выводит JSON со статистикой, контрольными суммами и
численностью пробных окон. Готовые датасеты, модели, базы и отчёты относятся к локальным
артефактам. Пример будущих локальных параметров находится в `.env.example`.
