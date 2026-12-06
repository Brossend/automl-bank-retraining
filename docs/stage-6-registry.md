# Этап 6. Жизненный цикл моделей в MLflow Model Registry

## Архитектура управления Registry

Управление версиями модели `bank-marketing-response` разделено между пятью модулями и
конфигурацией [registry.json](../config/registry.json):

- [src/registry.py](../src/registry.py) — базовые константы (`Production`, `Staging`, `Archived`,
  `champion`, `challenger`), общая файловая блокировка `.runtime/mlflow/registry.lock`,
  разрешение единственной активной Production-версии (`resolve_production`), проверка
  сигнатуры из 15 признаков (`validate_signature`) и целостности зарегистрированной версии
  (`validate_model_version`), первичная регистрация baseline.
- [src/registry_receipt.py](../src/registry_receipt.py) — загрузка и верификация
  завершённого цикла переобучения (`completed.json`, `execution_result.json`,
  `training_manifest.json`, `candidate_metadata.json`, `staging_decision.json`,
  `tracking.json`, `production_snapshot.json`, `automl_config.json`, `best_model.pkl`),
  проверка `FINISHED` serving Run в MLflow и повторный пересчёт метрик на полном Validation.
- [src/registry_registration.py](../src/registry_registration.py) — идемпотентная регистрация
  serving-артефакта кандидата, ожидание статуса `READY` с таймаутом `45` с, перевод
  в `Staging`, назначение алиаса `challenger` без изменения `champion` и сквозная проверка
  инференса по числовым версиям и алиасам.
- [src/registry_lifecycle.py](../src/registry_lifecycle.py) — внутренний сервис `RegistryLifecycle`
  с контрактом `ReleaseVerifier` / `ReleaseBinding` и пошаговым журналом для `promote`,
  `reject` и `rollback`.
- [src/manage_registry.py](../src/manage_registry.py) — машинно-читаемый CLI (`list`, `status`,
  `verify`, `register-candidate`) для последующей интеграции с Airflow.

Также устранены ограничения этапа 5:

- `production_snapshot` и `compare_with_production` в [src/candidate.py](../src/candidate.py)
  больше не требуют единственной версии в Registry и не зашивают версию `"1"`. На старте
  переобучения в [src/train_candidate.py](../src/train_candidate.py) фиксируется числовая
  версия текущей `Production`, сравнение выполняется строго против неё, а при смене
  `Production` до завершения обучения цикл отклоняется как устаревший.
- Повторный запуск `src.train_candidate` (retry Airflow) проверяет неизменяемые входы
  (`configuration_fingerprint`, `trigger_fingerprint`, `expected_check_id`, `tracking_uri`,
  `training_fingerprint`) и сохранность артефактов, не требуя совпадения исторических
  `git_sha` и `code_fingerprint` с последующими коммитами проекта.
- Первичная регистрация в [src/train_baseline.py](../src/train_baseline.py) переведена на ту
  же общую блокировку `registry_lock_path(root)`.

## Происхождение зарегистрированных моделей и допуск

| Параметр | Модель A (Production) | Модель B (Staging) |
| --- | --- | --- |
| Алгоритм | `ExtraTreesClassifier` | `LightGBM` |
| Версия в Registry | `1` | `2` |
| Стадия / статус | `Production` / `READY` | `Staging` / `READY` |
| Алиас | `champion` | `challenger` |
| Эксперимент / Run ID | Exp 1 / `7dbdada43fe440c2b2840612d49744e8` | Exp 3 / `c20d2bacc1c54ccaaac93de03c278203` |
| Source / Serving URI | `mlflow-artifacts:/1/7dbdada43fe440c2b2840612d49744e8/artifacts/model` | `runs:/c20d2bacc1c54ccaaac93de03c278203/serving_model` |
| SHA-256 MLflow `model.pkl` | `2145a39fb4161f877bb4d1771e9f929ae137b99e38845dc5017df1d07126a1b3` | `2c71a4c219271805fa894d324a5942e8951c395276ea9314d52bad86901c3f55` |
| SHA-256 локального `best_model.pkl` | — | `3fb6b5d9f2fd6b1240d137a1d98d78a9d1d1281213b9c80be50fec08e25603ef` |
| Retraining ID / Attempt ID | — | `stage5-main` / `054c5bfd1009433fb870d2199a02c222` |
| Check ID | — | `stage5-contact-drift` |
| Threshold / Положительный класс | `0.5` / `1` | `0.5` / `1` |
| Validation F1 | `0.420268` | `0.460554` |
| Validation ROC-AUC | `0.764716` | `0.801141` |
| Validation Recall | `0.528090` | `0.606742` |

Fingerprint данных `e9a65db7fbf2a6abc672cd8a870c8e8f4940ff0fa1c33a63df8f6b9810f490f2` и
training fingerprint `cc849f8af222fceca01d76dbdf980ea1c14e94ca0d3cd3be24da5be12240fe09`
подтверждены на квитанции завершённого цикла `stage5-main` без повторного обучения и без
обращения к A/B holdout.

Перед регистрацией выполнены:

1. Проверка `status = completed`, согласованности `retraining_id`, `attempt_id` и `check_id`,
   контроля путей без выхода за разрешённые каталоги и SHA-256 всех требуемых файлов.
2. Сохранение исторических `git_sha`, `code_fingerprint` и `check_id` как provenance
   завершённого цикла (без требования их совпадения с текущим `HEAD` или последующим
   мониторингом).
3. Проверка существования и статуса `FINISHED` у MLflow serving Run (сравнительные запуски
   PyCaret не регистрируются), тегов `artifact_role = serving`, сигнатуры ровно из 15
   признаков без `duration`, `y` и идентификаторов, и SHA-256 `model.pkl`.
4. Повторная проверка обеих моделей на полном `Validation` (4 525 записей): подтверждено
   совпадение вероятностей локального `best_model.pkl` и MLflow serving-артефакта с допуском
   `1e-12`, воспроизводимость метрик из `staging_decision.json` и выполнение критериев
   допуска (`F1_B >= F1_A`, потеря `ROC-AUC <= 0.02`).

## Стадии, алиасы и идемпотентная регистрация

Стадии MLflow (`Production`, `Staging`, `Archived`) поддерживаются используемой версией
`MLflow 2.17.2`, но официально помечены в ней как **deprecated**. Поэтому в проекте
используется гибридная модель: стадии сохраняются для совместимости и наглядности в UI, а
алиасы `champion` и `challenger` используются дополнительно как современный способ
обращения к версиям при инференсе и в маршрутизации.

При регистрации версии `2`:

- Добавлены все 20 требуемых тегов (`model_role=candidate`, `algorithm=lightgbm`, `dataset`,
  `schema_version`, `positive_class`, `threshold`, `data_fingerprint`, `training_fingerprint`,
  `retraining_id`, `attempt_id`, `check_id`, `source_run_id`, `baseline_version`,
  `baseline_run_id`, `model_sha256`, `validation_sha256`, `validation_f1`,
  `validation_roc_auc`, `validation_recall`, `eligible_for_staging=true`), а также
  `serving_uri`, `git_sha`, `code_fingerprint` и описание версии на русском языке с указанием
  необходимости независимой A/B-проверки.
- Ожидание `READY` ограничено `ready_timeout_seconds = 45`.
- Переведены: стадия версии `2` в `Staging`, алиас `challenger` на версию `2`. Версия `1` в
  `Production` и алиас `champion` не изменены.
- Идемпотентность определяется по неизменяемому происхождению (`source_run_id`,
  `serving_uri`, `model_sha256`, `training_fingerprint`, `data_fingerprint`,
  `baseline_version`): повторный вызов возвращает `status = "reused"` без создания новой
  версии, прерванная регистрация из стадии `None` безопасно завершается, а конфликтующие
  версии в `Staging` или чужой `challenger` останавливают операцию с ошибкой без
  автоматического архивирования.
- Файловая блокировка `.runtime/mlflow/registry.lock` сериализует операции изменения
  Registry между согласованными процессами в одном окружении и не является распределённой
  транзакцией MLflow.

## Механизмы promotion, rejection и rollback и ограничения атомарности

В [src/registry_lifecycle.py](../src/registry_lifecycle.py) реализованы сервисные операции:

- `promote(operation_id, decision_id, binding)` — требует `ReleaseVerifier` и
  `ReleaseBinding`, связывающий точные числовые версии, SHA-256 обоих артефактов,
  `data_fingerprint`, `training_fingerprint`, а также SHA-256 экспериментальных данных и
  конфигурации A/B. При отсутствии полноценного A/B-решения (или несовпадении привязки)
  операция завершается отказом; в CLI сознательно отсутствуют флаги `--force` или
  `approved=true`.
- `reject(operation_id, candidate_version, reason)` — переводит отклонённого кандидата из
  `Staging` в `Archived`, снимает алиас `challenger`, если он указывает на эту версию,
  сохраняет причину, историю и действующую `Production`.
- `rollback(operation_id, current_version, promotion_id, reason)` — возвращает предыдущую
  версию из журнала завершённого `promotion` в `Production`, архивирует заменяемую версию,
  обновляет `champion`, проверяет обе модели и не создаёт дубликатов версий.

Поскольку переходы стадий (`transition_model_version_stage`) и управление алиасами
(`set_registered_model_alias`, `delete_registered_model_alias`) в MLflow выполняются
отдельными API-вызовами, весь переход не является атомарной транзакцией. Для безопасного
восстановления используется пошаговый журнал `reports/registry/lifecycle/<operation_id>.json`
с фиксацией ожидаемых промежуточных состояний (`before`, `changes`, `applied`, `pending`,
`after`). При повторном запуске после сбоя операция доводится до конца с прерванного шага,
а при внешнем расхождении топологии Registry останавливается с `RegistryError`.

## Фактическое состояние рабочего Registry и результаты проверок

В рабочем MLflow (`http://127.0.0.1:5000`) после регистрации, идемпотентного повтора и
полного перезапуска сервера (`scripts/mlflow.sh stop && start`):

- Версия `1` (`ExtraTreesClassifier`) остаётся в `Production`, `READY`, с алиасом `champion`
  и неизменным SHA-256 `2145a39fb4161f877bb4d1771e9f929ae137b99e38845dc5017df1d07126a1b3`.
- Версия `2` (`LightGBM`) находится в `Staging`, `READY`, с алиасом `challenger` и
  SHA-256 `2c71a4c219271805fa894d324a5942e8951c395276ea9314d52bad86901c3f55`.
- Модель B **не переводилась в Production**; A/B holdout не открывался.
- CLI `src.inference` подтвердил единый контракт для `1`, `champion`, `2` и `challenger`:
  для `config/baseline-example.json` модель A возвращает `prediction=1`,
  `probability_yes=0.5738152725605311`, модель B возвращает `prediction=0`,
  `probability_yes=0.4098092611410727`.
- Все проверки `promotion`, `rejection`, `rollback` и восстановления после частичных сбоев
  выполнены **только в изолированном тестовом MLflow** с временными SQLite и хранилищем
  артефактов (отчёт `reports/registry/lifecycle_checks.json` и тесты
  [tests/test_registry_lifecycle.py](../tests/test_registry_lifecycle.py)). Тестовый
  promotion не является фактическим выпуском модели B в Production.

## Контракт для Airflow и Flask

Для оркестрации в Airflow предусмотрен CLI `python -m src.manage_registry` (по умолчанию
`--tracking-uri http://127.0.0.1:5000`, опционально `--project-root`):

- `status` — проверяет согласованность `Production`/`champion` и `Staging`/`challenger`,
  обновляет `reports/registry/registry_state.json`.
- `list` — возвращает список всех версий и алиасов в JSON.
- `verify --version <номер|алиас>` — проверяет готовность, целостность Run, сигнатуру и
  SHA-256 выбранной версии или алиаса.
- `register-candidate --retraining-id <id>` — регистрирует проверенного кандидата в `Staging`,
  различая в JSON поле `status`: `completed` (код 0), `reused` (код 0), `rejected` (код 0,
  не считается инфраструктурной ошибкой) и `failed` (код 1). Перед выполнением перезаписывает
  `reports/registry/registration_result.json` статусом `running`, исключая чтение
  устаревшего результата.

Для будущего Flask A/B Router модели доступны по общему контракту `src.inference`
(`prediction`, `probability_yes`, `model_version`, `threshold`) через селекторы `champion`
(`1`) и `challenger` (`2`).

[Модель в MLflow](http://127.0.0.1:5000/#/models/bank-marketing-response) ·
[Версия 1](http://127.0.0.1:5000/#/models/bank-marketing-response/versions/1) ·
[Версия 2](http://127.0.0.1:5000/#/models/bank-marketing-response/versions/2) ·
[Serving Run](http://127.0.0.1:5000/#/experiments/3/runs/c20d2bacc1c54ccaaac93de03c278203)
