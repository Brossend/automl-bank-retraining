# Доказательные артефакты проекта

В каталоге опубликованы агрегированные результаты выполненных запусков. Файлы
CSV, JSON и PNG скопированы из локальных отчётов без пересчёта или редактирования.
`SHA256SUMS` позволяет проверить их целостность командой `cd evidence && sha256sum -c SHA256SUMS`.

| Каталог | Источник | Что показывает |
| --- | --- | --- |
| [monitoring/](monitoring/) | `reports/drift/{no_drift,contact_drift}/` | PSI по признакам и решения мониторинга в контрольном и дрейфующем окнах |
| [validation/](validation/) | `reports/retraining/stage5-main/054c5bfd1009433fb870d2199a02c222/` | Ранжирование шести алгоритмов PyCaret, результаты CV и метрики A/B на отдельной выборке Validation |
| [ab/](ab/) | `reports/ab/evaluation/ab-eval-stage9-50-50/` | Распределение трафика, метрики, матрицы ошибок, SRM, перестановочный тест, bootstrap и 95% CI, решение и состояния Registry |
| [integration/](integration/) | `reports/integration/` | Выполненные сценарии изолированного Docker smoke, проверки выпуска и сведения об окружении |
| [figures/](figures/) | `reports/figures/{drift,retraining,ab,integration}/` | Оригинальные графики и снимки MLflow и GitLab |

`integration/stage13-historical-audit.json` — результат повторного аудита сохранённых
артефактов. Он подтвердил исходные метрики на 6 785 наблюдениях, `inconclusive` и
`promote_allowed=false`. Успешный синтетический выпуск в `integration/smoke_scenarios.json`
относится к временному тестовому Registry. Для рабочих моделей решение сохранено
в [ab/release_decision.json](ab/release_decision.json).

Раздельные инструкции для воспроизведения находятся в документации по
[PSI](../docs/stage-4-drift.md), [PyCaret](../docs/stage-5-automl.md),
[A/B](../docs/stage-9-ab-evaluation.md) и [Docker](../docs/stage-10-integration.md).
В рабочем окружении с исходной SQLite и сохранёнными артефактами проверка A/B запускается
командой `python -m src.manage_ab audit-evaluation`. Она пересчитывает статистику по завершённому
эксперименту. Локальные журналы входов и прогнозов, SQLite, веса моделей, датасеты и секреты
за пределами этого каталога.
