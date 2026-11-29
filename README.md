# Final Project: SOC Incident Triage on Microsoft GUIDE

Команда: Mainul Kabir, Evgenii Volkov. Драфт proposal: `docs/GradSoccer_proposal_draft.pdf`.

## Структура папки

```
data/raw/         исходные CSV с Kaggle (в git/Canvas не класть: 3.5 ГБ)
data/processed/   агрегированные таблицы (parquet), одна строка = один инцидент
notebooks/        ноутбуки по этапам (01_eda, 02_cleaning, ...)
src/              общий код (загрузка, агрегация, метрики)
reports/figures/  графики для отчёта
docs/             proposal, статьи, заметки
```

## Датасет: проверенные факты (2026-10-27)

Файлы на Kaggle (`Microsoft/microsoft-security-incident-prediction`, лицензия CDLA-2.0):

| файл | размер | что это |
|---|---|---|
| GUIDE_Train.csv | 2.43 ГБ | evidence-уровень, 70% |
| GUIDE_Test.csv | 1.09 ГБ | evidence-уровень, 30% |
| GUIDE_Test_Queue_Rankings.csv | 136 КБ | **новый файл (июль 2026)**: экспертные приоритеты инцидентов в очередях SOC (OrgId, IncidentId, Rank, Split) |

Из статьи Freitas et al. (arXiv:2407.09017):
- 13M evidence, 1.6M alerts, 1M инцидентов; 6.1k организаций, 9.1k детекторов, 441 техника MITRE, 33 типа сущностей; две недели данных
- 45 полей; split 70/30, стратифицирован по IncidentGrade, OrgId и DetectorId
- анонимизация: SHA1, затем случайные ID; к timestamp добавлен шум
- метки: IncidentGrade (TP/BP/FP); ActionGrouped/ActionGranular = метки *другой* задачи (remediation), их нельзя брать признаками для triage
- 81% ошибок их модели: путаница BP с TP/FP; у BP нет стандартного определения (шум в метках)
- 0.87 F1 / 0.87 P / 0.86 R в статье относятся к их внутренней модели по регионам, **это не бенчмарк на GUIDE**

Вторая статья: Freitas, Gharib, Magenheim, *Adaptive Incident Prioritization for Security Operations at Scale*, arXiv:2607.16963 (июль 2026). Ранжирование очереди, 499 очередей и 9,980 инцидентов с экспертными метками, Precision@10 = 92.8%.

## Ссылки

- Freitas, S., Kalajdjieski, J., Gharib, A., & McCann, R. (2024). *AI-Driven Guided Response for Security Operation Centers with Microsoft Copilot for Security.* arXiv:2407.09017. https://arxiv.org/abs/2407.09017
- Freitas, S., Gharib, A., & Magenheim, M. (2026). *Adaptive Incident Prioritization for Security Operations at Scale.* arXiv:2607.16963. https://arxiv.org/abs/2607.16963
- Kaggle: https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction

## Proposal

- драфт: `docs/GradSoccer_proposal_draft.pdf`
- финальный: `docs/GradSoccer.docx` + `docs/GradSoccer.pdf`, собран скриптом 2026-10-27

## Проверено на данных (2026-10-27, DuckDB, `data/processed/guide.duckdb`: таблицы train / test / queue)

- [x] **ключ инцидента = (OrgId, IncidentId)**: IncidentId повторяется между организациями. Train: 9,516,837 строк, 730,778 инцидентов; test: 4,147,992 строк, 303,220 инцидентов
- [x] **инциденты train/test не пересекаются** (0 общих пар). Но 4,054 из 4,400 test-организаций есть в train, и 40% пар (OrgId, AlertId) из test встречаются в train (алерт может входить в несколько инцидентов: 295,643 таких в train)
- [x] IncidentGrade постоянен внутри инцидента; в test меток всегда хватает, в train 23,670 инцидентов (3.2%) без метки
- [x] классы по строкам: BP 43.2 / TP 34.9 / FP 21.4%; **по инцидентам: BP 47.4 / FP 29.4 / TP 19.9%** (у TP больше evidence: в среднем 22.8 против 9–12)
- [x] заглушки вместо NaN: самое частое значение = «нет сущности», например DeviceId 98799 (96.2%), Sha256 138268 (92.3%), IpAddress 360606 (77.1%), AccountSid 441377 (76.3%), Url 160396 (92.8%)
- [x] настоящие NULL: ActionGrouped/Granular 99.4%, ThreatFamily 99.2%, EmailClusterId 99.0%, Roles 97.7%, AntispamDirection 98.1%, SuspicionLevel 84.8%, LastVerdict 76.5%, MitreTechniques 57.5% (1,193 комбинаций, формат `T1078;T1078.004`)
- [x] смысловые строки: Category (20), EntityType (33), EvidenceRole (2), MitreTechniques, ThreatFamily, LastVerdict, SuspicionLevel; AlertTitle, DetectorId и все сущности являются анонимными числами
- [x] время: 2023-11-20 … 2024-06-17, но 91% строк train в июне 2024 (пик 3–14 июня); ранние даты являются хвостом. Временной split возможен по дням июня
- [x] `Usage` в test: Public 2.92M / Private 1.23M строк (как в Kaggle-соревновании)
- [x] дубликаты (без Id): 22,559 в train, 104 в test
- [x] организации сильно неравны: медиана 7 инцидентов, p99 = 2,314, максимум 28,522; топ-10 организаций дают 20% инцидентов
- [x] **GUIDE_Test_Queue_Rankings.csv**: колонки OrgId, IncidentId, QueueRank; 499 организаций × ровно 20 инцидентов, ранги 1–20; все 9,980 инцидентов есть в test, в train их нет. Состав: BP 5,486 / FP 2,279 / TP 2,215; **средний ранг почти одинаковый для всех классов (10.4–10.5)**

## Окружение (Windows ARM64, 16 ГБ RAM)

- есть ARM64-колёса: polars, duckdb, xgboost, shap, seaborn, kaggle
- **нет ARM64-колёс: lightgbm, catboost, pyarrow** → на этой машине XGBoost + sklearn `HistGradientBoostingClassifier`; LightGBM можно запустить на второй (x86) Windows-машине пользователя; parquet пишем через polars/duckdb
- в venv установлены duckdb 2.0.0, polars 2.1.0
- 9.5M строк × 45 колонок в pandas на 16 ГБ впритык → агрегацию evidence→incident делаем в DuckDB/Polars, а модели строим в pandas/sklearn на таблице из ~1M строк

