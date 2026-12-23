# PhishGuard — детекция фишинговых URL на PhiUSIIL

Бинарная классификация фишинговых и легитимных URL на датасете
[PhiUSIIL Phishing URL](https://archive.ics.uci.edu/dataset/967) (235 795 URL, 56 колонок).
Три приоритета:

1. **Честная валидация** — без утечек: train/test не пересекаются по зарегистрированным
   доменам, явный аудит «шорткатов» датасета.
2. **Контроль FPR** — порог выбирается под целевой False Positive Rate (доля
   заблокированных легитимных сайтов), а не остаётся 0.5.
3. **Объяснимость** — TreeSHAP-вклады признаков для каждого предсказания, глобальная
   важность и разбор false positives / false negatives.

Полные отчёты: [`reports/data_audit.md`](reports/data_audit.md) (аудит данных),
[`reports/results.md`](reports/results.md) (метрики, важность, ошибки),
[`docs/defense_notes.md`](docs/defense_notes.md) (шпаргалка к защите).

## Главные результаты

Hold-out test: 47 074 URL (26 970 легитимных / 20 104 фишинговых) с доменами, которых нет
в train. Порог подобран на out-of-fold предсказаниях train под **FPR ≤ 0.5%** и заморожен.
Положительный класс = фишинг.

| Набор признаков / модель | ROC-AUC | PR-AUC | Recall | FPR | Precision | FP | FN |
|---|---|---|---|---|---|---|---|
| `full` / LightGBM (верхняя граница, с шорткатами) | 1.0000 | 1.0000 | 0.9999 | 0.0000 | 1.0000 | 0 | 2 |
| `robust` / LogisticRegression (baseline) | 0.9999 | 0.9999 | 0.9975 | 0.0058 | 0.9922 | 157 | 50 |
| `robust` / RandomForest (baseline) | 0.9999 | 0.9999 | 0.9983 | 0.0053 | 0.9929 | 144 | 34 |
| **`robust` / LightGBM (основная модель)** | **1.0000** | **1.0000** | **0.9991** | **0.0054** | **0.9928** | **145** | **18** |
| `robust_no_size` / LightGBM (абляция) | 0.9986 | 0.9982 | 0.9521 | 0.0047 | 0.9934 | 128 | 962 |
| `url_host` / LogisticRegression | 0.8798 | 0.8907 | 0.5499 | 0.0069 | 0.9835 | 186 | 9048 |
| `url_host` / RandomForest | 0.8877 | 0.9002 | 0.6429 | 0.0052 | 0.9893 | 140 | 7179 |
| **`url_host` / LightGBM (модель для живых URL)** | **0.8990** | **0.9083** | **0.6456** | **0.0046** | **0.9906** | **123** | **7125** |

Как это читать:

* **`full` ≈ 100%** — не заслуга модели, а свойство датасета: `URLSimilarityIndex` равен
  100 у *всех* легитимных URL (это сходство со списком легитимных сайтов авторов, т.е.
  признак производный от метки), а легитимные URL всегда имеют вид `https://www.<домен>`.
* **`robust`** (20 шорткат-признаков удалены) остаётся почти идеальным за счёт контента
  страницы: легитимные примеры — полноценные главные страницы популярных сайтов,
  фишинговые — маленькие страницы (`LineOfCode`, `NoOfSelfRef`, `NoOfExternalRef`).
* **Абляция `robust_no_size`** (ещё −8 признаков «объёма страницы») снижает recall до
  95.2% при близком FPR — объём страницы действительно главный сигнал.
* **`url_host`** — только лексика hostname, без загрузки страницы и без артефактов
  схемы/`www`/пути. Это честная оценка «по одной строке URL»: AUC ≈ 0.90, при FPR 0.46%
  ловится 65% фишинга; при пороге 0.5 recall 70.5%, но FPR 3.1% (в 6.7 раза больше).
* **Group vs random CV** (`url_host`, LightGBM): случайное разбиение завышает ROC-AUC
  0.910 vs 0.895 и recall@FPR=0.1% 0.585 vs 0.533 — модель «запоминает» хостинги
  (`web.app`, `firebaseapp.com`, …), если они попадают и в train, и в test.

> **Исправление.** В первой версии `robust` было убрано 12 шорткатов. Разбор SHAP в демо показал
> остаточный артефакт: `NoOfSubDomain` и `DomainLength` учитывают `www`, который есть у всех
> легитимных URL, а счётчики `?`, `=`, `&` и признаки обфускации у них всегда 0, потому что нет
> пути. Эти 8 признаков удалены, модели переобучены: FN `robust` 6 → 18, FP 129 → 145, recall
> `robust_no_size` 97.3% → 95.2%. Замена сделана ради корректности, а не метрик, но test после
> неё посчитан повторно.

![ROC/PR](reports/figures/roc_pr_test.png)

---

## 1. Архитектура и структура репозитория

```
data/raw/PhiUSIIL_Phishing_URL_Dataset.csv   (не в git; scripts/download_data.py)
        │
phishguard/data.py        загрузка → проверка схемы → цель is_phishing = 1 - label
                          → удаление дублей URL → ключ группы = зарегистрированный домен
phishguard/audit.py       дисбаланс, пропуски, дубли, утечка FILENAME, артефакты формата URL,
                          AUC каждого признака по отдельности → reports/data_audit.md
phishguard/features.py    наборы признаков full / robust / robust_no_size (колонки датасета)
                          и url_host (собственные лексические признаки hostname)
phishguard/models.py      sklearn Pipeline: LogisticRegression, RandomForest, LightGBM
                          (вся предобработка внутри пайплайна → обучается в каждом фолде)
phishguard/evaluate.py    StratifiedGroupKFold, метрики, выбор порога под целевой FPR
phishguard/explain.py     TreeSHAP через LightGBM pred_contrib (глобально и по объекту)
phishguard/error_analysis.py  таблицы FP/FN с SHAP-причинами, ошибки по TLD/доменам
phishguard/train.py       оркестрация → models/*.joblib, models/metadata.json, reports/*
phishguard/inference.py   класс Predictor (общий для CLI и API)
phishguard/cli.py         демо в терминале
api/app.py                FastAPI: REST + одностраничный HTML-интерфейс
tests/                    unit- и smoke-тесты (на синтетике, датасет не нужен)
reports/                  сгенерированные отчёты и графики (закоммичены)
```

## 2. Запуск

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Обученные модели уже лежат в models/ (sklearn 1.9.1, lightgbm 4.7.0, Python 3.13) —
# демо и тесты работают без датасета. Для переобучения:
python scripts/download_data.py      # UCI + проверка sha256; или --csv путь/к/файлу.csv
python -m phishguard.audit           # → reports/data_audit.md
python -m phishguard.train           # ~7–9 мин на 4 ядрах; --fast — smoke-прогон за ~1 мин
pytest -q                            # 20 тестов

# демо
python -m phishguard.cli https://www.wikipedia.org http://secure-login.paypa1-verify.top/x
python -m phishguard.cli --file urls.txt
python -m phishguard.cli --samples 5                   # строки из test, модель robust
python -m phishguard.cli --samples 5 --feature-set full
uvicorn api.app:app --reload                           # http://127.0.0.1:8000, Swagger: /docs
```

| метод | путь | вход | модель |
|---|---|---|---|
| POST | `/predict/url` | `{"urls": [...], "top_k": 5}` | `url_host` |
| POST | `/predict/features` | `{"rows": [{<колонки PhiUSIIL>}], "feature_set": "robust"}` | `robust` / `robust_no_size` / `full` |
| GET | `/samples?n=5&feature_set=robust` | случайные строки из test с истинной меткой | — |
| GET | `/model-info`, `/health` | | |

Каждый ответ содержит `phishing_score`, замороженный `threshold`, `verdict` и
`top_reasons` (признак, значение, SHAP-вклад, направление).

## 3. Данные: факты и явные предположения

Всё проверяется кодом (`data.validate_schema`, `audit.py`); числа — из `reports/data_audit.md`.

| # | Факт / предположение | Как учтено |
|---|---|---|
| A1 | 56 колонок: `FILENAME`, `URL`, `Domain`, `TLD`, `Title`, 50 числовых признаков, `label`. Имена — ровно как в CSV, включая опечатки авторов (`NoOfDegitsInURL`, `SpacialCharRatioInURL`). | Схема проверяется при загрузке; нет колонки → ошибка. Файл начинается с BOM → `encoding="utf-8-sig"`. |
| A2 | **`label = 1` — легитимный**, `0` — фишинг (134 850 vs 100 945; все URL с label=1 вида `https://www.<домен>`). | Цель `is_phishing = 1 - label`: положительный класс — фишинг, Recall/FPR имеют обычный смысл. |
| A3 | Пропусков нет; 425 точных дублей URL, конфликтов меток нет. | Импутация медианой оставлена как защита; дубли удалены → 235 370 строк. |
| A4 | Умеренный дисбаланс (42.7% фишинга). | Без ресемплинга; ошибки контролируются порогом. |
| A5 | `FILENAME` (id файла краулинга) связан с меткой (партии краулинга). | Никогда не используется как признак. |
| A6 | `URLSimilarityIndex` = 100 у 100% легитимных (и у 0.8% фишинга); `IsHTTPS` = 1 у 100% легитимных; у легитимных нет пути в URL; `NoOfSubDomain` и `DomainLength` включают `www`, поэтому `NoOfSubDomain` = 0 бывает только у фишинга. | Вынесены в `config.SHORTCUT_FEATURES` и удалены из основной модели. |
| A7 | Хостинги (`web.app` 5.7k, `firebaseapp.com` 5.5k, `repl.co` 3.7k, `weeblysite.com` 3.1k, …) содержат тысячи фишинговых URL. | Разбиение по **зарегистрированному домену** (эвристика eTLD+1 без PSL) через `StratifiedGroupKFold`: в test только невиданные домены/платформы. |
| A8 | Контентные признаки (`LineOfCode`, `NoOfExternalRef`, …) требуют загруженной HTML-страницы, из строки URL их не получить. | Живые URL в демо идут через отдельную модель `url_host`. |

## 4. Методика

**Наборы признаков** (`phishguard/config.py`):

| набор | признаки | назначение |
|---|---|---|
| `full` | все 50 числовых колонок | верхняя граница, содержит шорткаты |
| `robust` | `full` − 20 шорткатов (URLSimilarityIndex, IsHTTPS, длины/счётчики символов URL, признаки с `www` и признаки пути/query) = 30 признаков | **основная модель** для строк датасета |
| `robust_no_size` | `robust` − 8 признаков объёма страницы | абляция |
| `url_host` | 17 собственных лексических признаков **hostname** (схема, `www.`, порт, путь отброшены) + TLD через target encoding | модель только по URL для живого демо |

**Модели**: LogisticRegression (signed log1p + стандартизация) и RandomForest — baseline,
LightGBM — основная. Вся предобработка (масштабирование, `TargetEncoder` с внутренним
cross-fitting) внутри sklearn `Pipeline` → переобучается в каждом фолде, утечки нет.

**Протокол валидации** (`phishguard/train.py`):

1. 20% зарегистрированных доменов → **test** (не участвует в выборе порога и моделей).
2. На train: 5-fold `StratifiedGroupKFold` → out-of-fold (OOF) скоры для каждой модели.
3. **Порог** = максимальный recall при OOF FPR ≤ `target_fpr` (по умолчанию 0.5%); если
   одинаковый recall дают несколько порогов — середина зазора (минимум FP, максимум
   запаса). Порог замораживается.
4. Переобучение на всём train, оценка на test при 0.5 и при замороженном пороге.
5. Контроль: random CV vs group CV на тех же данных — насколько наивное разбиение
   завышает качество.

**Метрики**: ROC-AUC, PR-AUC, recall@FPR ∈ {0.1%, 0.5%, 1%}; в рабочей точке —
precision, recall, FPR, число FP/FN. FPR — «бизнес»-метрика (заблокированные нормальные
сайты), recall — метрика безопасности (пойманный фишинг). Целевой FPR меняется
`python -m phishguard.train --target-fpr 0.001`.

**Объяснимость**: встроенный в LightGBM точный TreeSHAP (`pred_contrib=True`), значения в
log-odds; положительный вклад → к фишингу. Глобальная важность = mean |SHAP| на выборке
test, направление = корреляция значения признака с его SHAP.

![SHAP](reports/figures/shap_importance.png)

## 5. Ограничения

* PhiUSIIL **прост по построению**: легитимные — главные страницы популярных сайтов,
  фишинг — живые фишинговые страницы, собранные иначе. Почти идеальные метрики на
  `full`/`robust` измеряют этот разрыв и не являются оценкой для продакшена.
* Даже признаки hostname смещены: легитимный host почти всегда равен голому домену,
  поэтому поддомены (`docs.google.com`) тянут к фишингу — это видно в демо и в FP
  `url_host`. В продакшене нужны легитимные поддомены/глубокие ссылки в обучении и
  allow-list популярных доменов.
* В датасете нет времени → нет temporal-валидации; фишинг быстро дрейфует, нужен
  мониторинг FPR и переобучение.
* Порог, подобранный на OOF, переносится на test приблизительно (у `robust` / LightGBM FPR
  на test 0.54%, у baseline-моделей 0.52–0.69% при цели 0.5%); для жёсткой гарантии берите запас по `target_fpr`.
* `registered_domain` — эвристика без public suffix list; для группировки достаточно.
