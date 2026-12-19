# Классификатор обращений в магазин онлайн-курсов

Модель на scikit-learn принимает текст обращения и выбирает одну из пяти категорий. Я обучил и проверил модели локально на CPU.

## Сначала я сравнил модели в Jupyter (потом уже подключил докер для воспроизводимости в тч)
### Проверка из чистой копии

Понадобятся Git и Python 3.14. Нужно просто выполнить команды из папки репозитория. Для этой проверки используется отдельная локальная база MLflow mlflow-local.db.

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export MLFLOW_TRACKING_URI=sqlite:///mlflow-local.db
```

Для обучения и проверки трех версий на одном наборе надо апусктить команды по отдельности. Для v1 и v2 код возврата 1 означает, что точность ниже порога 80%. Все три запуска сохранятся в MLflow.

```bash
.venv/bin/python train.py --version v1
.venv/bin/python train.py --version v2
.venv/bin/python train.py --version v3
```

В той же сессии терминала надо выпустить v3 и запустить API. При выпуске скрипт выбирает запуск с git_dirty=false, повторно оценивает модель и проверяет порог.

```bash
candidate=$(.venv/bin/python release_pipeline.py prepare '{"model_version":"v3"}')
evaluation=$(.venv/bin/python release_pipeline.py evaluate "$candidate")
.venv/bin/python release_pipeline.py publish "$evaluation"
.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000 --no-access-log
```

Так можно проверить API

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/version
curl -fsS -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"Хочу вернуть деньги за курс"}'
```

/health возвращает status: ok. /version показывает версию модели, номер в реестре и ID запуска MLflow. В ответе /predict есть категория, версия модели и request_id. Пустой текст и текст длиннее 500 символов возвращают код 422. При старте API загружает модель с алиасом active. После смены алиаса перезапусти API.

## Запуск в Docker

Для запуска докера:

### Первый запуск

```bash
docker compose up -d --build mlflow airflow
docker compose ps
```

- [MLflow](http://127.0.0.1:5000). В интерфейсе можно открыть эксперимент course-support-ml и раздел Models.
- [Airflow](http://127.0.0.1:8080). Логин admin. На первом запуске пароль появится в логах.

```bash
docker compose logs airflow
```

Когда в логах появится Airflow is ready, можно открыть интерфейс. Настройки и история Airflow хранятся в томе airflow-data, а файлы DAG будут загружаться из папки dags/.

Чтобы добавить активную модель, надо обучить v3 по разделу [Обучение и оценка](#обучение-и-оценка) и выпусти ее по разделу [Проверка выпуска в Airflow](#проверка-выпуска-в-airflow).

### Запуск всех сервисов после выпуска модели

Когда в MLflow есть модель с алиасом active, одной командой запускаются MLflow, Airflow и FastAPI.

```bash
docker compose --profile api up -d --build --wait --wait-timeout 120
```

Запросы для проверки сервиса приведены в разделе [API в Docker](#api-в-docker).

## Обучение и оценка

```bash
docker compose exec airflow /home/airflow/model-venv/bin/python /workspace/train.py --version v1
docker compose exec airflow /home/airflow/model-venv/bin/python /workspace/train.py --version v2
docker compose exec airflow /home/airflow/model-venv/bin/python /workspace/train.py --version v3
```

- Для v1 я использовал отдельные слова и обучил модель на train.csv.
- Для v2 я добавил пары слов и использовал тот же файл.
- Для v3 я сохранил признаки v2 и обучил модель на train_v2.csv.

Все версии используют один проверочный набор eval-v1. При точности ниже 80% скрипт сохраняет запуск и возвращает код 1. При проходе порога возвращает код 0.

В эксперименте course-support-ml в MLflow я сохранил точность, параметры модели, Git-коммит, хеши данных, отчет eval_report.json и обученную модель classifier. Новые запуски также сохраняют точную команду run_command и версию подготовки текста preprocessing_version. Тег git_dirty показывает, были ли незакоммиченные правки в скрипте, зависимостях или данных. Для отчета используй запуск после коммита.

train.csv содержит 100 учебных обращений. В train_v2.csv добавил 40 новых примеров, по 8 на категорию. Для оценки использовал отдельный eval.csv версии eval-v1. В нем 20 обращений, включая 5 с некорректным вводом. Подготовка текста версии 1 удаляет пробелы по краям и строит признаки TF-IDF. Диапазон n-грамм хранится в параметре ngram_range, seed обучения хранится в random_state. Версии Python, scikit-learn и MLflow записываются при каждом обучении. Зависимости модели сохраняются рядом с ее файлом.

## Проверка выпуска в Airflow

Надо открыть [Airflow](http://127.0.0.1:8080) и выбрать DAG course_support_release. И запускать его вручную с параметром model_version. DAG берет последний завершенный запуск этой версии с git_dirty=false, сверяет хеши данных и заново оценивает сохраненную модель на eval-v1.

Первый выпуск v3 можно выполнить из терминала

```bash
docker compose exec airflow airflow dags list
docker compose exec airflow airflow dags trigger --run-id first-release-v3 \
  --conf '{"model_version":"v3"}' course_support_release
docker compose exec airflow airflow tasks states-for-dag-run course_support_release first-release-v3
```

| Запуск | Что должно произойти |
|---|---|
| v3 | Точность 14 из 15. Все четыре шага проходят. Алиас active указывает на версию модели из этого запуска. Для уже зарегистрированной v3 это версия 1. |
| v1 | Точность 10 из 15. Шаг check_quality блокирует выпуск. В Registry алиас active остается у v3. |
| v3 повторно | DAG переиспользует версию Registry из того же запуска MLflow. Новая версия в Registry не появляется. |

Точность видна в логе задачи evaluate_model. Активную версию можно смотреть в разделе **Model registry** у модели course-support-classifier

## API в Docker

После выпуска модели собрал образ course-support-ml-api:local и запустил только API с его зависимостью MLflow.

```bash
docker compose build api
docker compose up -d --wait --wait-timeout 120 api
docker compose ps api
```

Проверил, что у контейнера статус healthy

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"Хочу вернуть деньги за курс"}'
```

В ответе /health status: ok. В ответе /predict - категория Возвраты, версия v3 и request_id.

## Локальные тесты

После установки зависимостей из requirements.txt проверил тесты

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Тесты проверяют три маршрута API, пустой, слишком длинный и некорректный ввод, порог выпуска 80% и повторный выпуск модели. Для проверки используются тестовая модель и подставной реестр MLflow. это пока без контейнеров

GitHub Actions запустит те же тесты при пуше и при открытии или обновлении pull request.

## Мониторинг и откат

После запуска API проверил качество на 10 новых учебных обращениях из data/monitor.csv. Команда показывает точность, ошибки классификации, коды ответа и время ответа API. Отдельный запрос на 501 символ должен вернуть 422.

```bash
python3 monitor.py
docker compose logs --no-log-prefix api | grep '"event": "request"'
```

Лог хранит request_id, статус, время ответа и время работы модели, версии модели и реестра, длину текста и предсказанную категорию. Текст обращения, заголовки и параметры URL не записываются. Модель работает на CPU и принимает от 1 до 500 символов после удаления пробелов по краям.

После выпуска сотрудник поддержки вручную проверяет категории новых обращений. Если правильная категория становится известна позже, я связываю ее с прогнозом по request_id и сравниваю только обращения с ручной разметкой. При точности ниже 80% - разбираю ошибки и проверяю предыдущую версию на той же выборке. Например, 7 правильных ответов из 10 дают 70%. Если предыдущая версия работает лучше и проходит порог, я понятное дело верну ее.

Перед выпуском нужно сохранить номер текущей версии из registry_version в ответе /version.

```bash
docker compose exec -T airflow /home/airflow/model-venv/bin/python -c \
  'from mlflow import MlflowClient; MlflowClient().set_registered_model_alias("course-support-classifier", "active", "1")'
docker compose restart api
docker compose up -d --wait --wait-timeout 120 api
curl -fsS http://127.0.0.1:8000/version
curl -fsS http://127.0.0.1:8000/health
curl -fsS -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"Хочу вернуть деньги за курс"}'
```

В /version должен появиться сохраненный номер версии. /health должен вернуть ok, а /predict должен вернуть ожидаемую категорию.
