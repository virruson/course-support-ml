# Как запустить и проверить проект

Проект классифицирует обращения в магазин онлайн-курсов.

Мои результаты и версии моделей описаны в [project_passport.md](project_passport.md).

## 0. Требования

- Установленный и запущенный Docker Engine с командой `docker compose`.
- Свободные порты `5000` для MLflow, `8080` для Airflow и `8000` для API.

Команды можно выполнять в Bash или Zsh. Python уже установлен в контейнерах.

## 1. Скачать репозиторий и запустить MLflow и Airflow

```bash
git clone https://github.com/virruson/course-support-ml.git
cd course-support-ml
docker compose up -d --build --wait --wait-timeout 120 mlflow airflow # у меня сборка заняла 225.6s
docker compose ps
```

Остальные команды тоже выполняются из папки `course-support-ml`. Дождитесь, пока MLflow получит статус `healthy`, а DAG `course_support_release` появится в списке Airflow. Если список пока пуст, подождите и повторите команду.

```bash
docker compose exec -T airflow airflow dags list
```

## 2. Обучить и сравнить модели

Выполните три команды по отдельности. Для `v1` и `v2` код возврата `1` ожидаемый. Их точность ниже 80%, результаты сохраняются в MLflow.

```bash
docker compose exec -T airflow /home/airflow/model-venv/bin/python /workspace/train.py --version v1
docker compose exec -T airflow /home/airflow/model-venv/bin/python /workspace/train.py --version v2
docker compose exec -T airflow /home/airflow/model-venv/bin/python /workspace/train.py --version v3
```

| Модель | Точность на `eval-v1` | Порог 80% |
|---|---:|---|
| `v1`, базовая | 10 из 15, 66,67% | Не прошла |
| `v2` | 11 из 15, 73,33% | Не прошла |
| `v3`, для выпуска | 14 из 15, 93,33% | Прошла |

В [MLflow](http://127.0.0.1:5000) откройте эксперимент `course-support-ml`. В запусках видны точность, команда обучения, Git-коммит и хеши данных. Во вкладке **Artifacts** лежит `eval_report.json` с матрицей ошибок.

## 3. Проверить выпуск в Airflow

Сначала выпустите `v3`. Вторая команда показывает состояние задач. Повторите ее, когда запуск завершится.

```bash
docker compose exec -T airflow airflow dags trigger --run-id check-v3 \
  --conf '{"model_version":"v3"}' course_support_release
docker compose exec -T airflow airflow tasks states-for-dag-run course_support_release check-v3
```

Все четыре задачи должны завершиться со статусом `success`. В разделе **Models** в MLflow у модели `course-support-classifier` появится версия `1` с алиасом `active`.

Проверьте блокировку `v1` и повторный выпуск `v3`. Дождитесь завершения каждого запуска перед проверкой его задач. При повторном выполнении команд укажите новые `--run-id`.

```bash
docker compose exec -T airflow airflow dags trigger --run-id check-v1 \
  --conf '{"model_version":"v1"}' course_support_release
docker compose exec -T airflow airflow tasks states-for-dag-run course_support_release check-v1

docker compose exec -T airflow airflow dags trigger --run-id check-v3-repeat \
  --conf '{"model_version":"v3"}' course_support_release
docker compose exec -T airflow airflow tasks states-for-dag-run course_support_release check-v3-repeat
```

У `check-v1` задача `check_quality` должна завершиться со статусом `failed`, а `release_model` со статусом `upstream_failed`. У `check-v3-repeat` все задачи должны пройти. В реестре останется одна версия с алиасом `active`.

Граф задач и результаты запусков также можно посмотреть в [Airflow](http://127.0.0.1:8080). Логин `admin`. Airflow выводит пароль в лог при первой инициализации. При повторном запуске используется пароль, сохраненный в томе `airflow-data`.

Чтобы посмотреть текущий пароль, выполните команду и возьмите значение поля `admin`.

```bash
docker compose exec -T airflow cat /opt/airflow/simple_auth_manager_passwords.json.generated
```

## 4. Запустить и проверить API

```bash
docker compose up -d --build --wait --wait-timeout 120 api # тут сборка прошла за 154.9s
curl -fsS -w '\n' http://127.0.0.1:8000/health
curl -fsS -w '\n' http://127.0.0.1:8000/version
curl -fsS -w '\n' -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"Хочу вернуть деньги за курс"}'
curl -sS -i -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":""}'
```

| Запрос | Что посмотреть |
|---|---|
| `/health` | Статус `ok`. |
| `/version` | Модель `v3`, версия реестра `1` и ID запуска MLflow. |
| `/predict` с обращением о возврате | Категория `Возвраты`, версия `v3` и `request_id`. |
| `/predict` с пустым текстом | Код `422` и ошибка `text_empty`. |

## 5. Посмотреть журнал, качество и тесты

```bash
docker compose exec -T airflow /home/airflow/model-venv/bin/python /workspace/monitor.py --url http://api:8000
docker compose logs --tail=30 api
docker compose exec -T -w /workspace airflow /home/airflow/model-venv/bin/python -m unittest discover -s tests -v
```

Скрипт показывает точность на 10 новых обращениях и время ответа API. Ожидается 10 из 10 правильных ответов. Запрос из 501 символа отдельно возвращает `422`. В журнале видны `request_id`, время выполнения, статус и версия модели. Исходный текст обращения в журнал не записывается. В конце тестов должно быть `Ran 11 tests` и `OK`. [GitHub Actions](https://github.com/virruson/course-support-ml/actions)

## 6. Проверить откат

На чистой копии текущая версия реестра `1`. Для проверки отката повторно обучите `v3` и выпустите результат нового обучения. Это создаст версию `2` в реестре.

```bash
docker compose exec -T airflow /home/airflow/model-venv/bin/python /workspace/train.py --version v3
docker compose exec -T airflow airflow dags trigger --run-id check-v3-update \
  --conf '{"model_version":"v3"}' course_support_release
docker compose exec -T airflow airflow tasks states-for-dag-run course_support_release check-v3-update
```

Когда все задачи пройдут, перезапустите API и проверьте, что `/version` показывает `registry_version` со значением `2`.

```bash
docker compose --profile api restart api
docker compose up -d --wait --wait-timeout 120 api
curl -fsS -w '\n' http://127.0.0.1:8000/version
```

Верните алиас `active` на версию `1` и перезапустите API. После этого `/version` должен показать версию `1`, а запрос на возврат должен снова получить категорию `Возвраты`.

```bash
docker compose exec -T airflow /home/airflow/model-venv/bin/python -c \
  'from mlflow import MlflowClient; MlflowClient().set_registered_model_alias("course-support-classifier", "active", "1")'
docker compose --profile api restart api
docker compose up -d --wait --wait-timeout 120 api
curl -fsS -w '\n' http://127.0.0.1:8000/version
curl -fsS -w '\n' http://127.0.0.1:8000/health
curl -fsS -w '\n' -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"Хочу вернуть деньги за курс"}'
```

## 7. Остановить контейнеры

```bash
docker compose --profile api down
```
