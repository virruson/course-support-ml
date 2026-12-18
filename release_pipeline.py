import argparse
import json
import sys
from contextlib import redirect_stdout
from os import getenv

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.metrics import accuracy_score

from train import (
    EVAL_SHA256,
    EVAL_VERSION,
    EXPERIMENT_NAME,
    QUALITY_THRESHOLD,
    TRAIN_FILES,
    VERSIONS,
    load_csv,
    validate_text,
)


MODEL_NAME = "course-support-classifier"
ACTIVE_ALIAS = "active"


def prepare(client, request):
    version = request["model_version"]
    train_file, _ = VERSIONS[version]
    train_hash = TRAIN_FILES[train_file]
    load_csv(train_file, train_hash)
    load_csv("eval.csv", EVAL_SHA256)

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise ValueError(f"В MLflow нет эксперимента {EXPERIMENT_NAME}.")

    # берем последний завершенный запуск с зафиксированным кодом и нужными данными
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=(
            "attributes.status = 'FINISHED' AND tags.git_dirty = 'false' "
            f"AND tags.model_version = '{version}' "
            f"AND tags.train_sha256 = '{train_hash}' "
            f"AND tags.eval_sha256 = '{EVAL_SHA256}'"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs or not runs[0].outputs or len(runs[0].outputs.model_outputs) != 1:
        raise ValueError(f"Для {version} нужен завершенный запуск с одной сохраненной моделью.")

    run = runs[0]
    return {
        "model_version": version,
        "run_id": run.info.run_id,
        "model_uri": f"models:/{run.outputs.model_outputs[0].model_id}",
        "eval_version": EVAL_VERSION,
        "git_commit": run.data.tags["git_commit"],
    }


def evaluate(_client, candidate):
    eval_rows = load_csv("eval.csv", EVAL_SHA256)
    for row in eval_rows:
        if validate_text(row["text"]) != (row["expected_error"] or None):
            raise ValueError(f"Проверка ввода не пройдена для {row['id']}.")

    valid_rows = [row for row in eval_rows if row["expected_category"]]
    model = mlflow.sklearn.load_model(candidate["model_uri"])
    predictions = model.predict([row["text"].strip() for row in valid_rows])
    expected = [row["expected_category"] for row in valid_rows]
    return {
        **candidate,
        "accuracy": float(accuracy_score(expected, predictions)),
        "valid_eval_count": len(valid_rows),
        "invalid_checks_passed": len(eval_rows) - len(valid_rows),
        "threshold": QUALITY_THRESHOLD,
    }


def publish(client, result):
    if result["accuracy"] < QUALITY_THRESHOLD:
        raise ValueError("Эта модель не прошла порог качества.")

    # если модель из этого запуска уже в Registry, берем существующую версию
    versions = client.search_model_versions(f"name = '{MODEL_NAME}'")
    registered = next(
        (
            version for version in versions
            if version.run_id == result["run_id"] and version.source == result["model_uri"]
        ),
        None,
    )
    if registered is None:
        registered = mlflow.register_model(result["model_uri"], MODEL_NAME)

    client.set_registered_model_alias(MODEL_NAME, ACTIVE_ALIAS, registered.version)
    return {
        "run_id": result["run_id"],
        "registered_model": MODEL_NAME,
        "registry_version": registered.version,
        "alias": ACTIVE_ALIAS,
    }


def main():
    steps = {"prepare": prepare, "evaluate": evaluate, "publish": publish}
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=steps)
    parser.add_argument("payload", type=json.loads)
    args = parser.parse_args()

    mlflow.set_tracking_uri(getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    # на stdout оставляем JSON для Airflow. Сообщения MLflow идут в лог задачи
    with redirect_stdout(sys.stderr):
        result = steps[args.step](MlflowClient(), args.payload)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
