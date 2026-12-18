import argparse
import csv
import platform
import subprocess
import sys
from hashlib import sha256
from io import StringIO
from os import getenv
from pathlib import Path
from shlex import join

import mlflow
import mlflow.sklearn
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
EXPERIMENT_NAME = "course-support-ml"
EVAL_VERSION = "eval-v1"
EVAL_SHA256 = "8e9fcdb1073d59f6ba2c3b442a26e62313bd1cc09b7ac2b020805e6339358077"
QUALITY_THRESHOLD = 0.80
PREPROCESSING_VERSION = 1
MAX_ITER = 1000
RANDOM_STATE = 42

TRAIN_FILES = {
    "train.csv": "ff39f450b7b888a91f14c7d8e4c2db1be09a56724e0d72dbbadbe03142ae8f03",
    "train_v2.csv": "54226249d3a86d660ce9eb95ab04a509a6b5ef2ac67700516d9da09f65abc8fb",
}
VERSIONS = {
    "v1": ("train.csv", (1, 1)),
    "v2": ("train.csv", (1, 2)),
    "v3": ("train_v2.csv", (1, 2)),
}


def load_csv(filename, expected_hash):
    # читаем те же данные, для которых проверили хеш
    content = (DATA_DIR / filename).read_bytes()
    if sha256(content).hexdigest() != expected_hash:
        raise ValueError(f"Файл {filename} изменился. Проверь версию данных.")

    with StringIO(content.decode("utf-8"), newline="") as file:
        return list(csv.DictReader(file))


def validate_text(text):
    length = len(text.strip())
    if length == 0:
        return "text_empty"
    if length > 500:
        return "text_too_long"
    return None


def git_tags():
    # коммит указывает на сохраненный код. Отдельно отмечаем локальные правки
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_DIR, text=True, stderr=subprocess.DEVNULL
        ).strip()
        changes = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "train.py", "requirements.txt", "data/"],
            cwd=PROJECT_DIR,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "unknown", "git_dirty": "unknown"}
    return {"git_commit": commit, "git_dirty": str(bool(changes)).lower()}


def main():
    parser = argparse.ArgumentParser(description="Обучить и проверить одну версию модели.")
    parser.add_argument("--version", choices=VERSIONS, required=True)
    args = parser.parse_args()

    train_file, ngram_range = VERSIONS[args.version]
    train_rows = load_csv(train_file, TRAIN_FILES[train_file])
    eval_rows = load_csv("eval.csv", EVAL_SHA256)

    # проверяем вход отдельно. Пустые и длинные запросы не идут в модель
    validation_failures = [
        row["id"]
        for row in eval_rows
        if validate_text(row["text"]) != (row["expected_error"] or None)
    ]
    if validation_failures:
        print(f"Проверка ввода не пройдена: {', '.join(validation_failures)}.")
        return 1

    valid_rows = [row for row in eval_rows if row["expected_category"]]
    invalid_count = sum(bool(row["expected_error"]) for row in eval_rows)
    mlflow.set_tracking_uri(getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=args.version) as run:
        mlflow.set_tags({
            **git_tags(),
            "model_version": args.version,
            "eval_version": EVAL_VERSION,
            "train_sha256": TRAIN_FILES[train_file],
            "eval_sha256": EVAL_SHA256,
        })
        mlflow.log_params({
            "run_command": join(sys.orig_argv),
            "train_file": train_file,
            "train_count": len(train_rows),
            "preprocessing_version": PREPROCESSING_VERSION,
            "ngram_range": str(ngram_range),
            "max_iter": MAX_ITER,
            "random_state": RANDOM_STATE,
            "quality_threshold": QUALITY_THRESHOLD,
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "mlflow_version": mlflow.__version__,
        })

        model = make_pipeline(
            TfidfVectorizer(ngram_range=ngram_range),
            LogisticRegression(max_iter=MAX_ITER, random_state=RANDOM_STATE),
        )
        model.fit(
            [row["text"].strip() for row in train_rows],
            [row["category"] for row in train_rows],
        )
        predictions = model.predict([row["text"].strip() for row in valid_rows]).tolist()
        expected = [row["expected_category"] for row in valid_rows]
        accuracy = accuracy_score(expected, predictions)
        correct = sum(actual == label for actual, label in zip(predictions, expected))
        passed = accuracy >= QUALITY_THRESHOLD
        mlflow.set_tag("quality_gate", "passed" if passed else "blocked")
        mlflow.log_metrics({
            "accuracy": accuracy,
            "correct_predictions": correct,
            "valid_eval_count": len(valid_rows),
            "invalid_checks_passed": invalid_count,
        })

        # по идентификатору можно найти пример в eval.csv и разобрать ошибку
        errors = [
            {"id": row["id"], "expected": label, "predicted": actual}
            for row, label, actual in zip(valid_rows, expected, predictions)
            if actual != label
        ]
        labels = sorted(set(expected) | set(predictions))
        report = {
            "labels": labels,
            "confusion_matrix": confusion_matrix(expected, predictions, labels=labels).tolist(),
            "errors": errors,
        }
        mlflow.log_dict(report, "eval_report.json")
        # сохраняем TF-IDF и классификатор вместе, чтобы повторить прогноз
        mlflow.sklearn.log_model(
            model,
            name="classifier",
            serialization_format="cloudpickle",
            pip_requirements=str(PROJECT_DIR / "requirements.txt"),
        )

    print(f"MLflow run ID: {run.info.run_id}")

    print(f"Python {platform.python_version()}, scikit-learn {sklearn.__version__}")
    print(f"Версия модели: {args.version}")
    print(f"Обучающие данные: {train_file}, {len(train_rows)} обращений")
    print(f"SHA-256 обучающих данных: {TRAIN_FILES[train_file]}")
    print(f"Проверочный набор: {EVAL_VERSION}, SHA-256: {EVAL_SHA256}")
    print(f"ngram_range={ngram_range}, max_iter={MAX_ITER}, random_state={RANDOM_STATE}")
    print(f"Некорректный ввод: {invalid_count} из {invalid_count} проверок пройдено.")
    print(f"Точность: {correct} из {len(valid_rows)} ({accuracy:.2%}).")

    # запуск уже записан в MLflow, даже если проверка качества его блокирует
    if not passed:
        print(f"Выпуск заблокирован. Порог: {QUALITY_THRESHOLD:.0%}.")
        return 1

    print(f"Порог выпуска {QUALITY_THRESHOLD:.0%} пройден.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
