import json
import logging
import subprocess

from airflow.sdk import Param, dag, get_current_context, task
from airflow.sdk.exceptions import AirflowFailException


def run_step(step, payload):
    command = [
        "/home/airflow/model-venv/bin/python",
        "/workspace/release_pipeline.py",
        step,
        json.dumps(payload),
    ]
    output = subprocess.check_output(command, text=True)
    result = json.loads(output)
    logging.info("Результат %s: %s", step, result)
    return result


@dag(
    dag_id="course_support_release",
    schedule=None,
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=False,
    params={"model_version": Param("v3", type="string", enum=["v1", "v2", "v3"])},
)
def course_support_release():
    @task
    def prepare_data():
        version = get_current_context()["params"]["model_version"]
        return run_step("prepare", {"model_version": version})

    @task
    def evaluate_model(candidate):
        return run_step("evaluate", candidate)

    @task
    def check_quality(result):
        accuracy = result["accuracy"]
        threshold = result["threshold"]
        if accuracy < threshold:
            raise AirflowFailException(f"Выпуск заблокирован. {accuracy:.2%} ниже {threshold:.0%}.")
        logging.info("Порог пройден: %.2f%% при пороге %.0f%%", accuracy * 100, threshold * 100)
        return result

    @task
    def release_model(approved):
        return run_step("publish", approved)

    release_model(check_quality(evaluate_model(prepare_data())))


course_support_release()
