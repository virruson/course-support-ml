import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen


DATA_FILE = Path(__file__).resolve().parent / "data" / "monitor.csv"


def request_json(url, text=None):
    request = Request(url)
    if text is not None:
        request.data = json.dumps({"text": text}).encode()
        request.add_header("Content-Type", "application/json")
    try:
        with urlopen(request, timeout=5) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        with error:
            return error.code, json.load(error)


def measure(base_url):
    status, version = request_json(f"{base_url}/version")
    if status != 200:
        raise RuntimeError(f"Не удалось получить версию модели. HTTP {status}.")

    with DATA_FILE.open(encoding="utf-8", newline="") as file:
        examples = list(csv.DictReader(file))

    latencies = []
    statuses = Counter()
    mistakes = []
    for example in examples:
        started = perf_counter()
        status, response = request_json(f"{base_url}/predict", example["text"])
        latencies.append((perf_counter() - started) * 1000)
        statuses[status] += 1
        if status != 200 or response.get("category") != example["expected_category"]:
            mistakes.append({
                "id": example["id"],
                "expected": example["expected_category"],
                "predicted": response.get("category"),
                "status": status,
            })

    invalid_status, _ = request_json(f"{base_url}/predict", "я" * 501)
    return {
        **version,
        "requests": len(examples),
        "correct": len(examples) - len(mistakes),
        "accuracy": round(1 - len(mistakes) / len(examples), 3),
        "http_statuses": dict(statuses),
        "mean_response_ms": round(mean(latencies), 3),
        "max_response_ms": round(max(latencies), 3),
        "invalid_request_status": invalid_status,
        "mistakes": mistakes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Проверить качество и время ответа API.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    print(json.dumps(measure(parser.parse_args().url.rstrip("/")), ensure_ascii=False, indent=2))
