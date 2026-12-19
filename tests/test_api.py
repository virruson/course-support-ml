import json
from asyncio import Event
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

from app import app
from release_pipeline import ACTIVE_ALIAS, MODEL_NAME


class ApiTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.model = Mock()
        self.model.predict.return_value = ["Возвраты"]
        self.registry = self.enterContext(patch("app.MlflowClient")).return_value
        self.registry.get_model_version_by_alias.return_value = SimpleNamespace(
            run_id="test-run", version=1,
        )
        self.registry.get_run.return_value = SimpleNamespace(
            data=SimpleNamespace(tags={"model_version": "v3"}),
        )
        self.enterContext(patch("app.mlflow.set_tracking_uri"))
        self.load_model = self.enterContext(
            patch("app.mlflow.sklearn.load_model", return_value=self.model),
        )
        await self.enterAsyncContext(app.router.lifespan_context(app))

    async def request(self, method, path, body=None):
        messages = []
        payload = b"" if body is None else json.dumps(body).encode()
        received = Event()

        async def receive():
            if received.is_set():
                await Event().wait()
            received.set()
            return {"type": "http.request", "body": payload, "more_body": False}

        async def send(message):
            messages.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "method": method,
            "path": path,
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
        }
        await app(scope, receive, send)
        status = messages[0]["status"]
        self.response_headers = dict(messages[0]["headers"])
        response_body = b"".join(message["body"] for message in messages[1:])
        return status, json.loads(response_body)

    async def test_health(self):
        self.assertEqual(await self.request("GET", "/health"), (200, {"status": "ok"}))

    async def test_version_matches_active_model(self):
        status, body = await self.request("GET", "/version")

        self.assertEqual(status, 200)
        self.assertEqual(body, {
            "model_version": "v3",
            "registry_version": "1",
            "run_id": "test-run",
        })
        self.registry.get_model_version_by_alias.assert_called_once_with(MODEL_NAME, ACTIVE_ALIAS)
        self.load_model.assert_called_once_with(f"models:/{MODEL_NAME}/1")

    async def test_predict_returns_category_version_and_request_id(self):
        text = "Хочу вернуть деньги за курс"
        status, body = await self.request("POST", "/predict", {"text": f" {text} "})

        self.assertEqual(status, 200)
        self.assertEqual(body["category"], "Возвраты")
        self.assertEqual(body["model_version"], "v3")
        self.assertTrue(body["request_id"])
        self.model.predict.assert_called_once_with([text])

    async def test_predict_accepts_text_length_limits(self):
        for text in ("я", "я" * 500):
            with self.subTest(length=len(text)):
                status, _ = await self.request("POST", "/predict", {"text": text})
                self.assertEqual(status, 200)

    async def test_predict_rejects_empty_and_long_text(self):
        for text, error in (("", "text_empty"), ("  ", "text_empty"), ("я" * 501, "text_too_long")):
            with self.subTest(length=len(text), error=error):
                response = await self.request("POST", "/predict", {"text": text})
                self.assertEqual(response, (422, {"detail": error}))

        self.model.predict.assert_not_called()

    async def test_predict_rejects_missing_or_non_string_text(self):
        for body in ({}, {"text": 123}):
            with self.subTest(body=body):
                response = await self.request("POST", "/predict", body)
                self.assertEqual(response, (422, {"detail": "Передайте текст в поле text"}))

        self.model.predict.assert_not_called()

    async def test_request_log_contains_result_and_no_input_text(self):
        text = "Тестовая строка для проверки журнала"
        with self.assertLogs("uvicorn.error", level="INFO") as logs:
            status, body = await self.request("POST", "/predict", {"text": text})

        self.assertEqual(status, 200)
        record = logs.records[0].getMessage()
        self.assertNotIn(text, record)
        entry = json.loads(record)
        self.assertEqual(entry["request_id"], body["request_id"])
        self.assertEqual(entry["route"], "/predict")
        self.assertEqual(entry["model_version"], "v3")
        self.assertEqual(entry["registry_version"], "1")
        self.assertEqual(entry["status_code"], 200)
        self.assertEqual(entry["category"], "Возвраты")
        self.assertEqual(entry["input_chars"], len(text))
        self.assertGreaterEqual(entry["duration_ms"], entry["inference_ms"])

    async def test_invalid_request_has_log_and_request_id(self):
        with self.assertLogs("uvicorn.error", level="INFO") as logs:
            status, _ = await self.request("POST", "/predict", {"text": " "})

        self.assertEqual(status, 422)
        entry = json.loads(logs.records[0].getMessage())
        self.assertEqual(entry["request_id"], self.response_headers[b"x-request-id"].decode())
        self.assertEqual(entry["status_code"], 422)
        self.assertIsNone(entry["category"])
        self.assertIsNone(entry["inference_ms"])
        self.model.predict.assert_not_called()
