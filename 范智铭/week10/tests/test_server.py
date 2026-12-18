import json
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from server import create_http_server


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server, cls.app = create_http_server("127.0.0.1", 0, demo=True)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def request_json(self, method, path, payload=None, expected=200):
        data = None
        headers = {"Content-Type": "application/json"}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=5) as response:
                status = response.status
                body = response.read()
        except HTTPError as exc:
            status = exc.code
            body = exc.read()
        self.assertEqual(status, expected, body.decode("utf-8", errors="replace"))
        return json.loads(body.decode("utf-8")) if body else None

    def test_health_reports_demo_configuration(self):
        data = self.request_json("GET", "/api/health")
        self.assertTrue(data["ok"])
        self.assertEqual(data["mode"], "demo")
        self.assertEqual(data["tools"], ["web_search"])
        self.assertIsInstance(data["api_key_configured"], bool)
        self.assertIn("key_source", data)
        self.assertFalse(data["web_search_enabled"])
        self.assertTrue(data["ready"])

    def test_index_and_static_files_are_served(self):
        with urlopen(self.base + "/", timeout=5) as response:
            html = response.read().decode("utf-8")
            self.assertEqual(response.status, 200)
            self.assertIn("Mini Harness", html)
            self.assertIn("text/html", response.headers["Content-Type"])
        with urlopen(self.base + "/static/app.js", timeout=5) as response:
            js = response.read().decode("utf-8")
            self.assertEqual(response.status, 200)
            self.assertIn("sendMessage", js)
        with urlopen(self.base + "/static/styles.css", timeout=5) as response:
            self.assertEqual(response.status, 200)

    def test_chat_flow_exposes_every_step(self):
        session = self.request_json("POST", "/api/sessions", {}, expected=201)
        session_id = session["session_id"]

        started = self.request_json(
            "POST",
            f"/api/sessions/{session_id}/messages",
            {"message": "帮我搜索 DeepSeek 最近更新"},
            expected=202,
        )
        self.assertTrue(started["running"])

        snapshot = None
        for _ in range(80):
            snapshot = self.request_json("GET", f"/api/sessions/{session_id}?after=0")
            if not snapshot["running"]:
                break
            time.sleep(0.05)

        self.assertIsNotNone(snapshot)
        self.assertFalse(snapshot["running"])
        event_types = [event["type"] for event in snapshot["events"]]
        self.assertEqual(event_types[0], "user.message")
        self.assertEqual(event_types[1], "run.started")
        self.assertIn("llm.request", event_types)
        self.assertIn("llm.response", event_types)
        self.assertIn("tool.call", event_types)
        self.assertIn("tool.result", event_types)
        self.assertIn("assistant.message", event_types)
        self.assertEqual(event_types[-1], "run.completed")

        tool_result = next(event for event in snapshot["events"] if event["type"] == "tool.result")
        self.assertTrue(tool_result["data"]["ok"])
        self.assertGreaterEqual(len(tool_result["data"]["metadata"]["sources"]), 1)
        self.assertIn("DeepSeek", tool_result["data"]["metadata"]["sources"][0]["title"])

        completed = snapshot["events"][-1]["data"]
        self.assertGreaterEqual(completed["rounds"], 2)
        self.assertEqual(completed["tool_calls"], 1)
        self.assertIn("演示模式", completed["answer"])

    def test_events_can_be_fetched_incrementally(self):
        session = self.request_json("POST", "/api/sessions", {}, expected=201)
        session_id = session["session_id"]
        self.request_json(
            "POST",
            f"/api/sessions/{session_id}/messages",
            {"message": "搜索 测试"},
            expected=202,
        )
        for _ in range(80):
            snapshot = self.request_json("GET", f"/api/sessions/{session_id}?after=0")
            if not snapshot["running"]:
                break
            time.sleep(0.05)
        first_half = snapshot["events"][:5]
        last_seq = first_half[-1]["seq"]
        later = self.request_json("GET", f"/api/sessions/{session_id}?after={last_seq}")
        self.assertTrue(later["events"])
        self.assertTrue(all(event["seq"] > last_seq for event in later["events"]))

    def test_empty_message_is_rejected(self):
        session = self.request_json("POST", "/api/sessions", {}, expected=201)
        data = self.request_json(
            "POST",
            f"/api/sessions/{session['session_id']}/messages",
            {"message": "   "},
            expected=400,
        )
        self.assertIn("不能为空", data["error"])

    def test_unknown_session_is_404(self):
        self.request_json("GET", "/api/sessions/nope", expected=404)
        self.request_json(
            "POST",
            "/api/sessions/nope/messages",
            {"message": "hi"},
            expected=404,
        )

    def test_bad_json_is_400(self):
        session = self.request_json("POST", "/api/sessions", {}, expected=201)
        request = Request(
            self.base + f"/api/sessions/{session['session_id']}/messages",
            data=b"{bad json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(HTTPError) as ctx:
            urlopen(request, timeout=5)
        self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
