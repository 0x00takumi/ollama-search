"""偽の Ollama / SearXNG サーバーで chat.py の流れを検証する。"""
import contextlib
import io
import json
import pathlib
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import chat


class FakeServer(BaseHTTPRequestHandler):
    plan = ""
    answer_chunks = []
    requests = []
    search_queries = []
    search_status = 200
    result_count = 8

    def log_message(self, *args):
        pass

    def do_GET(self):
        FakeServer.search_queries.append(parse_qs(urlparse(self.path).query))
        results = [
            {"title": f"t{i}", "url": f"https://e.example/{i}", "content": "x" * 1000}
            for i in range(FakeServer.result_count)
        ]
        self.send_response(FakeServer.search_status)
        self.end_headers()
        self.wfile.write(json.dumps({"results": results}).encode())

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(length))
        FakeServer.requests.append(body)
        self.send_response(200)
        self.end_headers()
        if not body["stream"]:
            reply = {"message": {"content": FakeServer.plan}}
            self.wfile.write(json.dumps(reply).encode())
            return
        for text in FakeServer.answer_chunks:
            self.wfile.write(json.dumps({"message": {"content": text}}).encode() + b"\n")


class ChatFlowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{cls.server.server_port}"
        chat.OLLAMA_URL = chat.SEARXNG_URL = url

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        FakeServer.plan = json.dumps({"search": True, "query": "検索語"})
        FakeServer.answer_chunks = ["回", "答"]
        FakeServer.requests = []
        FakeServer.search_queries = []
        FakeServer.search_status = 200
        FakeServer.result_count = 8

    def ask(self, history=None):
        history = [] if history is None else history
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return chat.answer("m", history, "質問"), history

    def answer_prompt(self):
        return FakeServer.requests[-1]["messages"][-1]["content"]

    def test_search_runs_and_results_reach_the_model(self):
        result, _ = self.ask()
        self.assertEqual(result, "回答")
        self.assertEqual(FakeServer.search_queries[0]["q"], ["検索語"])
        self.assertEqual(FakeServer.search_queries[0]["format"], ["json"])
        prompt = self.answer_prompt()
        self.assertIn("<search_results>", prompt)
        self.assertEqual(prompt.count('"url"'), chat.MAX_RESULTS)
        self.assertNotIn("x" * (chat.MAX_SNIPPET_CHARS + 1), prompt)

    def test_model_has_no_tools(self):
        self.ask()
        self.assertTrue(all("tools" not in body for body in FakeServer.requests))

    def test_skips_search_when_not_needed(self):
        FakeServer.plan = json.dumps({"search": False, "query": ""})
        self.ask()
        self.assertEqual(FakeServer.search_queries, [])
        self.assertEqual(self.answer_prompt(), "質問")

    def test_invalid_plan_falls_back_to_searching_the_question(self):
        for plan in ("not json", "[]", '{"search": true}', '{"search": true, "query": 1}'):
            with self.subTest(plan=plan):
                FakeServer.plan = plan
                FakeServer.search_queries = []
                self.ask()
                self.assertEqual(FakeServer.search_queries[0]["q"], ["質問"])

    def test_empty_query_falls_back_to_the_question(self):
        FakeServer.plan = json.dumps({"search": True, "query": " "})
        self.ask()
        self.assertEqual(FakeServer.search_queries[0]["q"], ["質問"])

    def test_search_failure_is_disclosed_to_the_model(self):
        FakeServer.search_status = 500
        result, _ = self.ask()
        self.assertEqual(result, "回答")
        self.assertIn("検索に失敗", self.answer_prompt())

    def test_zero_results_are_disclosed_to_the_model(self):
        FakeServer.result_count = 0
        self.ask()
        self.assertIn("0件", self.answer_prompt())

    def test_history_keeps_question_but_not_search_results(self):
        _, history = self.ask()
        self.assertEqual(
            history,
            [{"role": "user", "content": "質問"}, {"role": "assistant", "content": "回答"}],
        )

    def test_history_sent_to_the_model_is_limited(self):
        history = [{"role": "user", "content": str(i)} for i in range(20)]
        self.ask(history)
        sent = FakeServer.requests[-1]["messages"]
        self.assertEqual(len(sent), chat.MAX_HISTORY_MESSAGES + 2)


class DocsTest(ChatFlowTest):
    def make_docs(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = pathlib.Path(directory.name)
        (root / "a.md").write_text("りんごの話\nstaging の削除手順\n", encoding="utf-8")
        (root / "b.txt").write_text("天気の話\n", encoding="utf-8")
        (root / "skip.png").write_bytes(b"\xff")
        return chat.load_chunks(root)

    def ask_docs(self, chunks, question):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return chat.answer("m", [], question, chunks=chunks)

    def test_docs_mode_never_searches_or_plans(self):
        self.ask_docs(self.make_docs(), "staging の削除")
        self.assertEqual(FakeServer.search_queries, [])
        self.assertEqual(len(FakeServer.requests), 1)

    def test_relevant_chunk_is_sent_with_its_location(self):
        self.ask_docs(self.make_docs(), "staging の削除")
        prompt = self.answer_prompt()
        self.assertIn("--- a.md:1 ---", prompt)
        self.assertIn("staging の削除手順", prompt)
        self.assertNotIn("天気", prompt)

    def test_no_match_is_disclosed_to_the_model(self):
        self.ask_docs(self.make_docs(), "zzzz")
        self.assertIn("見つかりません", self.answer_prompt())

    def test_long_lines_and_files_are_split_within_the_limit(self):
        with tempfile.TemporaryDirectory() as name:
            path = pathlib.Path(name) / "log.txt"
            path.write_text(("y" * 5000 + "\n") * 3, encoding="utf-8")
            chunks = chat.load_chunks(name)
        self.assertEqual([chunk["line"] for chunk in chunks], [1, 2, 3])
        self.assertTrue(all(len(c["text"]) <= chat.MAX_CHUNK_CHARS for c in chunks))

    def test_missing_or_empty_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            with self.assertRaises(ValueError):
                chat.load_chunks(name)
            with self.assertRaises(ValueError):
                chat.load_chunks(pathlib.Path(name) / "missing")


if __name__ == "__main__":
    unittest.main()
