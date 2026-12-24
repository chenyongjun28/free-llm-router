"""Offline tests: fake transports, no network, no keys."""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from free_llm_router import (  # noqa: E402
    Provider, ProviderError, Router, norm_hash, parse_json_items, run_batch,
)


def make_providers(*names):
    return [Provider(name=n, base_url="https://example.invalid/v1",
                     model="m", api_key_env="UNUSED") for n in names]


class TestFallback(unittest.TestCase):
    def test_429_falls_through_to_next_provider(self):
        def transport(provider, prompt):
            if provider.name == "first":
                raise ProviderError("first: HTTP 429", status=429)
            return "hello from second"

        router = Router(make_providers("first", "second"),
                        transport=transport)
        content, name = router.call("hi")
        self.assertEqual(content, "hello from second")
        self.assertEqual(name, "second")

    def test_timeout_falls_through(self):
        def transport(provider, prompt):
            if provider.name == "first":
                raise ProviderError("first: timed out")
            return "ok"

        router = Router(make_providers("first", "second"),
                        transport=transport)
        self.assertEqual(router.call("hi"), ("ok", "second"))

    def test_rate_limited_provider_cools_down(self):
        calls = []

        def transport(provider, prompt):
            calls.append(provider.name)
            if provider.name == "first":
                raise ProviderError("first: HTTP 429", status=429)
            return "ok"

        router = Router(make_providers("first", "second"),
                        transport=transport, cooldown=60)
        router.call("one")
        router.call("two")
        # Second prompt goes straight to the healthy provider.
        self.assertEqual(calls, ["first", "second", "second"])

    def test_all_providers_down_raises(self):
        def transport(provider, prompt):
            raise ProviderError(f"{provider.name}: HTTP 503", status=503)

        router = Router(make_providers("a", "b"), transport=transport)
        with self.assertRaises(ProviderError):
            router.call("hi")


class TestParseJsonItems(unittest.TestCase):
    def test_plain_array(self):
        items = parse_json_items('[{"instruction": "a", "response": "b"}]')
        self.assertEqual(items, [{"instruction": "a", "response": "b"}])

    def test_fenced_with_prose_and_trailing_comma(self):
        text = 'Here you go:\n```json\n[{"x": 1}, {"x": 2},]\n```'
        self.assertEqual(parse_json_items(text), [{"x": 1}, {"x": 2}])

    def test_truncated_array_salvages_complete_objects(self):
        text = '[{"x": 1}, {"x": 2}, {"x": 3, "y": "cut off mid-str'
        self.assertEqual(parse_json_items(text), [{"x": 1}, {"x": 2}])

    def test_garbage_returns_none(self):
        self.assertIsNone(parse_json_items("no json here"))
        self.assertIsNone(parse_json_items(""))


class TestBatch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = self.tmp.name
        self.input = os.path.join(d, "in.jsonl")
        self.output = os.path.join(d, "out.jsonl")
        self.checkpoint = os.path.join(d, "checkpoint.json")

    def write_input(self, rows):
        with open(self.input, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    def read_output(self):
        with open(self.output, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def test_resume_does_not_redo_finished_rows(self):
        self.write_input([{"id": "1", "prompt": "a"},
                          {"id": "2", "prompt": "b"}])
        calls = []

        def transport(provider, prompt):
            calls.append(prompt)
            return f"answer to {prompt}"

        router = Router(make_providers("only"), transport=transport)
        stats = run_batch(router, self.input, self.output,
                          checkpoint_path=self.checkpoint)
        self.assertEqual(stats["done"], 2)

        # Second run: everything is checkpointed, nothing is re-called.
        stats = run_batch(router, self.input, self.output,
                          checkpoint_path=self.checkpoint)
        self.assertEqual(stats["skipped"], 2)
        self.assertEqual(calls, ["a", "b"])
        self.assertEqual(len(self.read_output()), 2)

    def test_failed_row_is_retried_next_run(self):
        self.write_input([{"id": "1", "prompt": "a"}])
        state = {"fail": True}

        def transport(provider, prompt):
            if state["fail"]:
                raise ProviderError("only: HTTP 429", status=429)
            return "recovered"

        router = Router(make_providers("only"), transport=transport)
        stats = run_batch(router, self.input, self.output,
                          checkpoint_path=self.checkpoint)
        self.assertEqual(stats["failed"], 1)

        state["fail"] = False
        stats = run_batch(router, self.input, self.output,
                          checkpoint_path=self.checkpoint)
        self.assertEqual(stats["done"], 1)
        self.assertEqual(self.read_output()[0]["content"], "recovered")

    def test_duplicates_dropped_by_normalized_hash(self):
        self.write_input([{"id": "1", "prompt": "a"},
                          {"id": "2", "prompt": "b"}])

        def transport(provider, prompt):
            return "Same  Answer" if prompt == "a" else "same answer"

        router = Router(make_providers("only"), transport=transport)
        stats = run_batch(router, self.input, self.output,
                          checkpoint_path=self.checkpoint)
        self.assertEqual(stats["duplicates"], 1)
        self.assertEqual(len(self.read_output()), 1)

    def test_expect_json_expands_items(self):
        self.write_input([{"id": "1", "prompt": "make items"}])

        def transport(provider, prompt):
            return '[{"instruction": "q1", "response": "a1"},' \
                   ' {"instruction": "q2", "response": "a2"}]'

        router = Router(make_providers("only"), transport=transport)
        stats = run_batch(router, self.input, self.output,
                          checkpoint_path=self.checkpoint, expect_json=True)
        self.assertEqual(stats["done"], 1)
        rows = self.read_output()
        self.assertEqual([r["item"]["instruction"] for r in rows],
                         ["q1", "q2"])


class TestNormHash(unittest.TestCase):
    def test_whitespace_and_case_insensitive(self):
        self.assertEqual(norm_hash("Hello  World"), norm_hash("helloworld"))
        self.assertNotEqual(norm_hash("hello"), norm_hash("goodbye"))


if __name__ == "__main__":
    unittest.main()
