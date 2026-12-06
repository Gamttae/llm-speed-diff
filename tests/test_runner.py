"""End-to-end and unit tests for llm-speed-diff.

Runs against a local mock SSE server, so no API keys or network are needed:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import io
import json
import os
import pathlib
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from llm_speed_diff import __version__  # noqa: E402
from llm_speed_diff.cli import format_table, main  # noqa: E402
from llm_speed_diff.pricing import estimate_cost, lookup_price  # noqa: E402
from llm_speed_diff.runner import (  # noqa: E402
    BenchmarkConfig,
    ConfigError,
    Measurement,
    ModelTarget,
    Report,
    TargetReport,
    _estimate_tokens,
    extract_text_delta,
    extract_usage,
    load_targets,
    normalize_endpoint,
    parse_expect_spec,
    parse_model_spec,
    run_benchmark,
    stream_chat,
)
from llm_speed_diff.sse import SSEParser, parse_sse_chunk  # noqa: E402
from mock_server import MockLLMServer  # noqa: E402


class TempFilesMixin:
    """Write a throwaway file that is removed when the test finishes."""

    def write_temp(self, text: str, suffix: str = ".json") -> str:
        fd, path = tempfile.mkstemp(suffix=suffix, prefix="llm-speed-diff-")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        self.addCleanup(os.unlink, path)
        return path


class SSETests(unittest.TestCase):
    def test_simple_event(self) -> None:
        events = parse_sse_chunk(b"data: hello\n\n")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].data, "hello")
        self.assertIsNone(events[0].event)

    def test_multiline_data_is_joined(self) -> None:
        events = parse_sse_chunk(b"data: first\ndata: second\n\n")
        self.assertEqual(events[0].data, "first\nsecond")

    def test_named_event_and_fields(self) -> None:
        events = parse_sse_chunk(b": keep-alive\nevent: delta\nid: 7\ndata: {}\n\n")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].event, "delta")
        self.assertEqual(events[0].event_id, "7")
        self.assertEqual(events[0].data, "{}")

    def test_comment_only_block_emits_nothing(self) -> None:
        self.assertEqual(parse_sse_chunk(b": ping\n\n"), [])

    def test_crlf_line_endings(self) -> None:
        events = parse_sse_chunk(b"data: hi\r\n\r\n")
        self.assertEqual([event.data for event in events], ["hi"])

    def test_split_across_chunks_byte_by_byte(self) -> None:
        parser = SSEParser()
        payload = b"data: one\n\ndata: two\n\n"
        collected = []
        for byte in payload:
            collected.extend(parser.feed(bytes([byte])))
        self.assertEqual([event.data for event in collected], ["one", "two"])
        self.assertEqual(parser.flush(), [])

    def test_split_multibyte_utf8(self) -> None:
        parser = SSEParser()
        collected = []
        payload = "data: 안녕\n\n".encode()
        for byte in payload:
            collected.extend(parser.feed(bytes([byte])))
        self.assertEqual([event.data for event in collected], ["안녕"])

    def test_flush_dispatches_unterminated_event(self) -> None:
        parser = SSEParser()
        self.assertEqual(parser.feed(b"data: tail"), [])
        events = parser.flush()
        self.assertEqual([event.data for event in events], ["tail"])

    def test_no_duplicate_dispatch_after_flush(self) -> None:
        parser = SSEParser()
        parser.feed(b"data: x\n\n")
        self.assertEqual(parser.flush(), [])


class ExtractionTests(unittest.TestCase):
    def test_openai_content_delta(self) -> None:
        payload = {"choices": [{"delta": {"content": "hey"}}]}
        self.assertEqual(extract_text_delta(payload), ("hey", ""))

    def test_openai_reasoning_delta(self) -> None:
        payload = {"choices": [{"delta": {"reasoning_content": "thinking"}}]}
        self.assertEqual(extract_text_delta(payload), ("", "thinking"))

    def test_anthropic_delta(self) -> None:
        payload = {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "yo"}}
        self.assertEqual(extract_text_delta(payload), ("yo", ""))

    def test_responses_api_delta(self) -> None:
        payload = {"type": "response.output_text.delta", "delta": "word"}
        self.assertEqual(extract_text_delta(payload), ("word", ""))

    def test_usage_openai(self) -> None:
        payload = {"usage": {"prompt_tokens": 11, "completion_tokens": 5}}
        self.assertEqual(extract_usage(payload), (11, 5))

    def test_usage_anthropic_message_start(self) -> None:
        payload = {"type": "message_start", "message": {"usage": {"input_tokens": 9}}}
        self.assertEqual(extract_usage(payload), (9, None))

    def test_usage_anthropic_message_delta(self) -> None:
        payload = {"type": "message_delta", "usage": {"output_tokens": 42}}
        self.assertEqual(extract_usage(payload), (None, 42))

    def test_usage_absent(self) -> None:
        self.assertEqual(extract_usage({"choices": []}), (None, None))


class EndpointAndSpecTests(unittest.TestCase):
    def test_normalize_base_url(self) -> None:
        self.assertEqual(
            normalize_endpoint("http://localhost:11434"),
            "http://localhost:11434/v1/chat/completions",
        )

    def test_normalize_v1_url(self) -> None:
        self.assertEqual(
            normalize_endpoint("https://api.x.ai/v1/"),
            "https://api.x.ai/v1/chat/completions",
        )

    def test_normalize_full_url_untouched(self) -> None:
        url = "https://example.com/openai/v1/chat/completions"
        self.assertEqual(normalize_endpoint(url), url)

    def test_parse_model_spec(self) -> None:
        target = parse_model_spec("https://api.x.ai/v1,XAI_API_KEY,grok-4")
        self.assertEqual(target.url, "https://api.x.ai/v1")
        self.assertEqual(target.api_key_env, "XAI_API_KEY")
        self.assertEqual(target.model, "grok-4")
        self.assertEqual(target.name, "grok-4")

    def test_parse_model_spec_keyless_and_named(self) -> None:
        target = parse_model_spec("http://localhost:8080,,local-model,Local")
        self.assertIsNone(target.api_key_env)
        self.assertEqual(target.name, "Local")

    def test_parse_model_spec_rejects_missing_fields(self) -> None:
        with self.assertRaises(ConfigError):
            parse_model_spec("http://localhost:8080,local-model")


class PricingTests(unittest.TestCase):
    def test_estimate_cost(self) -> None:
        self.assertAlmostEqual(estimate_cost(1_000_000, 1_000_000, 3.0, 15.0), 18.0)

    def test_estimate_cost_small_request(self) -> None:
        self.assertAlmostEqual(estimate_cost(7, 10, 1.0, 2.0), 27 / 1_000_000)

    def test_estimate_cost_needs_both_prices(self) -> None:
        self.assertIsNone(estimate_cost(10, 10, 1.0, None))
        self.assertIsNone(estimate_cost(None, 10, 1.0, 2.0))

    def test_lookup_prefers_longest_match(self) -> None:
        price = lookup_price("gpt-4o-mini-2024-07-18")
        self.assertIsNotNone(price)
        assert price is not None
        self.assertEqual(price.input_per_mtok, 0.15)

    def test_lookup_strips_provider_prefix(self) -> None:
        price = lookup_price("openai/gpt-4o")
        self.assertIsNotNone(price)
        assert price is not None
        self.assertEqual(price.output_per_mtok, 10.0)

    def test_lookup_unknown(self) -> None:
        self.assertIsNone(lookup_price("some-local-model"))


class ConfigTests(TempFilesMixin, unittest.TestCase):
    def _write(self, payload: object) -> str:
        return self.write_temp(json.dumps(payload))

    def test_load_models_with_defaults(self) -> None:
        path = self._write(
            {
                "defaults": {"runs": 5, "max_tokens": 64, "temperature": 0.2},
                "models": [
                    {
                        "name": "grok",
                        "url": "https://api.x.ai/v1",
                        "api_key_env": "XAI_API_KEY",
                        "model": "grok-4",
                        "price_in": 3.0,
                        "price_out": 15.0,
                    }
                ],
            }
        )
        targets, defaults = load_targets(path)
        self.assertEqual(defaults["runs"], 5)
        self.assertEqual(len(targets), 1)
        self.assertEqual(targets[0].price_in, 3.0)
        self.assertEqual(targets[0].effective_pricing().cost(1_000_000, 0), 3.0)

    def test_load_bare_list(self) -> None:
        path = self._write([{"url": "http://localhost:8080", "model": "llama"}])
        targets, defaults = load_targets(path)
        self.assertEqual(defaults, {})
        self.assertEqual(targets[0].name, "llama")

    def test_duplicate_names_rejected(self) -> None:
        path = self._write(
            [
                {"name": "a", "url": "http://localhost:1", "model": "a"},
                {"name": "a", "url": "http://localhost:2", "model": "b"},
            ]
        )
        with self.assertRaises(ConfigError):
            load_targets(path)

    def test_missing_url_rejected(self) -> None:
        path = self._write([{"model": "m"}])
        with self.assertRaises(ConfigError):
            load_targets(path)

    def test_unknown_default_rejected(self) -> None:
        path = self._write({"defaults": {"runz": 2}, "models": []})
        with self.assertRaises(ConfigError):
            load_targets(path)

    def test_invalid_json_rejected(self) -> None:
        path = self.write_temp("{not json")
        with self.assertRaises(ConfigError):
            load_targets(path)


class TokenEstimateTests(unittest.TestCase):
    """The fallback estimator used when a server sends no ``usage`` object."""

    def test_ascii_uses_four_characters_per_token(self) -> None:
        self.assertEqual(_estimate_tokens("hello world!"), 3)  # 12 chars / 4
        self.assertEqual(_estimate_tokens("a"), 1)
        self.assertEqual(_estimate_tokens(""), 1)

    def test_korean_is_not_counted_at_four_characters_per_token(self) -> None:
        text = "안녕하세요"  # 5 Hangul syllables, three UTF-8 bytes each
        self.assertEqual(_estimate_tokens(text), 3)  # 5 / 1.5, rounded
        self.assertGreater(_estimate_tokens(text), len(text) // 4)

    def test_kana_and_han_count_as_cjk(self) -> None:
        self.assertEqual(_estimate_tokens("こんにちは"), 3)  # 5 / 1.5
        self.assertEqual(_estimate_tokens("你好世界"), 3)  # 4 / 1.5

    def test_mixed_text_adds_the_two_classes(self) -> None:
        # 6 ASCII chars / 4 = 1.5 plus 5 Hangul / 1.5 = 3.33, so 5 tokens.
        self.assertEqual(_estimate_tokens("hello안녕하세요!"), 5)

    def test_long_korean_text_scales_linearly(self) -> None:
        text = "안녕하세요 " * 100  # 500 Hangul + 100 spaces
        estimate = _estimate_tokens(text)
        self.assertGreater(estimate, len(text) // 4)
        self.assertGreater(estimate, 300)
        self.assertLess(estimate, 420)

    def test_missing_usage_counts_korean_completion_as_korean(self) -> None:
        tokens = ["안", "녕", "하", "세", "요"]
        with MockLLMServer(
            tokens=tokens, include_usage=False, first_token_delay=0.01, token_delay=0.0
        ) as server:
            measurement = stream_chat(
                ModelTarget(name="m", url=server.url, model="mock-model"), "안녕하세요"
            )
        self.assertTrue(measurement.ok, measurement.error)
        self.assertTrue(measurement.tokens_estimated)
        # The old len(text) // 4 rule would call this one token; a Korean
        # tokenizer needs about three, and prompt and completion both use it.
        self.assertEqual(measurement.completion_tokens, 3)
        self.assertEqual(measurement.prompt_tokens, 3)


class StreamChatTests(unittest.TestCase):
    def test_measures_ttft_total_tps_tokens_and_cost(self) -> None:
        with MockLLMServer(
            first_token_delay=0.15, token_delay=0.02, completion_tokens=10, prompt_tokens=7
        ) as server:
            target = ModelTarget(
                name="mock",
                url=server.url,
                model="mock-model",
                api_key="test-key",
                price_in=1.0,
                price_out=2.0,
            )
            measurement = stream_chat(target, "hi", max_tokens=16, temperature=0.3)

        self.assertTrue(measurement.ok, measurement.error)
        self.assertIsNone(measurement.error)
        self.assertIsNotNone(measurement.ttft_s)
        assert measurement.ttft_s is not None
        self.assertGreaterEqual(measurement.ttft_s, 0.10)
        self.assertLess(measurement.ttft_s, 1.0)
        self.assertGreater(measurement.total_s, measurement.ttft_s)
        self.assertEqual(measurement.completion_tokens, 10)
        self.assertEqual(measurement.prompt_tokens, 7)
        self.assertFalse(measurement.tokens_estimated)
        self.assertEqual(measurement.text, "Hello world from the mock LLM server. Done!")
        self.assertAlmostEqual(
            measurement.cost_usd or 0.0, (7 * 1.0 + 10 * 2.0) / 1_000_000, places=12
        )
        generation = measurement.total_s - measurement.ttft_s
        self.assertAlmostEqual(measurement.tps or 0.0, 10 / generation, places=6)

        request = server.requests[0]
        self.assertEqual(request["path"], "/v1/chat/completions")
        self.assertEqual(request["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(request["body"]["model"], "mock-model")
        self.assertEqual(request["body"]["max_tokens"], 16)
        self.assertEqual(request["body"]["temperature"], 0.3)
        self.assertTrue(request["body"]["stream"])
        self.assertEqual(request["body"]["stream_options"], {"include_usage": True})
        self.assertEqual(request["body"]["messages"], [{"role": "user", "content": "hi"}])

    def test_tps_matches_streaming_pace(self) -> None:
        """10 tokens spaced 50 ms apart should land near 20 tok/s."""
        with MockLLMServer(
            first_token_delay=0.02, token_delay=0.05, completion_tokens=10
        ) as server:
            measurement = stream_chat(
                ModelTarget(name="m", url=server.url, model="mock-model"), "hi"
            )
        self.assertTrue(measurement.ok, measurement.error)
        self.assertGreater(measurement.tps or 0, 8)
        self.assertLess(measurement.tps or 0, 60)

    def test_missing_usage_is_estimated(self) -> None:
        with MockLLMServer(include_usage=False, first_token_delay=0.01, token_delay=0.0) as server:
            measurement = stream_chat(
                ModelTarget(name="m", url=server.url, model="mock-model"), "hello there"
            )
        self.assertTrue(measurement.ok, measurement.error)
        self.assertTrue(measurement.tokens_estimated)
        self.assertIsNotNone(measurement.completion_tokens)
        assert measurement.completion_tokens is not None
        self.assertGreater(measurement.completion_tokens, 0)
        self.assertEqual(measurement.completion_tokens, _estimate_tokens(measurement.text))
        self.assertIsNotNone(measurement.prompt_tokens)

    def test_missing_usage_still_prices_cost_with_explicit_prices(self) -> None:
        with MockLLMServer(include_usage=False, first_token_delay=0.01, token_delay=0.0) as server:
            target = ModelTarget(
                name="m", url=server.url, model="mock-model", price_in=1.0, price_out=2.0
            )
            measurement = stream_chat(target, "hi")
        self.assertTrue(measurement.ok, measurement.error)
        self.assertIsNotNone(measurement.cost_usd)

    def test_split_writes_are_parsed(self) -> None:
        with MockLLMServer(split_writes=True, first_token_delay=0.01, token_delay=0.0) as server:
            measurement = stream_chat(
                ModelTarget(name="m", url=server.url, model="mock-model"), "hi"
            )
        self.assertTrue(measurement.ok, measurement.error)
        self.assertEqual(measurement.text, "Hello world from the mock LLM server. Done!")

    def test_http_error_is_reported(self) -> None:
        with MockLLMServer(status=401, error_message="Incorrect API key provided") as server:
            measurement = stream_chat(
                ModelTarget(name="m", url=server.url, model="mock-model"), "hi"
            )
        self.assertFalse(measurement.ok)
        self.assertIn("HTTP 401", measurement.error or "")
        self.assertIn("Incorrect API key provided", measurement.error or "")
        self.assertEqual(measurement.text, "")

    def test_connection_error_is_reported(self) -> None:
        server = MockLLMServer()
        server.start()
        url = server.url
        server.stop()
        measurement = stream_chat(ModelTarget(name="m", url=url, model="mock-model"), "hi")
        self.assertFalse(measurement.ok)
        self.assertIn("connection error", measurement.error or "")

    def test_timeout_is_reported(self) -> None:
        with MockLLMServer(first_token_delay=2.0) as server:
            measurement = stream_chat(
                ModelTarget(name="m", url=server.url, model="mock-model"), "hi", timeout=0.2
            )
        self.assertFalse(measurement.ok)
        self.assertIn("timed out", measurement.error or "")

    def test_empty_stream_is_an_error(self) -> None:
        with MockLLMServer(tokens=[], include_usage=False, first_token_delay=0.0) as server:
            measurement = stream_chat(
                ModelTarget(name="m", url=server.url, model="mock-model"), "hi"
            )
        self.assertFalse(measurement.ok)
        self.assertIn("without content", measurement.error or "")

    def test_no_prices_means_no_invented_cost(self) -> None:
        with MockLLMServer(first_token_delay=0.01, token_delay=0.0) as server:
            measurement = stream_chat(
                ModelTarget(name="m", url=server.url, model="unknown-model-xyz"), "hi"
            )
        self.assertTrue(measurement.ok, measurement.error)
        self.assertIsNone(measurement.cost_usd)


class BenchmarkTests(unittest.TestCase):
    def test_multi_run_aggregation(self) -> None:
        with MockLLMServer(
            first_token_delay=0.03, token_delay=0.01, completion_tokens=10
        ) as server:
            target = ModelTarget(name="m", url=server.url, model="mock-model")
            config = BenchmarkConfig(prompt="hi", runs=3, max_tokens=8)
            report = run_benchmark([target], config)
            self.assertEqual(len(server.requests), 3)

        result = report.results[0]
        self.assertTrue(result.ok)
        self.assertEqual(len(result.runs), 3)
        self.assertEqual(len(result.successes), 3)
        ttft = result.ttft_ms
        self.assertIsNotNone(ttft)
        assert ttft is not None
        self.assertEqual(ttft.n, 3)
        self.assertLessEqual(ttft.min, ttft.p50)
        self.assertLessEqual(ttft.p50, ttft.max)
        self.assertLessEqual(ttft.min, ttft.mean)
        self.assertLessEqual(ttft.mean, ttft.max)
        self.assertEqual(result.total_s.n, 3)  # type: ignore[union-attr]
        self.assertEqual(result.tps.n, 3)  # type: ignore[union-attr]
        self.assertEqual(report.to_dict()["prompt"]["runs"], 3)
        json.dumps(report.to_dict())  # must be serializable

    def test_warmup_runs_are_discarded(self) -> None:
        with MockLLMServer(first_token_delay=0.01, token_delay=0.0) as server:
            target = ModelTarget(name="m", url=server.url, model="mock-model")
            report = run_benchmark([target], BenchmarkConfig(prompt="hi", runs=2), warmup=1)
            self.assertEqual(len(server.requests), 3)
        self.assertEqual(len(report.results[0].runs), 2)
        self.assertEqual(report.warmup, 1)

    def test_progress_callback(self) -> None:
        events = []
        with MockLLMServer(first_token_delay=0.01, token_delay=0.0) as server:
            target = ModelTarget(name="m", url=server.url, model="mock-model")
            run_benchmark(
                [target],
                BenchmarkConfig(prompt="hi", runs=2),
                progress=lambda t, index, m: events.append((t.name, index, m.ok)),
            )
        self.assertEqual(events, [("m", 1, True), ("m", 2, True)])

    def test_parallel_jobs_keep_target_order(self) -> None:
        with (
            MockLLMServer(first_token_delay=0.02, token_delay=0.0) as first,
            MockLLMServer(first_token_delay=0.02, token_delay=0.0) as second,
        ):
            targets = [
                ModelTarget(name="one", url=first.url, model="mock-model"),
                ModelTarget(name="two", url=second.url, model="mock-model"),
            ]
            report = run_benchmark(targets, BenchmarkConfig(prompt="hi", runs=1), jobs=2)
        self.assertEqual([result.target.name for result in report.results], ["one", "two"])
        self.assertTrue(all(result.ok for result in report.results))

    def test_all_failed_target_is_not_ok(self) -> None:
        server = MockLLMServer()
        server.start()
        url = server.url
        server.stop()
        target = ModelTarget(name="dead", url=url, model="mock-model")
        report = run_benchmark([target], BenchmarkConfig(prompt="hi", runs=2, timeout=2))
        result = report.results[0]
        self.assertFalse(result.ok)
        self.assertEqual(len(result.failures), 2)
        self.assertIn("Failures:", format_table(report))


class ExpectationTests(unittest.TestCase):
    """The optional quality gate: a fast but wrong answer must not win."""

    def test_no_expectation_means_no_verdict(self) -> None:
        target = ModelTarget(name="m", url="http://x", model="m")
        self.assertFalse(target.has_expectations)
        self.assertEqual(target.check("anything"), (None, None))

    def test_substring_pass_and_fail(self) -> None:
        target = ModelTarget(
            name="m", url="http://x", model="m", expect_contains=("Paris", "France")
        )
        self.assertEqual(target.check("Paris is in France"), (True, None))
        passed, reason = target.check("Paris is in Texas")
        self.assertFalse(passed)
        self.assertIn("France", reason or "")

    def test_regex_pass_and_fail(self) -> None:
        target = ModelTarget(name="m", url="http://x", model="m", expect_regex=(r"\b4\b",))
        self.assertEqual(target.check("the answer is 4."), (True, None))
        passed, reason = target.check("the answer is 5.")
        self.assertFalse(passed)
        self.assertIn("4", reason or "")

    def test_parse_string_list_and_object(self) -> None:
        self.assertEqual(parse_expect_spec("Paris"), (("Paris",), ()))
        self.assertEqual(parse_expect_spec(["a", "b"]), (("a", "b"), ()))
        self.assertEqual(
            parse_expect_spec({"contains": "a", "regex": ["^b", "c$"]}),
            (("a",), ("^b", "c$")),
        )
        self.assertEqual(parse_expect_spec([{"regex": "^a"}, "b"]), (("b",), ("^a",)))
        self.assertEqual(parse_expect_spec(None), ((), ()))

    def test_invalid_regex_is_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            parse_expect_spec({"regex": "(unclosed"})

    def test_unknown_or_empty_expect_is_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            parse_expect_spec({"substring": "a"})
        with self.assertRaises(ConfigError):
            parse_expect_spec([""])
        with self.assertRaises(ConfigError):
            parse_expect_spec(42)

    def test_stream_chat_records_the_verdict(self) -> None:
        with MockLLMServer(first_token_delay=0.01, token_delay=0.0) as server:
            good = stream_chat(
                ModelTarget(
                    name="good", url=server.url, model="mock-model", expect_contains=("mock LLM",)
                ),
                "hi",
            )
            bad = stream_chat(
                ModelTarget(
                    name="bad",
                    url=server.url,
                    model="mock-model",
                    expect_regex=(r"^\d+ apples$",),
                ),
                "hi",
            )
            untested = stream_chat(
                ModelTarget(name="plain", url=server.url, model="mock-model"), "hi"
            )
        self.assertTrue(good.ok, good.error)
        self.assertIs(good.passed, True)
        self.assertIsNone(good.check_reason)
        self.assertIs(bad.passed, False)
        self.assertIn("apples", bad.check_reason or "")
        self.assertIsNone(untested.passed)

    def test_failed_request_has_no_verdict(self) -> None:
        with MockLLMServer(status=500) as server:
            measurement = stream_chat(
                ModelTarget(name="m", url=server.url, model="mock-model", expect_contains=("x",)),
                "hi",
            )
        self.assertFalse(measurement.ok)
        self.assertIsNone(measurement.passed)

    def test_report_aggregates_the_verdict(self) -> None:
        with MockLLMServer(first_token_delay=0.01, token_delay=0.0) as server:
            target = ModelTarget(
                name="m", url=server.url, model="mock-model", expect_contains=("mock LLM",)
            )
            report = run_benchmark([target], BenchmarkConfig(prompt="hi", runs=2))
        result = report.results[0]
        self.assertIs(result.passed, True)
        payload = report.to_dict()["results"][0]
        self.assertIs(payload["passed"], True)
        self.assertEqual(payload["expect"]["contains"], ["mock LLM"])
        self.assertIs(payload["runs"][0]["passed"], True)

    def test_report_flags_a_failing_target(self) -> None:
        with MockLLMServer(first_token_delay=0.01, token_delay=0.0) as server:
            target = ModelTarget(
                name="m", url=server.url, model="mock-model", expect_contains=("banana",)
            )
            report = run_benchmark([target], BenchmarkConfig(prompt="hi", runs=1))
        result = report.results[0]
        self.assertIs(result.passed, False)
        self.assertIn("banana", result.check_reason or "")
        table = format_table(report)
        self.assertIn("FAIL", table)
        self.assertIn("Quality check failed", table)

    def _mixed_report(self, verdicts):
        """A report where len(verdicts) runs happened: None means the run failed."""
        target = ModelTarget(name="m", url="http://127.0.0.1:9/v1/chat/completions", model="mock")
        runs = []
        for index, verdict in enumerate(verdicts):
            if verdict is None:
                runs.append(
                    Measurement(target="m", model="mock", index=index, ok=False, error="500")
                )
            else:
                runs.append(
                    Measurement(
                        target="m",
                        model="mock",
                        index=index,
                        ttft_s=0.01,
                        total_s=0.2,
                        completion_tokens=10,
                        passed=verdict,
                    )
                )
        report = Report(
            prompt="hi",
            config=BenchmarkConfig(prompt="hi", runs=len(verdicts)),
            results=[TargetReport(target=target, runs=runs)],
            started_at="2026-01-01T00:00:00Z",
            duration_s=1.0,
        )
        return report, report.results[0]

    def test_check_uses_the_runs_that_returned(self) -> None:
        report, result = self._mixed_report([True, None, None])
        self.assertIs(result.passed, True)
        table = format_table(report)
        self.assertIn("1/3", table)
        self.assertIn("PASS", table)

    def test_check_fails_when_the_only_answer_mismatches(self) -> None:
        report, result = self._mixed_report([None, False, None])
        self.assertIs(result.passed, False)
        self.assertIn("FAIL", format_table(report))

    def test_check_is_dash_when_every_run_failed(self) -> None:
        report, result = self._mixed_report([None, None, None])
        self.assertIsNone(result.passed)
        table = format_table(report)
        self.assertIn("0/3", table)
        self.assertNotIn("PASS", table)
        self.assertNotIn("FAIL", table)

    def test_models_json_expect_field(self) -> None:
        with MockLLMServer(first_token_delay=0.01, token_delay=0.0) as server:
            path = self._write(
                json.dumps(
                    {
                        "models": [
                            {
                                "name": "m",
                                "url": server.url,
                                "model": "mock-model",
                                "expect": {"contains": ["mock LLM"], "regex": ["Done"]},
                            }
                        ]
                    }
                )
            )
            targets, _ = load_targets(path)
        self.assertEqual(targets[0].expect_contains, ("mock LLM",))
        self.assertEqual(targets[0].expect_regex, ("Done",))

    def _write(self, text: str) -> str:
        fd, path = tempfile.mkstemp(suffix=".json", prefix="llm-speed-diff-")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        self.addCleanup(os.unlink, path)
        return path


class CliExpectationTests(TempFilesMixin, unittest.TestCase):
    def _run(self, argv: list[str]) -> tuple[int, str, str]:
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_expect_flag_passes(self) -> None:
        with MockLLMServer(first_token_delay=0.01, token_delay=0.0) as server:
            code, out, _ = self._run(
                [
                    "--model",
                    f"{server.url},,mock-model",
                    "--runs",
                    "1",
                    "--expect",
                    "mock LLM",
                ]
            )
        self.assertEqual(code, 0)
        self.assertIn("PASS", out)

    def test_expect_flag_fails_with_exit_code_3(self) -> None:
        with MockLLMServer(first_token_delay=0.01, token_delay=0.0) as server:
            code, out, _ = self._run(
                [
                    "--model",
                    f"{server.url},,mock-model",
                    "--runs",
                    "1",
                    "--expect",
                    "banana",
                    "--json",
                ]
            )
        self.assertEqual(code, 3)
        payload = json.loads(out)
        result = payload["results"][0]
        self.assertIs(result["passed"], False)
        self.assertIs(result["runs"][0]["passed"], False)
        self.assertIn("banana", result["check"])

    def test_expect_regex_flag(self) -> None:
        with MockLLMServer(first_token_delay=0.01, token_delay=0.0) as server:
            code, out, _ = self._run(
                [
                    "--model",
                    f"{server.url},,mock-model",
                    "--runs",
                    "1",
                    "--expect-regex",
                    r"Hello world.*Done!$",
                ]
            )
        self.assertEqual(code, 0)
        self.assertIn("PASS", out)

    def test_invalid_expect_regex_is_a_usage_error(self) -> None:
        with MockLLMServer() as server:
            code, _, err = self._run(
                ["--model", f"{server.url},,mock-model", "--expect-regex", "(unclosed"]
            )
        self.assertEqual(code, 2)
        self.assertIn("valid regex", err)

    def test_defaults_expect_applies_to_every_target(self) -> None:
        with MockLLMServer(first_token_delay=0.01, token_delay=0.0) as server:
            path = self.write_temp(
                json.dumps(
                    {
                        "defaults": {"runs": 1, "max_tokens": 8, "expect": "mock LLM"},
                        "models": [
                            {"name": "a", "url": server.url, "model": "mock-model"},
                            {
                                "name": "b",
                                "url": server.url,
                                "model": "mock-model",
                                "expect": "banana",
                            },
                        ],
                    }
                )
            )
            code, out, _ = self._run(["--targets", path, "--json"])
        payload = json.loads(out)
        self.assertEqual(payload["results"][0]["passed"], True)
        self.assertEqual(payload["results"][1]["passed"], False)
        self.assertEqual(payload["results"][1]["expect"]["contains"], ["banana"])
        self.assertEqual(code, 3)

    def test_untested_targets_show_a_dash(self) -> None:
        with MockLLMServer(first_token_delay=0.01, token_delay=0.0) as server:
            code, out, _ = self._run(["--model", f"{server.url},,mock-model", "--runs", "1"])
        self.assertEqual(code, 0)
        self.assertIn("—", out)


class CliTests(TempFilesMixin, unittest.TestCase):
    def _run(self, argv: list[str]) -> tuple[int, str, str]:
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_json_output(self) -> None:
        os.environ["MOCK_KEY"] = "secret-a"
        self.addCleanup(os.environ.pop, "MOCK_KEY", None)
        with MockLLMServer(first_token_delay=0.02, token_delay=0.0) as server:
            code, out, _ = self._run(
                [
                    "--model",
                    f"{server.url},MOCK_KEY,mock-model",
                    "--prompt",
                    "hi",
                    "--runs",
                    "2",
                    "--max-tokens",
                    "8",
                    "--json",
                    "--quiet",
                ]
            )
            request = server.requests[0]
            self.assertEqual(request["headers"]["Authorization"], "Bearer secret-a")
            self.assertNotIn("temperature", request["body"])

        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["tool"], "llm-speed-diff")
        self.assertEqual(data["version"], __version__)
        self.assertEqual(data["prompt"]["runs"], 2)
        self.assertEqual(data["prompt"]["text"], "hi")
        result = data["results"][0]
        self.assertEqual(result["name"], "mock-model")
        self.assertTrue(result["ok"])
        self.assertEqual(result["successes"], 2)
        self.assertEqual(len(result["runs"]), 2)
        self.assertEqual(result["endpoint"], f"http://127.0.0.1:{server.port}/v1/chat/completions")
        self.assertIsNotNone(result["stats"]["ttft_ms"])
        self.assertIsNotNone(result["stats"]["tps"])
        self.assertGreater(result["runs"][0]["ttft_ms"], 0)
        self.assertEqual(result["tokens"]["completion"], 10)

    def test_table_output(self) -> None:
        with MockLLMServer(first_token_delay=0.01, token_delay=0.0) as server:
            code, out, _ = self._run(
                ["--model", f"{server.url},,mock-model", "--runs", "1", "--max-tokens", "8"]
            )
        self.assertEqual(code, 0)
        self.assertIn("TTFT", out)
        self.assertIn("TPS", out)
        self.assertIn("mock-model", out)
        self.assertIn("1/1", out)
        self.assertIn("no price", out)  # mock-model has no built-in price

    def test_price_flags_fill_cost(self) -> None:
        with MockLLMServer(first_token_delay=0.01, token_delay=0.0, prompt_tokens=7) as server:
            code, out, _ = self._run(
                [
                    "--model",
                    f"{server.url},,mock-model",
                    "--runs",
                    "1",
                    "--price-in",
                    "1",
                    "--price-out",
                    "2",
                    "--json",
                ]
            )
        self.assertEqual(code, 0)
        run = json.loads(out)["results"][0]["runs"][0]
        self.assertAlmostEqual(run["cost_usd"], (7 * 1.0 + 10 * 2.0) / 1_000_000, places=8)

    def test_prompt_file(self) -> None:
        path = self.write_temp("prompt from a file", suffix=".txt")
        with MockLLMServer(first_token_delay=0.01, token_delay=0.0) as server:
            code, _, _ = self._run(
                [
                    "--model",
                    f"{server.url},,mock-model",
                    "--prompt-file",
                    path,
                    "--runs",
                    "1",
                ]
            )
            sent = server.requests[0]["body"]["messages"][0]["content"]
        self.assertEqual(code, 0)
        self.assertEqual(sent, "prompt from a file")

    def test_config_file_and_partial_failure(self) -> None:
        dead = MockLLMServer()
        dead.start()
        dead_url = dead.url
        dead.stop()
        with MockLLMServer(first_token_delay=0.01, token_delay=0.0) as server:
            path = self.write_temp(
                json.dumps(
                    {
                        "defaults": {"runs": 1, "max_tokens": 8, "timeout": 2},
                        "models": [
                            {"name": "good", "url": server.url, "model": "mock-model"},
                            {"name": "dead", "url": dead_url, "model": "other"},
                        ],
                    }
                )
            )
            code, out, _ = self._run(["--targets", path, "--json"])

        self.assertEqual(code, 1)
        results = {item["name"]: item for item in json.loads(out)["results"]}
        self.assertTrue(results["good"]["ok"])
        self.assertFalse(results["dead"]["ok"])
        self.assertTrue(results["dead"]["errors"])

    def test_no_stream_usage_flag(self) -> None:
        with MockLLMServer(first_token_delay=0.01, token_delay=0.0, include_usage=False) as server:
            code, out, _ = self._run(
                [
                    "--model",
                    f"{server.url},,mock-model",
                    "--runs",
                    "1",
                    "--no-stream-usage",
                    "--json",
                ]
            )
            body = server.requests[0]["body"]
        self.assertEqual(code, 0)
        self.assertNotIn("stream_options", body)
        self.assertTrue(json.loads(out)["results"][0]["tokens"]["estimated"])

    def test_no_targets_is_usage_error(self) -> None:
        code, _, err = self._run([])
        self.assertEqual(code, 2)
        self.assertIn("no targets", err)

    def test_bad_model_spec_is_usage_error(self) -> None:
        code, _, err = self._run(["--model", "just-a-url"])
        self.assertEqual(code, 2)
        self.assertIn("invalid --model", err)

    def test_runs_zero_rejected(self) -> None:
        with MockLLMServer() as server:
            code, _, err = self._run(["--model", f"{server.url},,mock-model", "--runs", "0"])
        self.assertEqual(code, 2)
        self.assertIn("--runs", err)

    def test_missing_config_file(self) -> None:
        code, _, err = self._run(["--targets", "does-not-exist.json"])
        self.assertEqual(code, 2)
        self.assertIn("cannot read", err)

    def test_version_flag(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(SystemExit) as caught:
            main(["--version"])
        self.assertEqual(caught.exception.code, 0)
        self.assertIn(__version__, out.getvalue())


if __name__ == "__main__":
    unittest.main()
