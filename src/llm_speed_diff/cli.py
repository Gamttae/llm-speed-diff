"""Command-line interface for llm-speed-diff."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from typing import Any

from . import __version__
from .runner import (
    DEFAULT_PROMPT,
    BenchmarkConfig,
    ConfigError,
    Measurement,
    ModelTarget,
    Report,
    load_targets,
    parse_expect_spec,
    parse_model_spec,
    run_benchmark,
)

STAT_CHOICES = ("mean", "p50", "min", "max")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-speed-diff",
        description=(
            "Benchmark latency, TTFT, tokens/sec and USD cost across "
            "OpenAI-compatible chat-completion endpoints."
        ),
        epilog=(
            "Examples:\n"
            "  llm-speed-diff --targets models.json --runs 3\n"
            "  llm-speed-diff --model https://api.x.ai/v1,XAI_API_KEY,grok-4 "
            "--prompt 'hello' --json\n"
            "  llm-speed-diff --targets models.json --price-in 0.5 --price-out 1.5\n"
            "  llm-speed-diff --targets models.json --expect 'Paris' --expect-regex '^France'\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--targets",
        metavar="PATH",
        help="JSON config with a 'models' array and optional 'defaults' (e.g. models.json)",
    )
    parser.add_argument(
        "--model",
        metavar="URL,KEY_ENV,MODEL_ID[,NAME]",
        action="append",
        help="inline target; repeatable (KEY_ENV may be empty for keyless servers)",
    )
    parser.add_argument("--prompt", help="prompt text (default: built-in benchmark prompt)")
    parser.add_argument("--prompt-file", metavar="PATH", help="read the prompt from a file")
    parser.add_argument(
        "--runs", type=int, metavar="N", help="measured runs per target (default 3)"
    )
    parser.add_argument(
        "--warmup", type=int, metavar="N", help="discarded warm-up runs per target (default 0)"
    )
    parser.add_argument(
        "--max-tokens", type=int, metavar="N", help="max completion tokens (default 256)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        metavar="T",
        help="sampling temperature; omitted by default so the provider default applies",
    )
    parser.add_argument(
        "--timeout", type=float, metavar="SEC", help="per-request socket timeout (default 120)"
    )
    parser.add_argument(
        "--jobs", type=int, metavar="N", help="targets benchmarked in parallel (default 1)"
    )
    parser.add_argument(
        "--stat",
        choices=STAT_CHOICES,
        help="statistic shown in the table (default p50; JSON always has all four)",
    )
    parser.add_argument(
        "--price-in",
        type=float,
        metavar="USD",
        help="input price per 1M tokens, applied to targets without their own",
    )
    parser.add_argument(
        "--price-out",
        type=float,
        metavar="USD",
        help="output price per 1M tokens, applied to targets without their own",
    )
    parser.add_argument(
        "--stream-usage",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="ask the server to include token usage in the stream (default on)",
    )
    parser.add_argument(
        "--expect",
        action="append",
        metavar="TEXT",
        help=(
            "substring every answer must contain; repeatable, and applied to every "
            "target (a fast but wrong model then shows FAIL)"
        ),
    )
    parser.add_argument(
        "--expect-regex",
        action="append",
        metavar="PATTERN",
        help="regex every answer must match; repeatable, applied to every target",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument("--quiet", action="store_true", help="no progress lines on stderr")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def _read_prompt(args: argparse.Namespace, defaults: dict[str, Any]) -> str:
    if args.prompt is not None and args.prompt_file is not None:
        raise ConfigError("use either --prompt or --prompt-file, not both")
    if args.prompt is not None:
        return args.prompt
    if args.prompt_file is not None:
        try:
            with open(args.prompt_file, encoding="utf-8") as handle:
                text = handle.read()
        except OSError as exc:
            raise ConfigError(f"cannot read prompt file: {exc}") from exc
        if not text.strip():
            raise ConfigError("prompt file is empty")
        return text
    prompt = defaults.get("prompt", DEFAULT_PROMPT)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ConfigError("'prompt' default must be a non-empty string")
    return prompt


def _setting(args_value: Any, defaults: dict[str, Any], key: str, fallback: Any) -> Any:
    if args_value is not None:
        return args_value
    return defaults.get(key, fallback)


def _validate(settings: dict[str, Any]) -> None:
    if not isinstance(settings["stream_usage"], bool):
        raise ConfigError("stream_usage must be true or false")
    if settings["runs"] < 1:
        raise ConfigError("--runs must be at least 1")
    if settings["warmup"] < 0:
        raise ConfigError("--warmup cannot be negative")
    if settings["max_tokens"] < 1:
        raise ConfigError("--max-tokens must be at least 1")
    if settings["temperature"] is not None and settings["temperature"] < 0:
        raise ConfigError("--temperature cannot be negative")
    if settings["timeout"] <= 0:
        raise ConfigError("--timeout must be positive")
    if settings["jobs"] < 1:
        raise ConfigError("--jobs must be at least 1")
    for key in ("price_in", "price_out"):
        if settings[key] is not None and settings[key] < 0:
            raise ConfigError(f"--{key.replace('_', '-')} cannot be negative")


def _fmt_ms(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.0f} ms"


def _fmt_s(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f} s"


def _fmt_tps(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}"


def _fmt_cost(value: float | None) -> str:
    if value is None:
        return "—"
    if value == 0:
        return "$0"
    if value < 0.01:
        return f"${value:.6f}"
    return f"${value:.4f}"


def format_table(report: Report, stat: str = "p50") -> str:
    """Render a fixed-width comparison table."""
    index = STAT_CHOICES.index(stat)
    headers = ["Target", "Model", "TTFT", "Total", "TPS", "Out tok", "Cost/run", "OK", "Check"]
    rows: list[list[str]] = []
    estimated = False
    for result in report.results:
        ttft = result.ttft_ms
        total = result.total_s
        tps = result.tps
        cost = result.cost
        tokens = result.successes[0].completion_tokens if result.successes else None
        if result.successes and result.successes[0].tokens_estimated:
            estimated = True
            token_text = f"~{tokens}"
        else:
            token_text = "—" if tokens is None else str(tokens)
        ttft_value = None if ttft is None else [ttft.mean, ttft.p50, ttft.min, ttft.max][index]
        total_value = (
            None if total is None else [total.mean, total.p50, total.min, total.max][index]
        )
        tps_value = None if tps is None else [tps.mean, tps.p50, tps.min, tps.max][index]
        check_text = "—" if result.passed is None else ("PASS" if result.passed else "FAIL")
        rows.append(
            [
                result.target.name,
                result.target.model,
                _fmt_ms(ttft_value),
                _fmt_s(total_value),
                _fmt_tps(tps_value),
                token_text,
                _fmt_cost(None if cost is None else cost.mean),
                f"{len(result.successes)}/{len(result.runs)}",
                check_text,
            ]
        )

    widths = [len(header) for header in headers]
    for row in rows:
        for column, cell in enumerate(row):
            widths[column] = max(widths[column], len(cell))

    def render(cells: Sequence[str]) -> str:
        parts = []
        for column, cell in enumerate(cells):
            if column < 2 or column == len(cells) - 1:
                parts.append(cell.ljust(widths[column]))
            else:
                parts.append(cell.rjust(widths[column]))
        return "  ".join(parts).rstrip()

    lines = [render(headers), "  ".join("-" * width for width in widths)]
    lines.extend(render(row) for row in rows)

    failures = [(result.target.name, run) for result in report.results for run in result.failures]
    if failures:
        lines.append("")
        lines.append("Failures:")
        for name, run in failures:
            message = (run.error or "unknown error").replace("\n", " ")[:180]
            lines.append(f"  {name} run {run.index}: {message}")

    lines.append("")
    lines.append(
        f"{stat} across {report.config.runs} run(s) per target · "
        "TTFT = request sent → first streamed token · TPS = completion tokens ÷ (total − TTFT)"
    )
    if any(result.cost is None for result in report.results):
        lines.append(
            'Cost uses USD per 1M tokens; "—" means no price for that model '
            "(set --price-in/--price-out or price_in/price_out in models.json)."
        )
    if estimated:
        lines.append("* ~ token counts estimated from text because the server sent no usage.")
    checked = [result for result in report.results if result.passed is not None]
    if checked:
        lines.append(
            "Check = every successful run contained the expected text. "
            "“—” means no --expect/--expect-regex (or expect in models.json) was set."
        )
    failed = [result for result in report.results if result.passed is False]
    if failed:
        lines.append("")
        lines.append("Quality check failed:")
        for result in failed:
            reason = (result.check_reason or "unmet expectation").replace("\n", " ")
            lines.append(f"  {result.target.name}: {reason}")
    return "\n".join(lines)


def _progress_printer(stream: Any):
    def show(target: ModelTarget, run_index: int, measurement: Measurement) -> None:
        status = "ok " if measurement.ok else "ERR"
        ttft = _fmt_ms(None if measurement.ttft_s is None else measurement.ttft_s * 1000)
        total = _fmt_s(measurement.total_s)
        tps = _fmt_tps(measurement.tps)
        if measurement.passed is not None:
            verdict = " PASS" if measurement.passed else " FAIL"
        else:
            verdict = ""
        print(
            f"[{status}] {target.name} run {run_index}: TTFT {ttft} · total {total} · "
            f"{tps} tok/s{verdict}",
            file=stream,
        )

    return show


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        defaults: dict[str, Any] = {}
        targets: list[ModelTarget] = []
        if args.targets:
            targets, defaults = load_targets(args.targets)
        if args.model:
            targets.extend(parse_model_spec(spec) for spec in args.model)
        if not targets:
            raise ConfigError(
                "no targets: pass --targets models.json or --model URL,KEY_ENV,MODEL_ID"
            )

        prompt = _read_prompt(args, defaults)
        settings = {
            "runs": _setting(args.runs, defaults, "runs", 3),
            "warmup": _setting(args.warmup, defaults, "warmup", 0),
            "max_tokens": _setting(args.max_tokens, defaults, "max_tokens", 256),
            "temperature": _setting(args.temperature, defaults, "temperature", None),
            "timeout": _setting(args.timeout, defaults, "timeout", 120.0),
            "jobs": _setting(args.jobs, defaults, "jobs", 1),
            "stream_usage": _setting(args.stream_usage, defaults, "stream_usage", True),
            "price_in": _setting(args.price_in, defaults, "price_in", None),
            "price_out": _setting(args.price_out, defaults, "price_out", None),
            "stat": _setting(args.stat, defaults, "stat", "p50"),
        }
        try:
            for key in ("runs", "warmup", "max_tokens", "jobs"):
                settings[key] = int(settings[key])
            for key in ("temperature", "timeout"):
                if settings[key] is not None:
                    settings[key] = float(settings[key])
            for key in ("price_in", "price_out"):
                if settings[key] is not None:
                    settings[key] = float(settings[key])
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"invalid numeric setting: {exc}") from exc
        _validate(settings)
        if settings["stat"] not in STAT_CHOICES:
            raise ConfigError(f"--stat must be one of {', '.join(STAT_CHOICES)}")

        for target in targets:
            if target.price_in is None:
                target.price_in = settings["price_in"]
            if target.price_out is None:
                target.price_out = settings["price_out"]

        # Quality gate: --expect / --expect-regex beat the file, and the file's
        # top-level "defaults.expect" fills targets that have no expect of their own.
        default_contains, default_regex = parse_expect_spec(
            defaults.get("expect"), "defaults.expect"
        )
        cli_contains = tuple(args.expect or ())
        cli_regex = tuple(args.expect_regex or ())
        for pattern in cli_regex:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ConfigError(
                    f"--expect-regex {pattern!r} is not a valid regex: {exc}"
                ) from exc
        for target in targets:
            contains = list(target.expect_contains)
            regexes = list(target.expect_regex)
            if not contains and not regexes:
                contains.extend(default_contains)
                regexes.extend(default_regex)
            contains.extend(cli_contains)
            regexes.extend(cli_regex)
            target.expect_contains = tuple(contains)
            target.expect_regex = tuple(regexes)

        config = BenchmarkConfig(
            prompt=prompt,
            max_tokens=settings["max_tokens"],
            temperature=settings["temperature"],
            runs=settings["runs"],
            timeout=settings["timeout"],
            stream_usage=bool(settings["stream_usage"]),
        )

        progress = None
        if not args.quiet and not args.json and sys.stderr.isatty():
            progress = _progress_printer(sys.stderr)

        report = run_benchmark(
            targets,
            config,
            warmup=settings["warmup"],
            jobs=settings["jobs"],
            progress=progress,
        )
    except ConfigError as exc:
        print(f"llm-speed-diff: error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("llm-speed-diff: interrupted", file=sys.stderr)
        return 130

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(format_table(report, stat=settings["stat"]))

    if any(result.passed is False for result in report.results):
        return 3
    return 0 if all(result.ok for result in report.results) else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
