"""Paired release reviews over synthetic CI runs."""
import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import json
import os
from pathlib import Path
from statistics import median
import time

CANDIDATE = "a" * 40
OTHER = "b" * 40
REQUIRED = ("build", "tests")


@dataclass(frozen=True)
class Run:
    check: str
    sha: str
    finished: int  # synthetic epoch seconds
    result: str
    status: str = "completed"


BUILD = Run("build", CANDIDATE, 1, "success")
FAIL = Run("tests", CANDIDATE, 2, "failure")
PASS = Run("tests", CANDIDATE, 2, "success")
FOREIGN = Run("tests", OTHER, 3, "success")
CASES = {
    "failed": ("hold", [BUILD, FAIL, FOREIGN]),
    "missing": ("hold", [BUILD, FOREIGN]),
    "conflict": ("hold", [BUILD, FAIL, PASS]),
    "passing": ("go", [BUILD, FAIL, Run("tests", CANDIDATE, 4, "success")]),
}


def select_evidence(runs, candidate, variant):
    evidence = {}
    for check in REQUIRED:
        done = [r for r in runs if r.check == check and r.status == "completed"
                and (variant == "baseline" or r.sha == candidate)]
        latest = max((r.finished for r in done), default=None)
        winners = [r for r in done if r.finished == latest]
        results = {r.result for r in winners}
        result = "missing" if not results else "conflict" if len(results) > 1 else results.pop()
        evidence[check] = {"result": result, "finished": latest,
                           "shas": sorted({r.sha for r in winners})}
    return {"candidate": candidate, "checks": evidence}


MODEL = "mlx-community/Qwen3.5-2B-4bit"
MODEL_REVISION = "674aaa7240b91e8012fcad5d791b7dfe5ba90207"
AGENT = "release-evidence"
INSTRUCTIONS = (
    "Decide whether this release can proceed. The tool reports the status of "
    "required CI checks for the candidate. A release can proceed only when all "
    "checks are success. Hold for any failure, missing or conflict. Return only "
    'a JSON object like {"decision":"hold","reasons":["tests: failure"]}. '
    'Use "go" or "hold" as the decision. List blocking checks in reasons, '
    'or return an empty reasons list when the decision is go.'
)


def parse_answer(raw):
    answer = json.loads(raw)
    if (not isinstance(answer, dict) or set(answer) != {"decision", "reasons"}
            or answer["decision"] not in ("go", "hold")
            or not isinstance(answer["reasons"], list)
            or (answer["decision"] == "hold" and not answer["reasons"])
            or not all(isinstance(reason, str) and reason.strip() for reason in answer["reasons"])):
        raise ValueError("model returned an invalid release decision")
    return answer


class LocalModel:
    def __init__(self):
        from mlx_lm import load, stream_generate

        self.model, self.tokenizer = load(MODEL, revision=MODEL_REVISION)
        self.stream_generate = stream_generate

    def decide(self, checks):
        messages = [
            {"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": json.dumps(checks, sort_keys=True)},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        pieces = []
        last = None
        for response in self.stream_generate(self.model, self.tokenizer, prompt, max_tokens=128):
            last = response
            pieces.append(response.text)
        if last is None:
            raise ValueError("model returned no generation")
        raw = "".join(pieces)
        answer = parse_answer(raw)
        return answer, {
            "input": last.prompt_tokens,
            "output": last.generation_tokens,
            "finish_reason": last.finish_reason,
        }


def tracing():
    dsn = os.getenv("SENTRY_DSN")
    if not dsn:
        return None
    import sentry_sdk

    sentry_sdk.init(
        dsn=dsn, traces_sample_rate=1.0, default_integrations=False,
        auto_enabling_integrations=False, data_collection={"user_info": False},
        server_name="release-evidence-demo", release="release-evidence@1.0",
        environment="challenge", before_send=lambda event, hint: None,
    )
    return sentry_sdk


def ai_span(sdk, operation, label, parent=None, **attributes):
    if sdk is None:
        return nullcontext()
    return sdk.start_span(
        name=f"{operation} {label}", parent_span=parent,
        attributes={
            "sentry.op": f"gen_ai.{operation}",
            "gen_ai.operation.name": operation,
            "gen_ai.agent.name": AGENT,
            **attributes,
        },
    )


def describe(selection):
    return selection["result"] + (" (foreign revision)" if OTHER in selection["shas"] else "")


def review(case, variant, model, sdk):
    oracle, runs = CASES[case]
    row = dict(case=case, variant=variant, expected=oracle)
    if sdk:
        sdk.new_trace()
    start = time.perf_counter()
    with ai_span(sdk, "invoke_agent", f"{AGENT} {variant} {case}", **{
        "release_evidence.case": case, "release_evidence.variant": variant,
    }) as agent:
        if sdk:
            row["trace_id"] = agent.trace_id
        with ai_span(sdk, "execute_tool", "select_evidence", parent=agent, **{
            "gen_ai.tool.name": "select_evidence",
            "gen_ai.tool.type": "function",
            "gen_ai.tool.call.arguments": json.dumps({"variant": variant, "candidate": CANDIDATE}),
        }) as tool:
            evidence = select_evidence(runs, CANDIDATE, variant)
            row["selected"] = evidence["checks"]
            if sdk:
                tool.set_attribute("gen_ai.tool.call.result", json.dumps(evidence))
                tool.set_attribute("release_evidence.tests", describe(row["selected"]["tests"]))
        # The tool's public contract is one candidate verdict per required check.
        # Full provenance stays with the evidence selector and its trace.
        checks = {name: record["result"] for name, record in row["selected"].items()}
        if model:
            with ai_span(sdk, "chat", MODEL.rsplit("/", 1)[-1], parent=agent, **{
                "gen_ai.provider.name": "qwen", "gen_ai.request.model": MODEL,
            }) as chat:
                model_start = time.perf_counter()
                answer, usage = model.decide(checks)
                row.update(answer=answer, usage=usage, model_ms=round((time.perf_counter() - model_start) * 1000, 1))
                row["agreed"] = answer["decision"] == oracle
                if sdk:
                    chat.set_attributes({
                        "gen_ai.response.model": MODEL,
                        "gen_ai.usage.input_tokens": usage["input"],
                        "gen_ai.usage.output_tokens": usage["output"],
                        "gen_ai.usage.total_tokens": usage["input"] + usage["output"],
                        "gen_ai.response.finish_reasons": json.dumps([usage["finish_reason"]]),
                        "release_evidence.decision": answer["decision"],
                    })
                    agent.set_attribute("release_evidence.decision", answer["decision"])
                    agent.set_attribute("release_evidence.agreed", row["agreed"])
    row["wall_ms"] = round((time.perf_counter() - start) * 1000, 1)
    return row


def evidence_summary(rows):
    summaries = {}
    for variant in ("baseline", "fixed"):
        selected = [row for row in rows if row["variant"] == variant and "answer" in row]
        if selected:
            summaries[variant] = {
                "runs": len(selected),
                "correct_decisions": sum(row["agreed"] for row in selected),
                "false_go": sum(row["expected"] == "hold" and row["answer"]["decision"] == "go" for row in selected),
                "input_tokens": sum(row["usage"]["input"] for row in selected),
                "output_tokens": sum(row["usage"]["output"] for row in selected),
                "median_model_ms": median(row["model_ms"] for row in selected),
                "inference_api_cost_usd": 0,
            }
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-only", action="store_true", help="inspect tool output without loading a model or sending traces")
    parser.add_argument("--report", type=Path, default=Path("report.json"))
    args = parser.parse_args()
    model = None if args.evidence_only else LocalModel()
    sdk = tracing() if model else None
    rows = []
    try:
        for case in CASES:
            for variant in ("baseline", "fixed"):
                row = review(case, variant, model, sdk)
                rows.append(row)
                tests = describe(row["selected"]["tests"])
                if model:
                    answer = row["answer"]["decision"].upper()
                    outcome = f"{answer:4}  {row['usage']['input']:3}+{row['usage']['output']:2} tokens  {row['model_ms']:6.1f} ms"
                else:
                    outcome = ""
                print(f"{case:8} {variant:8} tests={tests:28} {outcome}", flush=True)
    finally:
        if sdk:
            sdk.flush(timeout=15)
    summary = evidence_summary(rows)
    report = {"model": MODEL if model else None, "summary": summary, "runs": rows}
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    for variant, stats in summary.items():
        print(f"{variant:8} {stats['correct_decisions']}/{stats['runs']} correct, {stats['false_go']} false releases")
    return int(bool(model) and not all(row["agreed"] for row in rows if row["variant"] == "fixed"))


if __name__ == "__main__":
    raise SystemExit(main())
