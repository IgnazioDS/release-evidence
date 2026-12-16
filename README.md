# Release Evidence

A local agent that reviews CI evidence before a release. The demo reproduces a provenance bug where a newer green run from another commit hides a failed or missing check on the candidate. The fix scopes eligible runs to the candidate commit before looking for the newest completed run. Conflicting results at the same timestamp produce HOLD.

The evidence tool and the model are deliberately separate. The model receives the same compact tool-output schema throughout. The Sentry tool span records the original synthetic commit IDs so the selection can be audited.

## Run locally

Requires Python 3.11+ and Apple Silicon for MLX inference. The first run downloads the public Qwen3.5 2B 4-bit checkpoint.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python release.py
```

The program prints decisions, measured model time and token counts. It writes the paired results and trace IDs to `report.json`. A run fails if the corrected pipeline disagrees with a fixture’s expected result. The demo never deploys anything.

```sh
python -m unittest discover -s tests -v
python release.py --evidence-only
```

## Sentry Agent Tracing

Set `SENTRY_DSN` locally to the DSN of a Python project before running. The app creates an agent span, an evidence-tool span and a chat span for each case. The chat span carries input and output token counts measured by MLX. The tool span records the synthetic source revisions and check results. No real repository, account data or free-form user input is collected. Local inference does not incur an inference API charge.

Filtering the AI spans for environment `challenge` shows the same four synthetic cases before and after the fix. In the baseline versions of `failed` and `missing`, the tool span shows a passing result from the wrong revision. The fixed version surfaces the actual failure or missing result.
