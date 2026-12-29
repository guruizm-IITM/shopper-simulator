# Shopper Simulator (P1)

An independent, black-box **Shopper Simulator** for evaluating **Rhaena** strictly through her public API (`POST /api/v1/chat`).

It simulates realistic, autonomous online jewellery shoppers with evolving internal state (preferences, budget, trust, patience, frustration, satisfaction, shown/rejected products), lets the **Shopper Agent** own its final experience rating (`1.0`–`10.0`), and runs a separate **Evaluation Analyst** pass purely for diagnosis.

**Rhaena's repository is never imported or modified.**

## Setup

```bash
cd /home/guruizm/projects/shopper-simulator
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set your **Free Tier** Gemini API key (from the IITM Virtual Teaching Assistant project's Google account):

```dotenv
SIMULATOR_GEMINI_API_KEY=<your-key>
SIMULATOR_GEMINI_MODEL=gemini-2.5-flash
SIMULATOR_RHAENA_BASE_URL=http://127.0.0.1:8001
```

`.env` is gitignored. Never commit it, print it, or paste keys into chat.

## Usage

List all 12 configurable personas (`personas/default_personas.json`):

```bash
python -m simulator list-personas
```

Run a single simulated conversation against live Rhaena P0:

```bash
python -m simulator run --persona playful_flirtatious_shopper --runs 1
```

Run the benchmark target (3 repetitions per persona; mindful of free-tier quota):

```bash
python -m simulator run --persona all --runs 3
```

Run the zero-quota mock demonstration (mock Rhaena + mock LLM):

```bash
python -m simulator demo-mock
```

Rebuild a Markdown benchmark table from saved JSON runs in `runs/`:

```bash
python -m simulator summarize
```

## Running Tests

```bash
pytest
```

## Free-Tier Quota Handling & Retries

- Requests are paced with `SIMULATOR_MIN_SECONDS_BETWEEN_LLM_CALLS` (default `4.5s`).
- `GeminiProvider` explicitly pins Google GenAI SDK retries to one attempt (`HttpRetryOptions(attempts=1)`) so retries are never duplicated between the SDK and application layer.
- Application-level retries are bounded by `SIMULATOR_MAX_LLM_RETRIES` (default `3`, up to 4 total attempts) for transient HTTP statuses `408`, `429`, `500`, `502`, `503`, `504`, and request timeouts.
- Backoff is exponential with jitter (`2.0s` base, `12.0s` base for `429`, capped at `60.0s`). Valid `Retry-After` headers (numeric seconds or HTTP-date) are respected and capped at `60.0s`.
- Permanent errors (such as `400`, `401`, `403`, `404`) fail immediately without retrying.
- Malformed JSON responses from Gemini are retried at most once (`min(max_retries, 1)`).
- When a shopper turn decision fails strict Pydantic schema validation, `ShopperAgent` performs up to one corrective retry with field-level validation feedback. If validation still fails, the run is recorded transparently as `simulator_error` (unrated) and the batch continues to the next persona.
- Daily quota exhaustion stops the batch cleanly and still persists completed runs.
- Each turn normally uses 1 Gemini call for the shopper (or 2 if a corrective validation retry is needed); each completed run adds 1 call for the shopper rating and 1 independent call for the Analyst.

## Known Limitations

- The Analyst and Shopper currently share the same Gemini project/model by default (different prompts, provider instances, and sessions). You can plug another provider into `simulator/llm.py` (`LLMProvider` protocol) later.
- A live benchmark requires Rhaena P0 running at `http://127.0.0.1:8001` and a valid Gemini API key in `.env`.
