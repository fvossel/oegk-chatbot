# OEKG-Chatbot

An LLM-powered chatbot for exploring and querying the [Open Energy Knowledge Graph (OEKG)](https://openenergyplatform.org/) from the Open Energy Platform (OEP).

Ask natural-language questions about OEKG data and get answers backed by SPARQL queries that are generated, validated, executed and summarised for you — with the underlying query and an interactive, downloadable result table always one click away.

---

## ✨ Features

- **Natural language → SPARQL** over the OEKG, using retrieval-augmented generation against the ontology.
- **Asks which term you mean** — when a question fits several ontology terms ("How many factsheets?" fits scenario, model and framework factsheets, with different counts), the chat offers those terms in plain words (the OEO/OEKG definition is in the tooltip) and continues with your pick, or with all of them, instead of guessing. It only asks when the answer would differ, never for a clear question, and stops asking for the session once you choose "decide for me".
- **Knows everyday names** — `classes.json` lists the names users call a term by (`aliases`): "scenarios" means scenario factsheets, "bundles" and "studies" mean scenario bundles (not study reports). The names are listed once, in English; the model maps a question in any language or spelling onto them ("Scenarien", "scénarios", "estudios"), so no word lists per language live in code. A question that uses such a name is not asked about. A new default is a data change, not a code change.
- **Answers in your language** — the summary, the query explanation, the bot's own replies and the "which term?" question are written in the language you asked in (English for English, German for German, and likewise for others). The language is judged by the model, not by code; ontology definitions, button labels of the interface and error messages stay English.
- **Self-correcting queries** — if the endpoint rejects a query, the error is fed back to the model for a repair attempt; generated identifiers are also checked against the known vocabulary before execution.
- **Interactive results** — answers come with a real, sortable table plus **CSV/Excel download** and clickable links to the underlying OEP resources.
- **Inspectable SPARQL** — the generated query is shown open next to every answer, so it gets checked rather than trusted, with copy-to-clipboard and an on-demand plain-language explanation.
- **Saved questions** — re-run previously answered questions instantly from a shared, file-backed cache; add or curate entries manually.
- **Live OEP data** — when a result references an OEP dataset, load (on demand) a preview of the **actual table rows** plus an OEMetadata card (units, time/region coverage, license & attribution, sources); OEO ontology terms link to their authoritative definitions.

---

## 🏗️ Architecture

The Streamlit entry point [`streamlit_app.py`](streamlit_app.py) only wires things together and renders the UI. All domain logic lives in the `oekg/` package:

| Module | Responsibility |
| --- | --- |
| `oekg/config.py` | Central, env-overridable configuration (`AppConfig`). |
| `oekg/resources.py` | Loads the FAISS index, ontology docs and system prompts. |
| `oekg/retrieval.py` | Embeds a query and returns the top-k ontology documents. |
| `oekg/build_index.py` | Manual rebuild of `vector_store.faiss` + `ids.json`. |
| `oekg/llm.py` | SPARQL generation, summarisation and explanation via any OpenAI-compatible Chat Completions endpoint. |
| `oekg/disambiguation.py` | Offers the matching ontology terms when a question is ambiguous. |
| `oekg/validation.py` | Offline check of generated URIs against the OEKG vocabulary. |
| `oekg/oep.py` | OEP SPARQL execution, URI resolution and scenario bundling. |
| `oekg/pipeline.py` | End-to-end orchestration (`RagPipeline`). |
| `oekg/cache.py` | Persistent question → SPARQL cache. |
| `oekg/privacy.py` | Privacy policy loading and consent bookkeeping. |
| `oekg/logging_setup.py` | Rotating request/error logs. |
| `oekg/healthcheck.py` | Probe of app, chat, embeddings and SPARQL endpoint; mails on failure. |

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/fvossel/oegk-chatbot.git
cd oegk-chatbot
```

### 2. Install requirements

Use a **Python 3.10+ virtual environment**:

```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
# or, for an editable install with dev tooling:
pip install -e ".[dev]"
```

### 3. Configure credentials

Copy [`.env.example`](.env.example) to `.env` and fill in your keys (`.env` is gitignored):

```dotenv
LLM_API_KEY="YOUR_GATEWAY_API_KEY"
EMBEDDING_API_KEY="YOUR_GATEWAY_API_KEY"
OEP_TOKEN="YOUR_OEP_API_TOKEN"
```

Everything runs on **Osnabrück University** infrastructure, on its LiteLLM gateway
(`litellm.uni-osnabrueck.de`):

| | Model |
| --- | --- |
| Chat | `Qwen/Qwen3.8-27B-FP8` |
| Embeddings | `bge-m3` |

No question text reaches a commercial model provider. Chat and embeddings are
configured separately, so each has its own key variable and neither falls back to
the other; with the default endpoints both hold the same gateway key. Any
OpenAI-compatible endpoint can be configured instead via `OEKG_LLM_BASE_URL` and
`OEKG_EMBEDDING_BASE_URL`, but changing the embedding model or its endpoint
**requires rebuilding the vector store** (see step 4): query and document
vectors must come from the same model.

**Reasoning** is wanted for SPARQL generation, the one step where it changes
the result, and is pure latency for summaries, explanations and the ambiguity
check (about 0.3 s without it, tens of seconds with it). It is a per-request
switch, `OEKG_LLM_NO_THINK=1` (the default), which the gateway's Qwen honours, so
one model serves every task. A SPARQL generation can reason for minutes, which is
why `OEKG_LLM_TIMEOUT` defaults to 300 s. How deeply it reasons is
`OEKG_LLM_REASONING_EFFORT` (default `medium`): Qwen3.8's own default, `xhigh`,
spends about ten times the tokens on the same queries. Set `OEKG_LLM_NO_THINK=0` for an
endpoint that rejects unknown parameters, and then point `OEKG_SUMMARY_MODEL` at a
model that does not reason. An endpoint that ties reasoning to the model id (a
LibreChat agents API does) needs that split anyway: one model for
`OEKG_SPARQL_MODEL`, a non-reasoning one for `OEKG_SUMMARY_MODEL`.

All other settings have sensible defaults and can be overridden via `OEKG_*` environment variables (see the table below or `.env.example`).

### 4. Resources

The RAG resources ship with the repository and need no manual setup:
`vector_store.faiss`, `classes.json`, `relations_final.json`, `ids.json`,
`sparql_system_prompt.txt`, `summary_system_prompt.txt`, `logo.svg`.

The index ships pre-built with `bge-m3` (1024 dimensions, 60 ontology
documents). If you change `OEKG_EMBEDDING_MODEL` or
`OEKG_EMBEDDING_BASE_URL`, regenerate it so document and query vectors match:

```bash
python -m oekg.build_index
```

The app refuses to start if the index and `ids.json` disagree, so a half-done
switch fails loudly instead of degrading retrieval silently.

### 5. Run the app

```bash
streamlit run streamlit_app.py
```

The app is served at `http://localhost:8501`. Because `.streamlit/config.toml`
sets `headless = true`, the browser is **not** opened automatically — open the
printed URL yourself. To serve on the privileged port 80 (production), add
`--server.port 80`.

---

## ⚙️ Configuration

All variables are optional except the three credentials. Defaults are shown.

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_API_KEY` | — | **Required.** API key of the chat endpoint (the gateway). |
| `EMBEDDING_API_KEY` | — | **Required.** API key of the embeddings endpoint (the gateway; same key). |
| `OEP_TOKEN` | — | **Required.** OEP API token. |
| `OEKG_LLM_BASE_URL` | `https://litellm.uni-osnabrueck.de/v1` | OpenAI-compatible Chat Completions endpoint. |
| `OEKG_SPARQL_MODEL` | `Qwen/Qwen3.8-27B-FP8` | Model for SPARQL generation (reasons). |
| `OEKG_SUMMARY_MODEL` | `Qwen/Qwen3.8-27B-FP8` | Model for summaries, explanations and the ambiguity check (reasoning off). |
| `OEKG_LLM_NO_THINK` | `1` | Request no reasoning for the short tasks. Set `0` if the endpoint rejects unknown parameters. |
| `OEKG_LLM_REASONING_EFFORT` | `medium` | Reasoning depth for SPARQL generation (Qwen3.8: `low`, `medium`, `xhigh`). Empty sends none. |
| `OEKG_LLM_TIMEOUT` | `300` | Per-attempt timeout for the chat endpoint (seconds). |
| `OEKG_LLM_MAX_RETRIES` | `1` | Retries after a timeout or 429/5xx from the chat endpoint. |
| `OEKG_EMBEDDING_BASE_URL` | `https://litellm.uni-osnabrueck.de/v1` | OpenAI-compatible embeddings endpoint. |
| `OEKG_EMBEDDING_MODEL` | `bge-m3` | Embedding model (must match the FAISS index). |
| `OEKG_RETRIEVAL_TOP_K` | `10` | Number of ontology docs retrieved per query. |
| `OEKG_MAX_USER_HISTORY` | `5` | User turns kept as conversation context. |
| `OEKG_MAX_SUMMARY_CHARS` | `10000` | Max result size (chars) that is summarised. |
| `OEKG_MAX_INPUT_CHARS` | `2000` | Max length of a user question. |
| `OEKG_PROMPT_CACHE_KEY` | _(empty)_ | Optional prompt-cache routing key. |
| `OEKG_DISAMBIGUATION` | `1` | Ask which ontology term is meant when a question fits several. One extra short model call per fresh question. |
| `OEKG_DISAMBIGUATION_CANDIDATES` | `60` | Classes the model weighs against the question, best matches first (the default covers all). |
| `OEKG_DISAMBIGUATION_MAX_OPTIONS` | `4` | Upper bound on the choices offered. |
| `OEKG_URI_VALIDATION` | `1` | Validate generated URIs against the vocabulary. |
| `OEKG_NORMALISE_OUTPUT` | `1` | Strip stray markdown fences/labels from model output. |
| `OEKG_SYNTAX_VALIDATION` | `1` | Local rdflib syntax pre-flight (advisory). |
| `OEKG_SCHEMA_VALIDATION` | `1` | Flag predicate objects outside their declared range. |
| `OEKG_ENTITY_GROUNDING` | `1` | Resolve entity mentions against real graph labels. |
| `OEKG_GROUNDING_MAX_MENTIONS` | `6` | Max entity mentions grounded per question. |
| `OEKG_GROUNDING_MIN_LEN` | `3` | Min length of a grounded mention. |
| `OEKG_GROUNDING_RESULTS_PER_MENTION` | `5` | Max resolved labels per mention. |
| `OEKG_NEAR_MISS` | `1` | Enrich empty-result retries with real near-miss labels. |
| `OEKG_NEAR_MISS_LIMIT` | `8` | Max near-miss labels fetched. |
| `OEKG_NEAR_MISS_MIN_TOKEN` | `4` | Min mention-token length for near-miss search. |
| `OEKG_EXISTING_VALUES_LIMIT` | `300` | On empty results, list up to this many values the query finds without its string constraints, so the model can map abbreviations, translations and spellings onto them. `0` turns it off. |
| `OEKG_SPARQL_ENDPOINT` | OEP OEKG SPARQL URL | SPARQL endpoint. |
| `OEKG_SPARQL_RETRIES` | `3` | Network retries per query. |
| `OEKG_SPARQL_RETRY_DELAY` | `2` | Seconds between retries. |
| `OEKG_SPARQL_TIMEOUT` | `30` | Per-request timeout (seconds). |
| `OEKG_SPARQL_REPAIR_ROUNDS` | `2` | LLM self-correction rounds on endpoint errors. |
| `OEKG_OEP_API_BASE` | OEP REST API base | Base URL for dataset preview/metadata. |
| `OEKG_DATASET_PREVIEW_ROWS` | `50` | Rows fetched for an inline dataset preview. |
| `OEKG_CACHE_ENABLED` | `1` | Enable the question→SPARQL cache. |
| `OEKG_CACHE_PATH` | `query_cache.json` | Cache file location. |
| `OEKG_SEMANTIC_CACHE` | `1` | Offer the closest cached paraphrase (with confirmation). |
| `OEKG_SEMANTIC_CACHE_THRESHOLD` | `0.92` | Min cosine similarity for a semantic match. |
| `OEKG_PRIVACY_POLICY_PATH` | `PRIVACY.md` | Policy shown in the consent gate. |
| `OEKG_REQUIRE_CONSENT` | `1` | Require explicit consent before the chatbot can be used. |
| `OEKG_LOG_DIR` | `logs` | Directory for request/error logs. |
| `OEKG_HEALTH_MAIL_TO` | _(empty)_ | Recipient of health alerts. Required for mail. |
| `OEKG_HEALTH_SMTP_HOST` | _(empty)_ | SMTP relay. Required for mail. |
| `OEKG_HEALTH_SMTP_PORT` | `587` | `587` uses STARTTLS, `465` implicit TLS. |
| `OEKG_HEALTH_SMTP_STARTTLS` | `1` | Credentials are never sent without TLS. |
| `OEKG_HEALTH_SMTP_USER` | _(empty)_ | SMTP login; empty means no login. |
| `HEALTH_SMTP_PASSWORD` | — | SMTP password (a secret, hence no `OEKG_` prefix). |
| `OEKG_HEALTH_MAIL_FROM` | SMTP user | Sender address. |
| `OEKG_HEALTH_FAILURES` | `2` | Consecutive failing runs before the first alert. |
| `OEKG_HEALTH_APP_URL` | `http://127.0.0.1:3030/_stcore/health` | URL the app probe requests. |
| `OEKG_LOG_LEVEL` | `INFO` | Log level. |

---

## 🩺 Health check

`python -m oekg.healthcheck` probes what a question actually needs: the web app,
the chat model, the embedding model (including that its vector size still matches
`vector_store.faiss`) and the OEKG SPARQL endpoint. A page that loads while every
question fails is the case it exists for.

It mails once when `OEKG_HEALTH_FAILURES` consecutive runs (default 2) have failed
and once when everything passes again, not on every run. An alert that could not be
sent is retried on the next run. The chat probe makes the short-task request
(reasoning off); a reasoning pass can take minutes. A probe on the host cannot report that the
host itself is down, which needs an external check on the public URL.

Configure it in `.env` (see `.env.example`), then verify the mail path:

```bash
python -m oekg.healthcheck --test-mail
```

To run it every five minutes under systemd, install the units from `deploy/`:

```bash
sudo cp deploy/oekg-healthcheck.* /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now oekg-healthcheck.timer
```

Exit codes: `0` all checks passed, `1` a check failed, `2` an alert could not be sent.

---

## 🧪 Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

The test suite covers the deterministic, network-free logic (transforms,
cache, config, URI validation) and the pipeline orchestration with injected
fakes. CI runs lint + tests on every push (see `.github/workflows/ci.yml`).

---

## 🛡️ Privacy

The app ships with its own privacy policy, [`PRIVACY.md`](PRIVACY.md), and
**gates itself behind an explicit consent checkbox**: the policy is shown on
first use and neither the language model, the shared question cache nor the
saved-questions list is reachable until the user accepts it. Consent lives in
the Streamlit session only (no cookie, no client-side storage) and can be
withdrawn at any time from the sidebar.

Consent is bound to a fingerprint of the policy text, so **editing `PRIVACY.md`
automatically re-prompts** everyone for renewed consent.

In short:

- Your questions, relevant context, and parts of the knowledge graph are sent to the university's LiteLLM gateway (chat and embeddings), operated by Osnabrück University and processed in Germany.
- No user input is transferred outside the EU, and nothing is sent to a commercial model provider.
- `logs/requests.log` records the **text of every question** (no IP address or user identifier).
- `query_cache.json` is **shared between all users**; entries are only written on an explicit user action.
- **Do not submit personal, confidential, or sensitive information.**

> **Operators:** `PRIVACY.md` names the controller of the reference deployment
> and describes *this* code's behaviour. If you run a modified or independently
> hosted instance, review it, adjust the controller and retention details, and
> point `OEKG_PRIVACY_POLICY_PATH` at your version. It is a starting point, not
> legal advice.

---

## 📄 License

[Apache License 2.0](LICENSE) – see LICENSE file for details.
