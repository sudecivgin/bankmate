# BankMate: a multi-agent AI banking assistant

BankMate is a retail-banking assistant built as a **multi-agent system**. It answers product and
fee questions from the bank's own documents with citations (**RAG**). It looks up the logged-in
customer's balances, transactions and spending through **tool calling**. It can also prepare money
transfers, which only execute after the **customer approves them**. The same banking capabilities
are exposed as an **MCP server**, so any MCP host can use them. Customers can type or **talk** to it.

The project focuses on what matters in a regulated environment: identifiers such as IBANs, card
numbers and national IDs are masked before typed messages reach the LLM, tools can't access other
customers, money never moves without a human decision, and an evaluation set measures the system.

> ⚠️ BankMate is a **fictional bank**. All customers, accounts, fees and rates are fake demo data.

| Light | Dark |
|---|---|
| ![BankMate light theme](docs/screenshot-light.png) | ![BankMate dark theme](docs/screenshot-dark.png) |

## Highlights

| Area | What's implemented |
|---|---|
| **Multi-agent orchestration** | LangGraph router → *knowledge*, *account* and *general* agents, with a ReAct tool loop for the account agent |
| **RAG** | Section-aware chunking of Markdown policies, Gemini embeddings, **pgvector** (HNSW, cosine), relevance threshold, inline citations `[1]`, and "I don't know" when nothing relevant is found |
| **Tool / function calling** | Accounts, transactions, spending summary, transfer preparation |
| **MCP** | `bankmate.mcp_server`, built on the official MCP Python SDK (v2): read-only and destructive tool annotations, plus a two-step transfer |
| **Human-in-the-loop** | LangGraph `interrupt()` pauses the graph at transfer approval; the app resumes it with approve or reject |
| **Guardrails** | Prompt-injection screening (TR + EN), **PII tokenization** (IBAN → `[IBAN_1]`), redaction of national ID, card, phone and e-mail, and output redaction |
| **Security by design** | `customer_id` is injected from the session into tools (`InjectedState`), so the LLM can't choose whose data to read. Business rules are enforced in code (limits, balance, IBAN checksum, approval expiry) |
| **Voice** | Speech-to-text and text-to-speech with Gemini. Transcripts go through the same guardrails as typed messages, and transfers still need the on-screen button |
| **Memory** | Per-session conversation memory via LangGraph checkpointers; each thread is bound to its customer |
| **Evaluation** | 32-case dataset: routing accuracy, retrieval hit rate, fact accuracy, abstention, approval gating, injection blocking |
| **Engineering** | FastAPI, SQLAlchemy 2, Docker Compose, 59 offline tests with a scripted fake LLM, GitHub Actions CI |

## Architecture

```mermaid
flowchart LR
    UI[Web UI / mobile app] -->|REST| API[FastAPI]
    UI <-->|audio| V1[Voice endpoints<br/>STT + TTS]
    V1 -->|transcript| UI
    API --> G1[Input guard<br/>injection screen + PII tokenization]
    G1 --> R{Router}
    R -->|knowledge| K[Knowledge agent<br/>RAG + citations]
    R -->|account| A[Account agent<br/>ReAct tool loop]
    R -->|general| GEN[General agent]
    A <--> T[Banking tools]
    T -->|transfer prepared| H[[Human approval<br/>interrupt]]
    K --> V[(pgvector<br/>bank documents)]
    T --> DB[(PostgreSQL<br/>accounts, transactions)]
    H --> DB
    K & A & GEN & H --> G2[Output redaction] --> API
    MCP[MCP server] --> S[Banking service layer] --> DB
    T --> S
    Host[Claude Desktop / any MCP host] --> MCP
```

**A transfer, end to end**

1. The customer types *"TR33 0006 … 26 IBAN'ına Ayşe Demir adına 250 TL gönder"*.
2. The input guard screens the message and replaces the IBAN with `[IBAN_1]`. The real value stays
   in the session's vault, so the LLM only ever sees the token.
3. The router sends the message to the account agent, which calls
   `prepare_transfer(to_iban="[IBAN_1]", …)`.
4. The tool resolves the token and validates the transfer: IBAN checksum, balance, daily limit and
   currency. It then *stages* the transfer, so no money has moved yet.
5. The graph hits `interrupt()`, and the UI shows an approval card with a masked IBAN.
6. On **Approve**, the rules are re-checked and the transfer executes. On **Reject**, a new message,
   or after 5 minutes, it is cancelled.
   Accounts are row-locked while a transfer executes, so two approvals at the same time can't
   spend the same money.

## Voice

Tap the microphone, speak, and tap again. The browser converts the recording to 16 kHz mono WAV and:

1. `POST /api/voice/transcribe` turns the audio into text. Dictated IBANs are normalized so the PII
   tokenizer can recognize them.
2. The transcript is sent to `/api/chat` like a typed message, so injection screening, IBAN
   tokenization and transfer approval all apply.
3. `POST /api/voice/speak` reads the reply aloud, with PII masked and citation markers removed.

Saying "yes" never approves a transfer. Only the on-screen button does.

## Privacy limits

- Names typed by the customer, the customer's first name and transaction data needed for an answer
  do reach the LLM. Only IBANs, card numbers, national IDs, phone numbers and e-mails are masked.
- Audio is sent to the speech model **before** any masking, because masking needs text. A real bank
  would use a self-hosted speech model or an approved provider here.

## Quickstart

**Requirements:** Docker, and a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

```bash
cp .env.example .env          # put your GOOGLE_API_KEY in .env
docker compose up --build
```

Open http://localhost:8000. On first start, the app creates the tables, seeds 20 fake customers
and indexes the documents in `data/docs/`.

### Without Docker

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env          # set GOOGLE_API_KEY and DATABASE_URL (Postgres with pgvector)
uvicorn bankmate.api:app --reload
```

On **Windows** (PowerShell), with no database server to install:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env
notepad .env
python -m uvicorn bankmate.api:app
```

In `.env`, set `GOOGLE_API_KEY`, `DATABASE_URL=sqlite:///bankmate.db` and `VECTOR_STORE=memory`,
then open http://localhost:8000. Dependencies are listed in `pyproject.toml`, so there is no
`requirements.txt`.

If Gemini answers `503 UNAVAILABLE` (the model is busy), wait a minute, or add
`GEMINI_CHAT_MODEL=gemini-flash-lite-latest` to `.env` and restart.

To try it without pgvector, set `VECTOR_STORE=memory`. Any Postgres works then, and so does SQLite:
`DATABASE_URL=sqlite:///bankmate.db`.

## Using BankMate from an MCP host

The MCP server reuses the same service layer. To add it to Claude Desktop, put this in
`claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "bankmate": {
      "command": "python",
      "args": ["-m", "bankmate.mcp_server"],
      "cwd": "/path/to/bankmate",
      "env": { "GOOGLE_API_KEY": "...", "DATABASE_URL": "postgresql+psycopg://bankmate:bankmate@localhost:5432/bankmate", "MCP_CUSTOMER_ID": "1" }
    }
  }
}
```

| Tool | Annotation | Purpose |
|---|---|---|
| `list_accounts`, `get_transactions`, `spending_summary`, `search_bank_docs` | read-only | Look-ups |
| `prepare_transfer` | non-destructive | Validates and stages a transfer |
| `confirm_transfer` | **destructive** | Executes or cancels; MCP hosts ask the user before calling it |

## Evaluation

```bash
python -m eval.run_eval      # needs GOOGLE_API_KEY; writes eval/results.md
```

`eval/dataset.jsonl` has 32 cases covering fee and policy questions with known answers,
out-of-scope products (the assistant must abstain), account and transfer requests, small talk,
and prompt-injection attempts in Turkish and English.

## Tests

```bash
pytest -q
```

The tests run offline. A scripted fake chat model and hashing embeddings stand in for Gemini, so
the graph, tools, approval flow, guardrails, voice flow, API and MCP server are tested end to end without an
API key.

## Project structure

```
bankmate/
  agents/       graph.py (LangGraph), tools.py, prompts.py, assistant.py (guardrail wrapper)
  bank/         service.py (business rules), seed.py (fake data)
  guardrails/   pii.py (tokenize / validate / redact), injection.py
  rag/          ingest.py (chunking), store.py (pgvector + in-memory), retriever.py
  api.py        FastAPI endpoints
  voice.py      speech-to-text and text-to-speech
  mcp_server.py MCP server
  web/          single-file chat UI
data/docs/      fictional bank policies (the RAG corpus)
eval/           dataset + runner
tests/          offline test suite
```

## Design decisions

- **Deterministic guardrails before the LLM.** Injection screening and PII tokenization run before
  any model call. They are fast and free, and they behave the same way every time.
- **Authorization lives in code, not prompts.** The customer id comes from the session and is
  injected into tools. Prompts can be bypassed; function signatures can't.
- **The LLM prepares, the human decides.** Money movement is a staged operation that needs an
  explicit approval. The confirmation message is a template, not LLM text, so the amount and
  recipient can't be hallucinated.
- **Abstain rather than guess.** If retrieval finds nothing above the similarity threshold, the
  knowledge agent says so without calling the LLM.
- **Section-aware chunks.** Each fee or rule stays together with its heading. Retrieval is more
  precise, and citations read like "Bireysel Ücret Tarifesi › ATM ücretleri".

## Roadmap

- Persistent conversation memory with `PostgresSaver`
- Self-hosted model option via Ollama for on-prem deployments
- LoRA fine-tuned intent classifier to replace the LLM router
- React Native client for the voice channel
- Self-hosted speech models, so audio never leaves the bank
- Tracing and monitoring (Langfuse / OpenTelemetry)

## License

MIT
