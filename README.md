# SwarmDesk

A multi-agent customer support demo for order questions, company policies, customer memory, and human-reviewed refund requests. SwarmDesk combines a FastAPI service and browser chat UI with a LangGraph workflow, PostgreSQL state, Pinecone retrieval, Groq chat generation, Hugging Face Sentence Transformers embeddings, input guardrails, optional Redis FAQ caching, and LangSmith tracing.

> This is a portfolio and learning project. Orders and policies are synthetic. Refund approval updates the demo database only; no payment processor is connected.

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agents-1C3C3C)](https://www.langchain.com/langgraph)
[![Groq](https://img.shields.io/badge/LLM-Groq-F55036)](https://groq.com/)
[![Embeddings](https://img.shields.io/badge/Embeddings-Sentence%20Transformers-FFD21E)](https://www.sbert.net/)
[![Pinecone](https://img.shields.io/badge/Vector%20Database-Pinecone-000000)](https://www.pinecone.io/)
[![Deployment](https://img.shields.io/badge/Deployment-AWS%20EC2%20%2B%20ECR-FF9900?logo=amazonaws&logoColor=white)](https://aws.amazon.com/)

## Contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Agent workflow](#agent-workflow)
- [Technology](#technology)
- [Repository layout](#repository-layout)
- [Run locally](#run-locally)
- [Configuration](#configuration)
- [Load policy documents](#load-policy-documents)
- [API](#api)
- [Memory and caching](#memory-and-caching)
- [Safety and human review](#safety-and-human-review)
- [Observability](#observability)
- [Docker](#docker)
- [AWS deployment](#aws-deployment)
- [Security notes](#security-notes)

## What it does

- Answers order status and delivery questions from PostgreSQL demo orders.
- Retrieves policy passages from Pinecone and drafts policy answers with Groq.
- Routes requests through specialized LangGraph nodes for supervision, orders, policies, memory, refunds, and answers.
- Stores conversation history, workflow checkpoints, events, refund requests, and explicit memory facts in PostgreSQL.
- Stores policy documents and thread-scoped semantic memories in separate Pinecone namespaces.
- Pauses eligible refund requests for a human decision and resumes the same durable workflow after approval or rejection.
- Applies deterministic input checks and optional NeMo Guardrails before agent execution.
- Optionally caches exact, normalized policy FAQ answers in Redis. Cache failures do not block the request.
- Adds request IDs and process-time headers to API responses.

## Architecture

```mermaid
flowchart TD
    U[Browser support console] --> API[FastAPI]
    API --> G[Input validation and guardrails]
    G --> W[LangGraph workflow]
    W --> S[Supervisor]
    S --> O[Order agent]
    S --> P[Policy agent]
    S --> M[Memory agent]
    O --> DB[(PostgreSQL)]
    M --> DB
    M --> V[(Pinecone customer-memory namespace)]
    P --> V2[(Pinecone company-policy namespace)]
    P -. optional exact FAQ cache .-> R[(Redis)]
    W --> H[Refund review interrupt]
    H --> W
    W --> L[Answer agent]
    L --> Q[Groq ChatGroq]
    V2 --> E[Hugging Face Sentence Transformers]
    V --> E
```

PostgreSQL is the transactional source of truth and stores LangGraph checkpoints. Pinecone is used for policy retrieval and thread-filtered semantic memory. The embedding model runs locally in the application container; it is not a Pinecone-hosted embedding model.

## Agent workflow

| Component | Responsibility |
| --- | --- |
| Supervisor | Classifies the request, finds an order ID, loads known customer facts, and selects the route. |
| Order agent | Reads the matching synthetic order from PostgreSQL and returns a clear not-found result for unknown IDs. |
| Policy agent | Searches policy passages in Pinecone and can reuse an exact FAQ answer from Redis when configured. |
| Memory agent | Saves explicitly stated facts and searches memory scoped to the current conversation thread. |
| Refund agent | Checks order and policy context, records a pending request, and decides whether it can proceed to human review. |
| Human approval agent | Pauses the LangGraph run for an approve/reject decision, then resumes it using the same thread checkpoint. |
| Answer agent | Produces the customer-facing answer without inventing order state or claiming an action that was not completed. |

Example routes:

```text
"Where is order ORD-1003?"      -> Supervisor -> Order -> Answer
"How long can I return an item?" -> Supervisor -> Policy -> Answer
"I want a refund for ORD-1002"   -> Supervisor -> Order -> Policy -> Refund -> Human review
```

## Technology

| Area | Technology |
| --- | --- |
| API and UI hosting | FastAPI, Uvicorn, Jinja2, HTML, CSS, JavaScript |
| Agent orchestration | LangGraph and LangChain Core |
| Chat generation | LangChain `ChatGroq` |
| Embeddings | Hugging Face `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions by default) |
| Vector search | Pinecone serverless, cosine metric, documents API |
| Database and checkpoints | PostgreSQL, Psycopg 3, LangGraph PostgreSQL checkpointer |
| Optional cache | Redis, exact policy FAQ answers with a configurable TTL |
| Guardrails | Deterministic validation and optional NVIDIA NeMo Guardrails |
| Tracing | LangSmith, optional |
| Container and deployment | Docker, Amazon ECR, Amazon EC2, GitHub Actions self-hosted runner |

## Repository layout

```text
SwarmDesk/
├── app/
│   ├── agents/workflow.py       # LangGraph state, routing, and agent nodes
│   ├── services/
│   │   ├── cache.py             # Optional fail-open Redis policy cache
│   │   ├── facts.py             # Memory fact extraction and memory question checks
│   │   ├── guardrails.py        # Input validation and NeMo integration
│   │   ├── llm.py               # Cached ChatGroq client and response helper
│   │   └── memory.py            # Hugging Face embeddings and Pinecone documents API
│   ├── static/                  # Browser JavaScript and CSS
│   ├── templates/index.html     # Support console
│   ├── config.py               # Environment-backed settings
│   ├── db.py                   # PostgreSQL schema, seeds, and operations
│   └── main.py                 # FastAPI routes, startup, readiness, and request metrics
├── data/
│   ├── orders.json             # Synthetic demo orders
│   └── policies.json           # Demo policy source documents
├── rails/                      # NeMo Guardrails configuration
├── docs/                       # Deployment notes and project documentation
├── .github/workflows/cicd.yaml # Syntax check, ECR build/push, and EC2 deployment
├── Dockerfile
├── requirements.txt
└── README.md
```

## Run locally

Use Python 3.12. Create a local `.env` file in the repository root (it is ignored by Git), fill in the required values from [Configuration](#configuration), and then run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Interactive API docs are at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

On first startup, the app validates required settings, creates PostgreSQL tables, inserts missing synthetic order and policy rows, opens the PostgreSQL checkpoint pool, validates the Pinecone index, and builds the graph. The first embedding-model use downloads the model weights if they are not already cached.

## Configuration

Set these in `.env` locally or in the GitHub `production` environment for deployment. Never commit real values.

| Variable | Required | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | Yes | PostgreSQL connection string for application data and graph checkpoints. |
| `GROQ_API_KEY` | Yes | Groq API key. |
| `GROQ_CHAT_MODEL` | No | Chat model ID. The current deployment workflow fallback is `qwen/qwen3.8-27b`; local application default is `llama-3.3-70b-versatile`. Set an available model explicitly for consistent behavior. |
| `PINECONE_API_KEY` | Yes | Pinecone API key. |
| `PINECONE_INDEX` | No | Pinecone index name. Current deployment workflow fallback is `swarmdesk`; application default is `enterprise-multi-agent`. |
| `PINECONE_CLOUD` | No | Pinecone serverless cloud; default `aws`. |
| `PINECONE_REGION` | No | Pinecone region; default `us-east-1`. |
| `HUGGINGFACE_EMBEDDING_MODEL` | No | Sentence Transformers model; default `sentence-transformers/all-MiniLM-L6-v2`. It must produce 384-dimensional vectors for the current index configuration. |
| `ENABLE_NEMO` | No | Enables NeMo guardrails; default `true`. Deterministic checks remain in the application. |
| `REDIS_URL` | No | Enables the optional policy FAQ cache. If absent or unavailable, requests continue without cache. |
| `POLICY_CACHE_TTL_SECONDS` | No | Redis answer lifetime; default `3600`. A value of `0` disables writes. |
| `POLICY_CACHE_VERSION` | No | Cache namespace/version; default `v1`. Change it to invalidate old cached answers. |
| `LANGSMITH_TRACING` | No | Enables LangSmith tracing when `true`; default `false`. |
| `LANGSMITH_API_KEY` | With tracing | LangSmith API key. Required when tracing is enabled. |
| `LANGSMITH_PROJECT` | No | LangSmith project name; default `SwarmDesk`. |
| `LANGSMITH_ENDPOINT` | No | LangSmith endpoint; default `https://api.smith.langchain.com`. |

Minimal local `.env` example (replace placeholders locally):

```dotenv
DATABASE_URL=postgresql://user:password@host:5432/database?sslmode=require
GROQ_API_KEY=replace-with-your-key
GROQ_CHAT_MODEL=qwen/qwen3.8-27b
PINECONE_API_KEY=replace-with-your-key
PINECONE_INDEX=swarmdesk
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
HUGGINGFACE_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
ENABLE_NEMO=true
LANGSMITH_TRACING=false
```

The deployment workflow also expects these GitHub environment secrets: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, and `ECR_REPOSITORY_NAME`. Store all credentials only in GitHub Secrets or a local ignored `.env` file.

## Load policy documents

PostgreSQL seeds the policy source rows at startup, but Pinecone indexing is a separate ingestion step. After configuring the environment and creating a 384-dimensional cosine index with a dense vector field named `embedding`, run this once (and again when policy content changes):

```powershell
python -c "from app.db import init, policies; from app.services.memory import seed_policies; init(); print(seed_policies(policies()))"
```

Policy and memory documents are written through Pinecone's documents API. The current namespaces are `company-policy` and `customer-memory`. Existing indexes must have the expected 384-dimensional dense vector field and use cosine similarity.

## API

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Browser support console. |
| `POST` | `/api/chat` | Send a question; creates a thread ID if omitted. |
| `POST` | `/api/approve` | Resume a pending human review with `approved: true` or `false`. |
| `GET` | `/api/health` | Liveness check. |
| `GET` | `/api/ready` | Startup readiness for database, graph, and Pinecone initialization. |
| `GET` | `/api/events/{thread_id}` | Agent and workflow events for a conversation. |
| `GET` | `/api/knowledge` | Policy document titles and retrieval source. |
| `GET` | `/api/orders` | Synthetic order records. |
| `GET` | `/api/history/{thread_id}` | Conversation messages. |
| `GET` | `/api/memory/{thread_id}` | Explicit facts for a conversation thread. |
| `GET` | `/api/refund-requests/{thread_id}` | Refund decisions for a conversation thread. |

Chat request:

```json
{
  "question": "Where is order ORD-1003?",
  "thread_id": "optional-existing-thread-id"
}
```

A completed response includes `thread_id`, `status: "completed"`, and `answer`. If human review is needed, the response has `status: "approval_required"` and an `approval` object. Keep the returned thread ID and pass it to `/api/approve` to resume that same workflow. Resolve a pending approval before sending another chat message on that thread.

Example PowerShell request:

```powershell
$body = @{ question = "Where is order ORD-1003?" } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/api/chat -Method Post -ContentType "application/json" -Body $body
```

Every API response includes `X-Request-ID`; normal responses also include `X-Process-Time-Ms` for basic request timing.

## Memory and caching

- PostgreSQL stores facts explicitly extracted from the conversation and keeps message history.
- Pinecone semantic memory uses the `customer-memory` namespace and filters every search by `thread_id`.
- Company policies are retrieved from the `company-policy` namespace and passed to the policy answer route as reference context.
- Redis is optional and caches only exact normalized policy FAQ answers (not order-specific or personal-memory responses). The key includes the cache version and configured chat model. Redis timeouts or errors fail open to the normal retrieval/model path.

## Safety and human review

Deterministic input checks and optional NeMo Guardrails run before the graph. The workflow avoids fabricating unknown order records, does not allow a new message on a thread with a pending approval, and only updates the demo order after the approval node resumes. Delivered orders require a separate return review; the demo does not perform refunds through a real payment provider.

## Observability

When `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` is configured, graph and model runs are sent to LangSmith under `LANGSMITH_PROJECT`. The API also logs request IDs, status, duration, and workflow events without logging API key values. Per-thread agent events are available from `/api/events/{thread_id}`.

## Docker

Build and run locally after configuring environment values:

```bash
docker build -t swarmdesk:local .
docker run --rm -p 8000:8000 --env-file .env swarmdesk:local
```

The image uses Python 3.12 slim, runs as a non-root user, includes the app/data/rails directories, and keeps the Hugging Face cache under `/home/swarmdesk/.cache/huggingface`.

## AWS deployment

The live deployment flow is:

```text
Push to main -> GitHub Actions syntax check -> Docker build -> push to ECR
             -> EC2 self-hosted runner pulls commit-tagged image
             -> replace container -> poll /api/ready -> keep or roll back
```

The workflow is `.github/workflows/cicd.yaml`; it deploys the `swarmdesk` ECR image to an Ubuntu EC2 host using a GitHub self-hosted runner. The EC2 host needs Docker and AWS CLI installed, and the runner service must be online. The security group should expose SSH only to the maintainer IP. Keep port 8000 restricted to your IP while the app has no authentication. The GitHub Actions workflow ignores README-only pushes, so documentation updates do not cause a deployment; pushes that also change application or deployment files still run the pipeline.

See [the AWS deployment runbook](docs/SwarmDesk_AWS_Deployment_Runbook.docx) for the step-by-step setup and recovery notes.

## Security notes

This project currently has no user authentication or reviewer authorization. Do not expose the API broadly as a public customer service. Before opening it to the internet, add HTTPS, authentication/authorization, rate limiting, and protection for order, history, memory, events, and refund endpoints. The current orders and policies are synthetic; do not put real customer data in the demo. Rotate any credential that may have been shared outside the secret manager.

