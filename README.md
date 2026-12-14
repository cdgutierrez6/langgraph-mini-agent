# langgraph-mini-agent — LangGraph agent with human approval, durable checkpoints and traces

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.x-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![Claude API](https://img.shields.io/badge/Claude_API-CC785C?style=flat-square&logo=anthropic&logoColor=white)
![OpenTelemetry](https://img.shields.io/badge/OpenTelemetry-traces-425CC7?style=flat-square&logo=opentelemetry&logoColor=white)
![Tests](https://img.shields.io/badge/tests-85_passing-2EA44F?style=flat-square&logo=pytest&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)

> **A small agent built to show the parts that matter in production** — an LLM↔tools loop in LangGraph where write actions wait for a human, a paused run survives a restart, and every step is traced with OpenTelemetry.

---

<details open>
<summary><h2>🇺🇸 English</h2></summary>

### Architecture

```mermaid
flowchart LR
    START([START]) --> AGENT["agent<br/>LLM call, step count"]
    AGENT -->|no tool calls| END([END])
    AGENT -->|read-only calls| TOOLS["tools<br/>validated args; errors go back to the model"]
    AGENT -->|a write call| APPROVAL["approval<br/>interrupt(): a human decides"]
    AGENT -->|budget spent| BUDGET["budget<br/>answers every pending tool call"]
    APPROVAL --> TOOLS
    TOOLS --> AGENT
    BUDGET --> END
    CP[("SQLite checkpointer<br/>one thread_id per conversation")] -.-> AGENT
    OTEL["OpenTelemetry callback handler<br/>agent.run > node > chat / execute_tool"] -.-> AGENT
```

The demo domain is fleet-telemetry triage: two read-only tools and one write tool (`open_incident_ticket`). The data is simulated on purpose; the project is about the agent architecture.

---

### Features

- **Human-in-the-loop gate** — a write tool pauses the graph with `interrupt()`; nothing runs before the decision, and only a literal `{"approved": true}` approves (anything else fails closed).
- **Durable execution** — a SQLite checkpointer per `thread_id`: a run paused for approval resumes from a different process (the CLI demonstrates it).
- **Idempotent side effects** — ticket ids are a hash of their content, so a node that re-runs after a crash or a resume cannot create a duplicate (at-least-once delivery, like a Kafka consumer).
- **Step budget per user turn** — stops runaway loops without another model call, and answers every pending tool call so the thread stays valid for the next turn.
- **OpenTelemetry traces** — one span per run, graph node, model call and tool call, with GenAI attributes and token usage. Prompts and arguments are **not** copied into spans unless you opt in. Console tree by default, OTLP when `OTEL_EXPORTER_OTLP_ENDPOINT` is set, LangSmith through its env vars (no code).
- **Mini eval harness** — a golden JSONL graded on the tool trajectory and on whether the approval gate fired.
- **Offline-first tests** — a deterministic scripted model drives the graph through exact tool-call sequences: 85 tests, 98% coverage, no network, no API key.

---

### Quick Start

```bash
git clone https://github.com/cdgutierrez6/langgraph-mini-agent.git
cd langgraph-mini-agent
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                                  # offline: no API key needed

# Offline demo (scripted model). In a terminal it asks "Approve? [y/N]"; Ctrl-D leaves it paused.
mini-agent ask --demo --scenario ticket
# ...and a different process picks the paused run up from the SQLite checkpoint:
mini-agent resume --demo --scenario ticket --approve
```

With a live model:

```bash
export ANTHROPIC_API_KEY=...                  # live runs only
export ANTHROPIC_MODEL=<a Claude model id>    # deliberately no default: ids get retired
mini-agent ask "VH-102 stopped reporting; investigate and open a ticket if it is critical" --thread live-1
mini-agent eval                               # scores the live model on evals/golden.jsonl
```

Traces: the CLI prints a tree after each run. To ship them to a collector: `pip install -e ".[otlp]"` and set `OTEL_EXPORTER_OTLP_ENDPOINT`. For LangSmith set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY`.

---

### Project Structure

```
langgraph-mini-agent/
├── src/mini_agent/
│   ├── graph.py          # the StateGraph: agent / approval / tools / budget
│   ├── runner.py         # one call per user turn, one per human decision
│   ├── tools.py          # fleet tools, ticket store (idempotent), schemas
│   ├── tracing.py        # OpenTelemetry callback handler + trace tree
│   ├── evals.py          # golden-set harness and graders
│   ├── scripted_model.py # deterministic model for the demo and tests
│   ├── scenarios.py      # offline demo scripts
│   ├── model.py          # the live Claude model (lazy import)
│   ├── config.py         # settings from the environment
│   └── cli.py            # mini-agent ask | resume | eval
├── evals/golden.jsonl    # golden prompts for `mini-agent eval`
├── tests/                # 85 offline tests
└── .github/workflows/ci.yml
```

---

### Environment Variables

| Variable | Description | Required |
|---|---|---|
| `ANTHROPIC_API_KEY` | Claude API key | Live runs only |
| `ANTHROPIC_MODEL` | Claude model id (never hardcoded) | Live runs only |
| `MINI_AGENT_DB` | SQLite checkpoint file (default `.mini_agent/checkpoints.sqlite`) | No |
| `MINI_AGENT_MAX_STEPS` | Model calls per user turn (default 6) | No |
| `MINI_AGENT_TRACE_CONTENT` | Copy prompts and tool arguments into spans (default off) | No |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Ship spans to an OTLP/HTTP collector (needs the `otlp` extra) | No |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY` | LangSmith tracing, read by LangChain | No |

---

### Status

| Area | State |
|---|---|
| Graph, approval gate, durability, step budget, tracing, eval harness | Verified: 85 offline tests plus a CLI run across two separate processes |
| Live Claude calls | **Not exercised yet.** Needs `ANTHROPIC_API_KEY`; `mini-agent eval` is the check |
| LangSmith / OTLP backends | Wiring only; not verified against a live backend |
| Tickets | In memory. The conversation state is durable; the ticket store stands in for a database |

---

### Tech Stack

- **LangGraph 1.x** — stateful graph, `interrupt()` / `Command(resume=...)`, SQLite checkpointer.
- **LangChain Core + langchain-anthropic** — messages, tools, the Claude chat model.
- **OpenTelemetry SDK** — spans, GenAI semantic attributes, OTLP export.
- **Pydantic** — tool argument schemas (validated before a tool runs).
- **pytest, ruff, GitHub Actions** — tests, lint, CI.

---

### Author

**Cristian Daniel Gutiérrez S.** — Solutions Architect | Full-Stack Engineer

[LinkedIn](https://www.linkedin.com/in/cristian-daniel-guti%C3%A9rrez-segura) · [Portfolio](https://portafolio-frontend-wheat.vercel.app) · [cdgutierrez6@gmail.com](mailto:cdgutierrez6@gmail.com)

</details>

---

<details>
<summary><h2>🇨🇴 Español</h2></summary>

### Arquitectura

```mermaid
flowchart LR
    START([INICIO]) --> AGENT["agent<br/>llamada al LLM, cuenta pasos"]
    AGENT -->|sin llamadas a herramientas| END([FIN])
    AGENT -->|llamadas de solo lectura| TOOLS["tools<br/>argumentos validados; los errores vuelven al modelo"]
    AGENT -->|una llamada de escritura| APPROVAL["approval<br/>interrupt(): decide un humano"]
    AGENT -->|presupuesto agotado| BUDGET["budget<br/>responde cada llamada pendiente"]
    APPROVAL --> TOOLS
    TOOLS --> AGENT
    BUDGET --> END
    CP[("Checkpointer SQLite<br/>un thread_id por conversación")] -.-> AGENT
    OTEL["Handler de OpenTelemetry<br/>agent.run > nodo > chat / execute_tool"] -.-> AGENT
```

El dominio de la demo es el triage de telemetría de flota: dos herramientas de lectura y una de escritura (`open_incident_ticket`). Los datos son simulados a propósito; el proyecto trata de la arquitectura del agente.

---

### Características

- **Compuerta con humano en el bucle** — una herramienta de escritura pausa el grafo con `interrupt()`; nada se ejecuta antes de la decisión, y solo un `{"approved": true}` literal aprueba (cualquier otra cosa falla cerrado).
- **Ejecución durable** — un checkpointer SQLite por `thread_id`: una ejecución pausada por aprobación se reanuda desde otro proceso (el CLI lo demuestra).
- **Efectos secundarios idempotentes** — el id del ticket es un hash de su contenido, así que un nodo que se reejecuta tras un fallo o una reanudación no puede crear un duplicado (entrega at-least-once, como un consumidor de Kafka).
- **Presupuesto de pasos por turno** — corta bucles desbocados sin otra llamada al modelo y responde cada llamada pendiente para que el hilo siga siendo válido en el siguiente turno.
- **Trazas OpenTelemetry** — un span por ejecución, nodo del grafo, llamada al modelo y a herramienta, con atributos GenAI y uso de tokens. Los prompts y argumentos **no** se copian a los spans salvo que lo actives. Árbol por consola por defecto, OTLP si defines `OTEL_EXPORTER_OTLP_ENDPOINT`, LangSmith con sus variables de entorno (sin código).
- **Mini arnés de evaluación** — un JSONL dorado calificado por la trayectoria de herramientas y por si se activó la compuerta de aprobación.
- **Pruebas sin conexión** — un modelo guionado determinista recorre el grafo por secuencias exactas de llamadas: 85 pruebas, 98 % de cobertura, sin red ni API key.

---

### Inicio Rápido

```bash
git clone https://github.com/cdgutierrez6/langgraph-mini-agent.git
cd langgraph-mini-agent
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                                  # sin conexión: no necesita API key

# Demo sin conexión (modelo guionado). En una terminal pregunta "Approve? [y/N]"; Ctrl-D la deja pausada.
mini-agent ask --demo --scenario ticket
# ...y otro proceso retoma la ejecución pausada desde el checkpoint SQLite:
mini-agent resume --demo --scenario ticket --approve
```

Con un modelo real:

```bash
export ANTHROPIC_API_KEY=...                  # solo para ejecuciones reales
export ANTHROPIC_MODEL=<un id de modelo Claude>   # sin valor por defecto a propósito: los ids se retiran
mini-agent ask "VH-102 dejó de reportar; investiga y abre un ticket si es crítico" --thread live-1
mini-agent eval                               # califica al modelo real con evals/golden.jsonl
```

Trazas: el CLI imprime un árbol tras cada ejecución. Para enviarlas a un colector: `pip install -e ".[otlp]"` y define `OTEL_EXPORTER_OTLP_ENDPOINT`. Para LangSmith define `LANGSMITH_TRACING=true` y `LANGSMITH_API_KEY`.

---

### Estructura del Proyecto

```
langgraph-mini-agent/
├── src/mini_agent/
│   ├── graph.py          # el StateGraph: agent / approval / tools / budget
│   ├── runner.py         # una llamada por turno de usuario, una por decisión humana
│   ├── tools.py          # herramientas de flota, ticket store (idempotente), esquemas
│   ├── tracing.py        # handler de OpenTelemetry + árbol de trazas
│   ├── evals.py          # arnés del set dorado y calificadores
│   ├── scripted_model.py # modelo determinista para la demo y las pruebas
│   ├── scenarios.py      # guiones de la demo sin conexión
│   ├── model.py          # el modelo Claude real (import perezoso)
│   ├── config.py         # configuración desde el entorno
│   └── cli.py            # mini-agent ask | resume | eval
├── evals/golden.jsonl    # prompts dorados para `mini-agent eval`
├── tests/                # 85 pruebas sin conexión
└── .github/workflows/ci.yml
```

---

### Variables de Entorno

| Variable | Descripción | Requerida |
|---|---|---|
| `ANTHROPIC_API_KEY` | API key de Claude | Solo ejecuciones reales |
| `ANTHROPIC_MODEL` | Id del modelo Claude (nunca fijo en el código) | Solo ejecuciones reales |
| `MINI_AGENT_DB` | Archivo SQLite de checkpoints (por defecto `.mini_agent/checkpoints.sqlite`) | No |
| `MINI_AGENT_MAX_STEPS` | Llamadas al modelo por turno de usuario (por defecto 6) | No |
| `MINI_AGENT_TRACE_CONTENT` | Copiar prompts y argumentos a los spans (por defecto apagado) | No |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Enviar spans a un colector OTLP/HTTP (requiere el extra `otlp`) | No |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY` | Trazas en LangSmith, las lee LangChain | No |

---

### Estado

| Área | Estado |
|---|---|
| Grafo, compuerta de aprobación, durabilidad, presupuesto de pasos, trazas, arnés de evaluación | Verificado: 85 pruebas sin conexión y una ejecución del CLI entre dos procesos distintos |
| Llamadas reales a Claude | **Aún sin ejercitar.** Necesita `ANTHROPIC_API_KEY`; `mini-agent eval` es la comprobación |
| Backends LangSmith / OTLP | Solo el cableado; no verificado contra un backend real |
| Tickets | En memoria. El estado de la conversación es durable; el almacén de tickets hace de base de datos simulada |

---

### Tecnologías

- **LangGraph 1.x** — grafo con estado, `interrupt()` / `Command(resume=...)`, checkpointer SQLite.
- **LangChain Core + langchain-anthropic** — mensajes, herramientas, el modelo de chat de Claude.
- **OpenTelemetry SDK** — spans, atributos semánticos GenAI, exportación OTLP.
- **Pydantic** — esquemas de argumentos (se validan antes de ejecutar la herramienta).
- **pytest, ruff, GitHub Actions** — pruebas, lint, CI.

---

### Autor

**Cristian Daniel Gutiérrez S.** — Arquitecto de Soluciones | Ingeniero Full-Stack

[LinkedIn](https://www.linkedin.com/in/cristian-daniel-guti%C3%A9rrez-segura) · [Portafolio](https://portafolio-frontend-wheat.vercel.app) · [cdgutierrez6@gmail.com](mailto:cdgutierrez6@gmail.com)

</details>

---

## Support

If this production reference helped you build durable LangGraph agents with human-in-the-loop approval and OpenTelemetry traces, consider starring the repo or supporting its maintenance:

- **GitHub Sponsors:** [Sponsor `@cdgutierrez6`](https://github.com/sponsors/cdgutierrez6)

---

## License

MIT — see [LICENSE](LICENSE).
