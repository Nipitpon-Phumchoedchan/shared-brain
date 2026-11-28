# Shared Brain
**A research prototype for persistent context across coding assistants**

Shared Brain gives Claude Code, Codex, and other Model Context Protocol (MCP) clients access to the same local memory store. It preserves project decisions, lessons, and their supporting evidence so a new assistant session can resume work with the relevant context.

## Research question

Can a decision recorded by one coding assistant be recovered and used correctly by another in a fresh session, without carrying over the original conversation?

A handoff counts as successful when a separately started reader recovers the same memory ID, project and decision text. The application check asks whether the second assistant can turn that decision into a QA checklist while preserving the retry limit and exact user-facing message.

## Case study · Paper Kite

Paper Kite is a fictional app. The test started with an isolated SQLite database and disabled embeddings to exercise keyword retrieval. Claude Code received this QA decision and stored it through the MCP server.

> Paper Kite QA: retries stop after 3 attempts; after the third failure, show the message Try again later.

Codex started a separate session with the project name and search query. No prior conversation or decision text was included in its prompt.

| Check | Evidence |
| --- | --- |
| Write | [Claude Code] called `memory_remember` and received ID 1 in `project:paper-kite`. |
| Retrieve | [Codex] called `memory_recall` and received the same ID, scope and decision text. |
| Apply | The Codex checklist allowed the next attempt after failures one and two, then stopped retries and checked for the exact message on failure three. |
| Controls | The scripted replay found no match on a fresh database or with an unrelated project filter. The stored record retained the writer identity. |

[Claude Code]: https://code.claude.com/
[Codex]: https://openai.com/codex/

## Architecture

    Claude Code                    Codex
         |                           |
    remember / update          recall / context
         |                           |
         +------- MCP over stdio ----+
                        |
                 Shared Brain
            SQLite WAL + FTS5 index
            optional FastEmbed vectors
                        |
           local web UI + knowledge graph

| Component | Implementation |
| --- | --- |
| Storage | SQLite in WAL mode, with typed and project-scoped memory records, version history and graph relationships. |
| Retrieval | FTS5 keyword search and optional multilingual FastEmbed vectors. Hybrid mode combines rankings and uses project, recency and importance signals. |
| Evidence | An optional local Ollama model such as Qwen3 4B drafts digest proposals. The evidence guard checks project attribution and verifies supporting quotations before saving. |
| Inspection | A loopback web UI exposes memory and history views, with a 2D graph and optional local 3D assets. |

## Reproduce the handoff

Create a Python 3.10–3.13 environment. The replay uses two independent MCP sessions and a control session with a temporary database. It does not require model credentials, Ollama or an embedding model.

    py -3.12 -m venv venv
    .\venv\Scripts\python.exe -m pip install "mcp>=1.2,<2" "fastembed>=0.4" "numpy>=1.24" pypdfium2
    .\venv\Scripts\python.exe experiments\synthetic_handoff.py
    .\venv\Scripts\python.exe -m unittest discover -s tests

The replay checks the protocol and stored records using scripted clients. The assistant-generated checklist is evidence from the separate recorded demo.

## Limitations

- The result covers one deliberately simple handoff. It does not estimate reliability across agents, languages or projects.
- The demo uses keyword retrieval with embeddings disabled. It does not benchmark hybrid search, latency or digest accuracy.
- Project filters help scope retrieval. They do not provide tenant isolation or access control. Use a separate data directory for demo recordings.

## Run the prototype

Choose a new data directory for a clean start.

    $env:BRAIN_HOME = Join-Path $env:LOCALAPPDATA 'SharedBrainData'
    .\venv\Scripts\python.exe brain.py ui

Register a stdio MCP server with your client's configuration. Use the absolute path to the environment's Python executable as the command and the absolute path to brain.py as its argument. Point both clients to the same BRAIN_HOME.

Use projects.example.json as the schema for an optional projects.local.json in the data directory. To enable local digesting, run Ollama and set BRAIN_LLM=ollama:qwen3:4b in that directory's config.env. The 3D graph uses compatible local copies of three.min.js, three-spritetext.min.js and 3d-force-graph.min.js in the data directory's static folder.

## Prepare a clean source export

Run publish-private.cmd with a new destination path and a local publish-blocklist.txt. Use one literal per line, or prefix a regex with re:. The exporter reads a reviewed allowlist from HEAD and creates a separate Git history for distribution.
