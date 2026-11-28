# Shared Brain

Shared Brain gives Claude Code, Codex, and other MCP clients a shared memory on the same computer. It stores project-scoped memories, lessons, and archived conversations locally and provides an MCP server and a browser UI.

## Architecture

- **Storage and retrieval.** SQLite in WAL mode stores memories and conversation turns. FTS5 keyword search and multilingual FastEmbed vectors are combined and ranked. The embedding model is configurable, including multilingual E5 on machines with sufficient memory.
- **Local digest.** An optional Ollama model such as Qwen3 4B drafts summaries and proposes new memories from archived text. The evidence guard checks project attribution and source quotations before saving. The resolver searches nearby turns and curated memories when evidence is incomplete.
- **Browser UI.** The service binds to loopback and includes memory views and a 2D graph. The 3D graph appears when the compatible Three.js, three-spritetext and 3d-force-graph browser bundles are present in the local data directory. The application does not fetch those assets from a CDN.

## Run locally on Windows

Create an environment with Python 3.10–3.13 and set a fresh data directory for the first run. Choose a different folder if you already use the example directory.

    py -3.12 -m venv venv
    .\venv\Scripts\python.exe -m pip install "mcp>=1.2,<2" "fastembed>=0.4" "numpy>=1.24" pypdfium2
    $env:BRAIN_HOME = Join-Path $env:LOCALAPPDATA 'SharedBrainData'
    .\venv\Scripts\python.exe brain.py ui

Open the loopback address printed by the application. The first embedding request may download model assets.

To connect an MCP client, configure a stdio server named "shared-brain". Point its command to the absolute path to the environment's Python executable and pass the absolute path to "brain.py" as its only argument. Set "BRAIN_HOME" in the client configuration to the same local data directory. Start Ollama and set "BRAIN_LLM=ollama:qwen3:4b" in that directory's "config.env" to enable local digesting.

For project-specific attribution, use "projects.example.json" as a schema and save your settings as "projects.local.json" inside the data directory. The examples are fictional. Without the local file, the guard still recognizes Shared Brain and can learn project markers from local memory scopes.

For the optional 3D graph, place compatible browser bundles named "three.min.js", "three-spritetext.min.js", and "3d-force-graph.min.js" under the data directory's "static" folder.

## Tests

    .\venv\Scripts\python.exe -m unittest discover -s tests

## Prepare a clean Git repository

Run "publish-private.cmd PATH" on a committed source tree, with a local "publish-blocklist.txt" alongside the script. Use one literal per line or prefix a regular expression with "re:". The destination must be a new directory. The publisher checks a fixed list of source files from HEAD and creates a separate repository with a single initial commit. It does not configure a remote or upload files. Use an empty private repository under the intended GitHub account when pushing the export.
