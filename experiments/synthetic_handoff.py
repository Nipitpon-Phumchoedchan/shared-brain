"""Replay the synthetic handoff through the actual MCP server over stdio."""

import asyncio
import json
import re
import sqlite3
import sys
from contextlib import asynccontextmanager, closing
from pathlib import Path
from tempfile import TemporaryDirectory

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "paper-kite"
QUERY = "Paper Kite QA retries"
DECISION = (
    "Paper Kite QA: retries stop after 3 attempts; "
    "after the third failure, show the message Try again later."
)
MISS = "No matching memories or conversations."
SERVER = "import brain; brain.EMB.start(); brain.build_server().run(transport='stdio')"


@asynccontextmanager
async def connect(data, role):
    params = StdioServerParameters(
        command=sys.executable,
        args=["-c", SERVER],
        cwd=str(ROOT),
        env={
            "BRAIN_HOME": str(data),
            "BRAIN_DB": str(data / "brain.db"),
            "BRAIN_AGENT": role,
            "BRAIN_DISABLE_EMBED": "1",
            "BRAIN_NO_SERVICE": "1",
            "BRAIN_ECONOMY": "1",
        },
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


async def call(session, tool, **arguments):
    result = await session.call_tool(tool, arguments)
    if result.isError:
        raise RuntimeError(f"{tool}: {result.content!r}")
    return next(item.text for item in result.content if item.type == "text")


async def recall(session, project):
    return await call(session, "memory_recall", query=QUERY, project=project, k=3, types=["decision"])


async def run(data):
    async with connect(data, "control") as control:
        assert await recall(control, PROJECT) == MISS, "Fresh database returned a match"
    async with connect(data, "writer") as writer:
        stored = json.loads(await call(writer, "memory_remember", content=DECISION, type="decision",
                                 project=PROJECT, importance=4))
        assert stored["ok"] and stored["scope"] == f"project:{PROJECT}", stored
    async with connect(data, "reader") as reader:
        recalled = await recall(reader, PROJECT)
        assert re.search(rf"^#{stored['id']} \[decision\|{PROJECT}\|[^]]+\] {re.escape(DECISION)}$",
                         recalled, re.MULTILINE), recalled
        assert await recall(reader, "demo-orchard") == MISS, "Wrong-project query returned a match"
    with closing(sqlite3.connect(data / "brain.db")) as con:
        recorded = con.execute("SELECT type, scope, source, content FROM memories WHERE id=?",
                               (stored["id"],)).fetchone()
    assert recorded == ("decision", f"project:{PROJECT}", "writer", DECISION), recorded
    print("PASS  Fresh database returned no match")
    print(f"PASS  Separate writer and reader preserved decision #{stored['id']} exactly")
    print("PASS  Wrong-project query returned no match")
    print("PASS  SQLite record retained project scope and writer provenance")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="shared-brain-handoff-") as data:
        asyncio.run(asyncio.wait_for(run(Path(data)), timeout=45))
