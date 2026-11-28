# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#   "mcp>=1.2.0,<2",
#   "fastembed>=0.4.0",
#   "numpy>=1.24",
# ]
# ///
"""
Shared Brain - one long-term memory for Claude Code + Codex (and any MCP client).

Storage : SQLite (WAL) -> safe when both agents read/write at the same time
Search  : hybrid = semantic vectors (multilingual, Thai OK) + FTS5 trigram keywords,
          fused with Reciprocal Rank Fusion, re-ranked by importance, recency,
          project scope and usage.
Memory  : typed memories, global or per-project scope, de-duplication,
          versioned updates (old versions kept), soft delete, knowledge graph.

Run modes
  python brain.py                     -> MCP server over stdio
  python brain.py context [--cwd DIR] -> briefing text (used by SessionStart hooks)
  python brain.py search "query" [--project NAME]
  python brain.py ui [--port 8765]  -> local web viewer
  python brain.py stats | export FILE.md | backup | warmup | reindex
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

# ----------------------------------------------------------------- config
HOME = Path(os.environ.get("BRAIN_HOME", Path.home() / ".ai-brain"))
_cfg = HOME / "config.env"   # written by install.ps1; overrides env vars from agent configs
if _cfg.exists():
    for _line in _cfg.read_text(encoding="utf-8").splitlines():
        if "=" in _line and not _line.lstrip().startswith("#"):
            _k, _v = _line.split("=", 1)
            os.environ[_k.strip()] = _v.strip()   # config.env wins, so one edit switches every agent
from project_settings import PROJECTS

DB_PATH = Path(os.environ.get("BRAIN_DB", HOME / "brain.db"))
MODEL_NAME = os.environ.get(
    "BRAIN_EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
MODEL_DIR = Path(os.environ.get("BRAIN_MODEL_DIR", HOME / "models"))
AGENT = os.environ.get("BRAIN_AGENT", "unknown")
DISABLE_EMBED = os.environ.get("BRAIN_DISABLE_EMBED") == "1"

ECONOMY = os.environ.get("BRAIN_ECONOMY", "1") == "1"        # keep token cost for Claude/Codex minimal
FULL_TOOLS = os.environ.get("BRAIN_FULL_TOOLS", "0") == "1"   # expose every admin tool to the agents
TYPES = ("preference", "fact", "decision", "convention", "bug", "howto", "todo", "episode", "person", "note", "lesson")
DUP_THRESHOLD = 0.95      # cosine >= this  -> same memory, just refresh it
RELATED_THRESHOLD = 0.80  # cosine >= this  -> tell the agent a similar memory exists
HALF_LIFE_DAYS = 120.0

SECRET_PATTERNS = [
    r"sk-[A-Za-z0-9_\-]{20,}",            # OpenAI / Anthropic style keys
    r"sk-ant-[A-Za-z0-9_\-]{20,}",
    r"gh[pousr]_[A-Za-z0-9]{30,}",         # GitHub tokens
    r"AKIA[0-9A-Z]{16}",                   # AWS key id
    r"AIza[0-9A-Za-z_\-]{35}",             # Google API key
    r"xox[baprs]-[A-Za-z0-9\-]{10,}",      # Slack
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}",  # JWT
    r"(?i)(password|passwd|pwd|secret|api[_-]?key|token|รหัสผ่าน)\s*[:=]\s*\S{4,}",
]


def log(*a):
    if sys.stderr:
        try:
            print("[brain]", *a, file=sys.stderr, flush=True)
        except Exception:
            pass


def now() -> float:
    return time.time()


def iso(ts: float | None) -> str:
    return datetime.fromtimestamp(ts or 0, timezone.utc).astimezone().strftime("%Y-%m-%d")


# ----------------------------------------------------------------- project detection
def project_from_dir(path: str | os.PathLike | None) -> str | None:
    if not path:
        return None
    p = Path(path).resolve()
    try:
        out = subprocess.run(
            ["git", "-C", str(p), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=3,
        )
        if out.returncode == 0 and out.stdout.strip():
            p = Path(out.stdout.strip())
    except Exception:
        pass
    if p == Path.home().resolve() or p.parent == p:
        return None
    return norm_project(p.name)


def norm_project(name: str | None) -> str | None:
    if not name:
        return None
    name = name.strip()
    if name.lower().startswith("project:"):
        name = name[8:]
    name = re.sub(r"\s+", "-", name.strip().lower())
    return name or None


def scope_of(project: str | None) -> str:
    p = norm_project(project)
    return f"project:{p}" if p else "global"


# ----------------------------------------------------------------- embeddings
SERVICE_PORT = int(os.environ.get("BRAIN_PORT", "8765"))
SERVICE_URL = f"http://127.0.0.1:{SERVICE_PORT}"


def _is_e5() -> bool:
    return "e5" in MODEL_NAME.lower()


class Embedder:
    """Embedding engine. One process on the PC (the brain service, `brain.py ui --service`) holds the big
    model; every MCP server (Claude, Codex, Claude Code) asks it over localhost, so the model is loaded once.
    If the service is not running, the MCP server starts it; as a last resort it loads the model itself."""

    def __init__(self):
        self.model = None          # fastembed model, or "remote"
        self.error: str | None = None
        self.ready = threading.Event()
        self.dim = None
        self.lock = threading.Lock()
        self.serving = False       # True inside the service process

    def start(self, background=True, serve=False):
        self.serving = serve
        if DISABLE_EMBED:
            self.error = "disabled"
            self.ready.set()
            return
        if background:
            threading.Thread(target=self._load, daemon=True).start()
        else:
            self._load()

    # --- remote service -------------------------------------------------
    def _remote_ok(self) -> bool:
        try:
            import urllib.request
            with urllib.request.urlopen(SERVICE_URL + "/api/embed-info", timeout=2) as r:
                info = json.loads(r.read().decode())
            return info.get("model") == MODEL_NAME and info.get("ready")
        except Exception:
            return False

    def _spawn_service(self):
        try:
            exe = Path(sys.executable)
            pw = exe.with_name("pythonw.exe")
            cmd = [str(pw if pw.exists() else exe), str(Path(__file__).resolve()), "ui", "--service", "--no-browser"]
            kw = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "close_fds": True}
            if os.name == "nt":
                kw["creationflags"] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
            else:
                kw["start_new_session"] = True
            subprocess.Popen(cmd, **kw)
            log("started brain service")
        except Exception as e:
            log("could not start brain service", e)

    def _load(self):
        try:
            if not self.serving and os.environ.get("BRAIN_NO_SERVICE") != "1":
                if not self._remote_ok():
                    self._spawn_service()
                    for _ in range(90):            # first start may download the model
                        time.sleep(2)
                        if self._remote_ok():
                            break
                if self._remote_ok():
                    self.model = "remote"
                    log(f"using brain service embeddings ({MODEL_NAME})")
                    return
            from fastembed import TextEmbedding

            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            self.model = TextEmbedding(MODEL_NAME, cache_dir=str(MODEL_DIR))
            self.dim = len(next(iter(self.model.embed(["warmup"]))))
            log(f"embedding model ready: {MODEL_NAME} ({self.dim}d)")
        except Exception as e:  # keyword search still works
            self.model = None
            self.error = f"{type(e).__name__}: {e}"
            log("embedding model unavailable, keyword-only mode:", self.error)
        finally:
            self.ready.set()

    def available(self, wait: float = 20.0) -> bool:
        self.ready.wait(wait)
        return self.model is not None

    def _prep(self, texts, kind):
        if _is_e5():
            pre = "query: " if kind == "query" else "passage: "
            return [pre + t for t in texts]
        return list(texts)

    def embed(self, texts: list[str], kind: str = "passage"):
        import numpy as np

        if self.model == "remote":
            import urllib.request
            req = urllib.request.Request(SERVICE_URL + "/api/embed", method="POST",
                                         data=json.dumps({"texts": list(texts), "kind": kind}).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    vecs = np.array(json.loads(r.read().decode())["vectors"], dtype=np.float32)
            except Exception as e:
                log("brain service embed failed, loading model locally:", e)
                self.model = None
                os.environ["BRAIN_NO_SERVICE"] = "1"
                self.ready.clear(); self._load()
                return self.embed(texts, kind)
        else:
            with self.lock:
                vecs = np.array(list(self.model.embed(self._prep(texts, kind))), dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
        return vecs


EMB = Embedder()


# ----------------------------------------------------------------- database
SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
  id            INTEGER PRIMARY KEY AUTOINCREMENT,
  content       TEXT NOT NULL,
  type          TEXT NOT NULL DEFAULT 'fact',
  scope         TEXT NOT NULL DEFAULT 'global',
  tags          TEXT NOT NULL DEFAULT '',
  importance    INTEGER NOT NULL DEFAULT 3,
  source        TEXT NOT NULL DEFAULT 'unknown',
  created_at    REAL NOT NULL,
  updated_at    REAL NOT NULL,
  last_accessed REAL,
  access_count  INTEGER NOT NULL DEFAULT 0,
  status        TEXT NOT NULL DEFAULT 'active',   -- active | superseded | deleted
  superseded_by INTEGER,
  note          TEXT,
  hash          TEXT NOT NULL,
  embedding     BLOB,
  embed_model   TEXT
);
CREATE INDEX IF NOT EXISTS ix_mem_scope  ON memories(scope, status);
CREATE INDEX IF NOT EXISTS ix_mem_hash   ON memories(hash);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
  content, tags, content='memories', content_rowid='id', tokenize='trigram'
);
CREATE TRIGGER IF NOT EXISTS mem_ai AFTER INSERT ON memories BEGIN
  INSERT INTO memories_fts(rowid, content, tags) VALUES (new.id, new.content, new.tags);
END;
CREATE TRIGGER IF NOT EXISTS mem_ad AFTER DELETE ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, content, tags) VALUES('delete', old.id, old.content, old.tags);
END;
CREATE TRIGGER IF NOT EXISTS mem_au AFTER UPDATE OF content, tags ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, content, tags) VALUES('delete', old.id, old.content, old.tags);
  INSERT INTO memories_fts(rowid, content, tags) VALUES (new.id, new.content, new.tags);
END;

CREATE TABLE IF NOT EXISTS entities (
  name        TEXT PRIMARY KEY,
  type        TEXT NOT NULL DEFAULT 'thing',
  description TEXT NOT NULL DEFAULT '',
  created_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS relations (
  src TEXT NOT NULL, rel TEXT NOT NULL, dst TEXT NOT NULL,
  source TEXT, created_at REAL NOT NULL,
  PRIMARY KEY (src, rel, dst)
);
CREATE TABLE IF NOT EXISTS memory_entities (
  memory_id INTEGER NOT NULL, entity TEXT NOT NULL,
  PRIMARY KEY (memory_id, entity)
);
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
"""


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA busy_timeout=30000")
    con.execute("PRAGMA synchronous=NORMAL")
    con.executescript(SCHEMA)
    con.executescript(CONV_SCHEMA)
    migrate(con)
    return con


_DB: sqlite3.Connection | None = None
_DB_LOCK = threading.RLock()


def db() -> sqlite3.Connection:
    global _DB
    if _DB is None:
        _DB = connect()
    return _DB


def text_hash(s: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", " ", s.strip().lower()).encode()).hexdigest()


def to_blob(v) -> bytes:
    return v.astype("float32").tobytes()


def from_blob(b: bytes):
    import numpy as np

    return np.frombuffer(b, dtype=np.float32)


def _numbers(s: str) -> list[str]:
    return sorted(re.findall(r"\d+(?:\.\d+)?", s))


def contains_secret(s: str) -> bool:
    return any(re.search(p, s) for p in SECRET_PATTERNS)


# ----------------------------------------------------------------- core ops
def _embed_one(text: str, kind: str = "passage"):
    if EMB.available():
        return EMB.embed([text], kind)[0]
    return None


def _vector_candidates(qv, scopes: list[str] | None, limit=60):
    import numpy as np

    sql = "SELECT id, embedding FROM memories WHERE status='active' AND embedding IS NOT NULL AND embed_model=?"
    args: list = [MODEL_NAME]
    if scopes:
        sql += f" AND scope IN ({','.join('?' * len(scopes))})"
        args += scopes
    rows = db().execute(sql, args).fetchall()
    if not rows:
        return []
    ids = [r["id"] for r in rows]
    mat = np.stack([from_blob(r["embedding"]) for r in rows])
    sims = mat @ qv
    order = np.argsort(-sims)[:limit]
    return [(ids[i], float(sims[i])) for i in order]


def _fts_query(q: str) -> str | None:
    # trigram tokenizer: every term needs >= 3 chars; quote to escape syntax
    terms = []
    for t in re.split(r"[\s,;:!?()\"'\[\]{}]+", q):
        if len(t) < 3:
            continue
        terms.append(t)
        # Thai has no spaces: also match 4-character pieces so partial phrases still hit
        if len(t) > 6 and re.search(r"[\u0E00-\u0E7F]", t):
            terms += [t[i:i + 4] for i in range(0, len(t) - 3, 2)]
    if not terms:
        return None
    seen = list(dict.fromkeys(terms))[:24]
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in seen)


def _keyword_candidates(q: str, scopes: list[str] | None, limit=60):
    base_filter = "m.status='active'"
    args: list = []
    if scopes:
        base_filter += f" AND m.scope IN ({','.join('?' * len(scopes))})"
        args = list(scopes)
    out = []
    fq = _fts_query(q)
    if fq:
        try:
            rows = db().execute(
                f"""SELECT m.id, bm25(memories_fts) AS s FROM memories_fts
                    JOIN memories m ON m.id = memories_fts.rowid
                    WHERE memories_fts MATCH ? AND {base_filter}
                    ORDER BY s LIMIT ?""",
                [fq, *args, limit],
            ).fetchall()
            out = [(r["id"], -r["s"]) for r in rows]
        except sqlite3.OperationalError as e:
            log("fts error", e)
    if not out:  # short words (e.g. 2-letter Thai) -> LIKE fallback
        terms = [t for t in q.split() if t][:6] or [q]
        like = " OR ".join("m.content LIKE ? OR m.tags LIKE ?" for _ in terms)
        largs = [x for t in terms for x in (f"%{t}%", f"%{t}%")]
        rows = db().execute(
            f"SELECT m.id FROM memories m WHERE ({like}) AND {base_filter} LIMIT ?",
            [*largs, *args, limit],
        ).fetchall()
        out = [(r["id"], 1.0) for r in rows]
    return out


def _score_rows(fused: dict[int, float], project_scope: str | None, sims: dict[int, float]):
    if not fused:
        return []
    ids = list(fused)
    rows = db().execute(
        f"SELECT * FROM memories WHERE id IN ({','.join('?' * len(ids))})", ids
    ).fetchall()
    t = now()
    scored = []
    for r in rows:
        age_days = (t - r["updated_at"]) / 86400
        recency = 0.6 + 0.4 * (0.5 ** (age_days / HALF_LIFE_DAYS))
        imp = 1 + 0.15 * (r["importance"] - 3)
        scope_boost = 1.25 if project_scope and r["scope"] == project_scope else 1.0
        usage = 1 + min(r["access_count"], 20) * 0.01
        if r["type"] in ("preference", "convention"):
            recency = max(recency, 0.9)  # preferences don't fade
        score = fused[r["id"]] * recency * imp * scope_boost * usage
        scored.append((score, r))
    scored.sort(key=lambda x: -x[0])
    return scored


def recall(query: str, project: str | None = None, k: int = 8, types: list[str] | None = None,
           include_global: bool = True, all_projects: bool = False):
    pscope = scope_of(project) if project else None
    if all_projects or not pscope:
        # plain chats (no repo folder) see every project; project chats see their project + global
        scopes = None
    else:
        scopes = [s for s in {pscope, "global" if include_global else None} if s] or ["global"]
    with _DB_LOCK:
        lists = []
        sims: dict[int, float] = {}
        qv = _embed_one(query, "query")
        if qv is not None:
            vec = _vector_candidates(qv, scopes)
            sims = dict(vec)
            lists.append([i for i, s in vec if s > 0.25])
        lists.append([i for i, _ in _keyword_candidates(query, scopes)])
        fused: dict[int, float] = {}
        for lst in lists:
            for rank, mid in enumerate(lst):
                fused[mid] = fused.get(mid, 0) + 1.0 / (60 + rank)
        scored = _score_rows(fused, pscope, sims)
        if types:
            scored = [x for x in scored if x[1]["type"] in types]
        top = scored[:k]
        if top:
            db().execute(
                f"UPDATE memories SET access_count=access_count+1, last_accessed=? WHERE id IN ({','.join('?' * len(top))})",
                [now(), *[r["id"] for _, r in top]],
            )
            db().commit()
    return [
        {
            "id": r["id"], "type": r["type"], "scope": r["scope"], "content": r["content"],
            "tags": r["tags"], "importance": r["importance"], "source": r["source"],
            "updated": iso(r["updated_at"]),
            "similarity": round(sims.get(r["id"], 0.0), 3),
        }
        for _, r in top
    ]


def remember(content: str, type: str = "fact", project: str | None = None, importance: int = 3,
             tags: list[str] | str | None = None, entities: list[str] | None = None,
             source: str | None = None) -> dict:
    content = (content or "").strip()
    if not content:
        return {"ok": False, "error": "empty content"}
    if contains_secret(content):
        return {"ok": False, "error": "refused: content looks like a secret (key/password/token). Store a pointer instead, e.g. 'API key is in .env as OPENAI_API_KEY'."}
    type = type if type in TYPES else "fact"
    importance = max(1, min(5, int(importance or 3)))
    tags_s = ",".join(tags) if isinstance(tags, list) else (tags or "")
    scope = scope_of(project)
    h = text_hash(content)
    src = source or AGENT
    t = now()
    with _DB_LOCK:
        con = db()
        ex = con.execute("SELECT id FROM memories WHERE hash=? AND scope=? AND status='active'", (h, scope)).fetchone()
        if ex:
            con.execute("UPDATE memories SET updated_at=?, importance=MAX(importance,?) WHERE id=?", (t, importance, ex["id"]))
            con.commit()
            return {"ok": True, "id": ex["id"], "action": "already_known"}
        v = _embed_one(content)
        related = []
        if v is not None:
            cands = _vector_candidates(v, [scope], limit=5)
            top_old = con.execute("SELECT content FROM memories WHERE id=?", (cands[0][0],)).fetchone() if cands else None
            same_numbers = top_old is not None and _numbers(top_old["content"]) == _numbers(content)
            if cands and cands[0][1] >= DUP_THRESHOLD and same_numbers:
                mid = cands[0][0]
                con.execute("UPDATE memories SET updated_at=?, importance=MAX(importance,?) WHERE id=?", (t, importance, mid))
                con.commit()
                old = con.execute("SELECT content FROM memories WHERE id=?", (mid,)).fetchone()["content"]
                emit("refresh", mid, old)
                return {"ok": True, "id": mid, "action": "near_duplicate_refreshed", "existing": old,
                        "hint": "If the new wording adds information, call memory_update on this id."}
            related = [i for i, s in cands if s >= RELATED_THRESHOLD]
        cur = con.execute(
            """INSERT INTO memories(content,type,scope,tags,importance,source,created_at,updated_at,hash,embedding,embed_model,tier)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (content, type, scope, tags_s, importance, src, t, t, h,
             to_blob(v) if v is not None else None, MODEL_NAME if v is not None else None, tier_of(type)),
        )
        mid = cur.lastrowid
        for e in entities or []:
            _ensure_entity(e)
            con.execute("INSERT OR IGNORE INTO memory_entities VALUES (?,?)", (mid, e.strip()))
        con.commit()
        emit("new_" + type, mid, content)
        res = {"ok": True, "id": mid, "action": "stored", "scope": scope}
        if related:
            rows = con.execute(
                f"SELECT id, content FROM memories WHERE id IN ({','.join('?' * len(related))})", related
            ).fetchall()
            res["similar_existing"] = [{"id": r["id"], "content": r["content"]} for r in rows]
            res["hint"] = "Similar memories exist. If the new one replaces an old one, call memory_forget on the old id (or use memory_update next time)."
        return res


def update(memory_id: int, new_content: str, reason: str = "", importance: int | None = None) -> dict:
    with _DB_LOCK:
        con = db()
        old = con.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
        if not old:
            return {"ok": False, "error": f"memory {memory_id} not found"}
        if contains_secret(new_content):
            return {"ok": False, "error": "refused: looks like a secret"}
        v = _embed_one(new_content)
        t = now()
        cur = con.execute(
            """INSERT INTO memories(content,type,scope,tags,importance,source,created_at,updated_at,hash,embedding,embed_model,note)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (new_content.strip(), old["type"], old["scope"], old["tags"], importance or old["importance"], AGENT,
             old["created_at"], t, text_hash(new_content), to_blob(v) if v is not None else None,
             MODEL_NAME if v is not None else None, f"updated from #{memory_id}: {reason}".strip()),
        )
        nid = cur.lastrowid
        con.execute("UPDATE memories SET status='superseded', superseded_by=? WHERE id=?", (nid, memory_id))
        con.execute("INSERT OR IGNORE INTO memory_entities SELECT ?, entity FROM memory_entities WHERE memory_id=?", (nid, memory_id))
        con.commit()
    return {"ok": True, "old_id": memory_id, "new_id": nid}


def forget(memory_id: int, reason: str = "") -> dict:
    with _DB_LOCK:
        n = db().execute(
            "UPDATE memories SET status='deleted', note=?, updated_at=? WHERE id=? AND status='active'",
            (f"forgotten: {reason}", now(), memory_id),
        ).rowcount
        db().commit()
    if n:
        emit("forget", memory_id, reason)
    return {"ok": bool(n), "id": memory_id}


def _ensure_entity(name: str, type: str = "thing", description: str = ""):
    db().execute(
        "INSERT INTO entities(name,type,description,created_at) VALUES (?,?,?,?) "
        "ON CONFLICT(name) DO UPDATE SET type=CASE WHEN excluded.type!='thing' THEN excluded.type ELSE entities.type END, "
        "description=CASE WHEN excluded.description!='' THEN excluded.description ELSE entities.description END",
        (name.strip(), type, description, now()),
    )


def relate(src: str, rel: str, dst: str, src_type: str = "thing", dst_type: str = "thing") -> dict:
    with _DB_LOCK:
        _ensure_entity(src, src_type)
        _ensure_entity(dst, dst_type)
        db().execute("INSERT OR IGNORE INTO relations VALUES (?,?,?,?,?)", (src.strip(), rel.strip(), dst.strip(), AGENT, now()))
        db().commit()
    return {"ok": True, "relation": f"{src} -[{rel}]-> {dst}"}


def graph(entity: str, depth: int = 1) -> dict:
    seen, frontier, edges = {entity}, {entity}, []
    con = db()
    for _ in range(max(1, min(depth, 3))):
        nxt = set()
        for e in frontier:
            for r in con.execute("SELECT * FROM relations WHERE src=? OR dst=?", (e, e)):
                edges.append(f"{r['src']} -[{r['rel']}]-> {r['dst']}")
                for n in (r["src"], r["dst"]):
                    if n not in seen:
                        seen.add(n)
                        nxt.add(n)
        frontier = nxt
    ents = con.execute(
        f"SELECT * FROM entities WHERE name IN ({','.join('?' * len(seen))})", list(seen)
    ).fetchall()
    mems = con.execute(
        f"""SELECT m.id, m.content, m.type FROM memory_entities me JOIN memories m ON m.id=me.memory_id
            WHERE me.entity IN ({','.join('?' * len(seen))}) AND m.status='active' ORDER BY m.importance DESC LIMIT 30""",
        list(seen),
    ).fetchall()
    return {
        "entities": [{"name": e["name"], "type": e["type"], "description": e["description"]} for e in ents],
        "relations": sorted(set(edges)),
        "memories": [dict(m) for m in mems],
    }


def list_memories(project: str | None = None, type: str | None = None, limit: int = 50, all_scopes=False):
    sql, args = "SELECT * FROM memories WHERE status='active'", []
    if not all_scopes:
        sql += " AND scope=?"
        args.append(scope_of(project))
    if type:
        sql += " AND type=?"
        args.append(type)
    sql += " ORDER BY importance DESC, updated_at DESC LIMIT ?"
    args.append(limit)
    return [
        {"id": r["id"], "type": r["type"], "scope": r["scope"], "content": r["content"],
         "importance": r["importance"], "updated": iso(r["updated_at"]), "source": r["source"]}
        for r in db().execute(sql, args)
    ]


def context_lean(project: str | None, max_chars: int = 1800) -> str:
    """Small briefing (~500 tokens) so using the brain barely costs the agents anything."""
    con = db()
    out = ["# Shared Brain (lean briefing) - apply the lessons; use memory_recall for anything else"]
    def add(title, rows, n=150):
        if rows:
            out.append(f"## {title}")
            for r in rows:
                sc = "" if r["scope"] == "global" else f"{r['scope'][8:]}: "
                out.append(f"- #{r['id']} {sc}{r['content'][:n]}")
    with _DB_LOCK:
        add("Lessons", con.execute("SELECT * FROM memories WHERE status='active' AND type='lesson' "
                                   "ORDER BY COALESCE(confidence,0.5)*importance DESC LIMIT 5").fetchall(), 140)
        add("User & rules", con.execute("SELECT * FROM memories WHERE status='active' AND scope='global' AND type IN ('preference','convention') "
                                        "ORDER BY importance DESC, updated_at DESC LIMIT 5").fetchall(), 140)
        if project:
            sc = scope_of(project)
            add(f"Project {project}", con.execute("SELECT * FROM memories WHERE status='active' AND scope=? AND type IN ('fact','decision','howto','bug') "
                                                  "ORDER BY importance DESC, updated_at DESC LIMIT 6", (sc,)).fetchall(), 160)
            add("Open todos", con.execute("SELECT * FROM memories WHERE status='active' AND scope=? AND type='todo' ORDER BY importance DESC LIMIT 4", (sc,)).fetchall(), 140)
        else:
            add("Open todos", con.execute("SELECT * FROM memories WHERE status='active' AND type IN ('todo','bug') ORDER BY importance DESC, updated_at DESC LIMIT 5").fetchall(), 130)
        add("Working notes", con.execute("SELECT * FROM memories WHERE status='active' AND type='note' ORDER BY updated_at DESC LIMIT 3").fetchall(), 160)
    rec = recent_conversations(days=3, limit=3)
    if rec:
        out.append("## Recent chats")
        out += [f"- {r['date'][5:]} [{r['agent']}] {r['title'][:60]}" + (f" — {r['summary'][:110]}" if r.get("summary") else "") for r in rec]
    text = "\n".join(out)
    return text[:max_chars]


def context_briefing(project: str | None, max_chars: int = 6000) -> str:
    if ECONOMY:
        return context_lean(project)
    con = db()
    out = ["# Shared Brain - memory briefing",
           f"_project: {project or '(none - showing all projects)'} | read by: {AGENT}_", ""]

    def section(title, rows):
        if rows:
            out.append(f"## {title}")
            for r in rows:
                sc = "" if r["scope"] == "global" else f"{r['scope'][8:]}|"
                out.append(f"- [#{r['id']}|{sc}{r['type']}|{iso(r['updated_at'])}] {r['content']}")
            out.append("")

    pend = pending_digests(50)
    if pend:
        out.append(f"## THINK: {len(pend)} conversation(s) not yet digested into knowledge")
        if llm_model():
            out.append(f"_The local brain model ({llm_model()}) digests these automatically in the background. "
                       "You may still digest one yourself with memory_reflect -> memory_digest if it matters for the current task._")
        else:
            out.append("_When the user's request is not urgent (or at the end of your task) call memory_reflect, "
                       "read it, then memory_digest. Repeat for a few. This is how the brain learns._")
        out += [f"- {p['last']} [{p['agent']}] {p['title']} ({p['undigested']} new turns)" for p in pend[:5]]
        out.append("")
    lessons = con.execute("SELECT * FROM memories WHERE status='active' AND type='lesson' "
                          "ORDER BY COALESCE(confidence,0.5)*importance DESC, updated_at DESC LIMIT 12").fetchall()
    if lessons:
        out.append("## LEARNED - lessons to apply (สิ่งที่เรียนรู้)")
        for r in lessons:
            sc = "" if r["scope"] == "global" else f"{r['scope'][8:]}|"
            out.append(f"- [#{r['id']}|{sc}conf {(r['confidence'] or 0.5):.2f} x{r['reinforced'] + 1}] {r['content']}")
        out.append("")
    cands = con.execute("SELECT * FROM memories WHERE status='candidate' ORDER BY created_at DESC LIMIT 5").fetchall()
    if cands:
        out.append("## Lesson candidates to review (auto-detected user corrections)")
        out.append("_If it is a real lesson: memory_learn(lesson=<rewritten rule>, confirm_id=<id>). If not: memory_forget(id)._")
        out += [f"- [#{r['id']}] {r['content'][:300]}" for r in cands]
        out.append("")
    notes = con.execute("SELECT * FROM memories WHERE status='active' AND type='note' AND (? IS NULL OR scope IN (?, 'global')) "
                        "ORDER BY updated_at DESC LIMIT 10", (project, scope_of(project))).fetchall()
    if notes:
        out.append("## SHORT-TERM working notes (ความจำระยะสั้น, expire automatically)")
        for r in notes:
            sc = "" if r["scope"] == "global" else f"{r['scope'][8:]}|"
            exp = datetime.fromtimestamp(r["expires_at"]).strftime("%m-%d %H:%M") if r["expires_at"] else "-"
            out.append(f"- [#{r['id']}|{sc}until {exp}] {r['content']}")
        out.append("")
    out.append("## LONG-TERM memory (ความจำระยะยาว)")
    section("About the user & global preferences", con.execute(
        "SELECT * FROM memories WHERE status='active' AND scope='global' AND type IN ('preference','convention','person') "
        "ORDER BY importance DESC, updated_at DESC LIMIT 15").fetchall())
    if project:
        sc = scope_of(project)
        section(f"Project `{project}` - key knowledge", con.execute(
            "SELECT * FROM memories WHERE status='active' AND scope=? AND type NOT IN ('episode','todo','note','lesson') "
            "ORDER BY importance DESC, updated_at DESC LIMIT 20", (sc,)).fetchall())
        section(f"Project `{project}` - open todos", con.execute(
            "SELECT * FROM memories WHERE status='active' AND scope=? AND type='todo' ORDER BY importance DESC LIMIT 8", (sc,)).fetchall())
        section(f"Project `{project}` - recent sessions", con.execute(
            "SELECT * FROM memories WHERE status='active' AND scope=? AND type='episode' ORDER BY updated_at DESC LIMIT 5", (sc,)).fetchall())
        rels = con.execute("SELECT * FROM relations WHERE src=? OR dst=? LIMIT 20", (f"project:{norm_project(project)}",) * 2).fetchall()
        if rels:
            out.append("## Related entities")
            out += [f"- {r['src']} -[{r['rel']}]-> {r['dst']}" for r in rels]
            out.append("")
    if not project:
        section("Open todos (all projects)", con.execute(
            "SELECT * FROM memories WHERE status='active' AND type='todo' ORDER BY importance DESC, updated_at DESC LIMIT 10").fetchall())
        section("Most important project knowledge", con.execute(
            "SELECT * FROM memories WHERE status='active' AND scope LIKE 'project:%' AND type NOT IN ('todo','episode','note','lesson') "
            "AND importance >= 4 ORDER BY importance DESC, updated_at DESC LIMIT 12").fetchall())
    recent = recent_conversations(days=3, limit=8)
    if recent:
        out.append(f"## SHORT-TERM - recent conversations (all agents, last {SHORT_TERM_HOURS}h window shown as 3 days)")
        for r in recent:
            dg = con.execute("SELECT summary FROM digests WHERE agent=? AND session_id=?", (r["agent"], r["session_id"])).fetchone()
            out.append(f"- {r['date']} [{r['agent']}] {r['title']} ({r['turns']} turns, id {r['session_id']})"
                       + (f"\n  summary: {dg['summary'][:400]}" if dg and dg["summary"] else ""))
        out.append("")
    other = con.execute(
        "SELECT scope, COUNT(*) c FROM memories WHERE status='active' AND scope LIKE 'project:%' GROUP BY scope ORDER BY MAX(updated_at) DESC LIMIT 12"
    ).fetchall()
    if other:
        out.append("## Known projects: " + ", ".join(f"{r['scope'][8:]} ({r['c']})" for r in other))
    total = con.execute("SELECT COUNT(*) FROM memories WHERE status='active'").fetchone()[0]
    if total == 0 and not recent:
        out.append("(Memory is empty. Save durable facts with memory_remember as you learn them.)")
    out.append("\nEvery conversation is archived automatically. Use memory_recall / memory_search_conversations for anything not shown here.")
    text = "\n".join(out)
    return text if len(text) <= max_chars else text[:max_chars] + "\n...(truncated - use memory_recall)"


def stats() -> dict:
    con = db()
    return {
        "db": str(DB_PATH),
        "active": con.execute("SELECT COUNT(*) FROM memories WHERE status='active'").fetchone()[0],
        "superseded": con.execute("SELECT COUNT(*) FROM memories WHERE status='superseded'").fetchone()[0],
        "deleted": con.execute("SELECT COUNT(*) FROM memories WHERE status='deleted'").fetchone()[0],
        "by_scope": {r[0]: r[1] for r in con.execute("SELECT scope, COUNT(*) FROM memories WHERE status='active' GROUP BY scope")},
        "by_type": {r[0]: r[1] for r in con.execute("SELECT type, COUNT(*) FROM memories WHERE status='active' GROUP BY type")},
        "by_source": {r[0]: r[1] for r in con.execute("SELECT source, COUNT(*) FROM memories WHERE status='active' GROUP BY source")},
        "entities": con.execute("SELECT COUNT(*) FROM entities").fetchone()[0],
        "relations": con.execute("SELECT COUNT(*) FROM relations").fetchone()[0],
        "embedding_model": MODEL_NAME,
        "semantic_search": EMB.model is not None,
        "tiers": tier_counts(),
        "digested_conversations": con.execute("SELECT COUNT(*) FROM digests").fetchone()[0],
        "local_brain_model": llm_model(),
        "undigested_conversations": len(pending_digests(500)),
        "conversation_turns": con.execute("SELECT COUNT(*) FROM turns").fetchone()[0],
        "conversations": con.execute("SELECT COUNT(DISTINCT agent||session_id) FROM turns").fetchone()[0],
        "conversations_by_agent": {r[0]: r[1] for r in con.execute("SELECT agent, COUNT(DISTINCT session_id) FROM turns GROUP BY agent")},
        "inbox_files": {r[0]: r[1] for r in con.execute("SELECT status, COUNT(*) FROM inbox_files GROUP BY status")},
        "missing_embeddings": con.execute("SELECT COUNT(*) FROM memories WHERE status='active' AND (embedding IS NULL OR embed_model!=?)", (MODEL_NAME,)).fetchone()[0],
    }


def reindex() -> int:
    """(Re)compute embeddings for memories missing them, e.g. after a model change."""
    if not EMB.available(wait=600):
        raise SystemExit("embedding model unavailable: " + str(EMB.error))
    con = db()
    rows = con.execute(
        "SELECT id, content FROM memories WHERE status='active' AND (embedding IS NULL OR embed_model IS NULL OR embed_model!=?)",
        (MODEL_NAME,)).fetchall()
    for i in range(0, len(rows), 64):
        batch = rows[i:i + 64]
        vecs = EMB.embed([r["content"] for r in batch])
        for r, v in zip(batch, vecs):
            con.execute("UPDATE memories SET embedding=?, embed_model=? WHERE id=?", (to_blob(v), MODEL_NAME, r["id"]))
        con.commit()
    return len(rows)


def export_markdown(path: str):
    con = db()
    lines = [f"# Shared Brain export ({datetime.now():%Y-%m-%d %H:%M})", ""]
    for (scope,) in con.execute("SELECT DISTINCT scope FROM memories WHERE status='active' ORDER BY scope='global' DESC, scope"):
        lines.append(f"## {scope}")
        for r in con.execute("SELECT * FROM memories WHERE status='active' AND scope=? ORDER BY type, importance DESC", (scope,)):
            lines.append(f"- **{r['type']}** (#{r['id']}, imp {r['importance']}, {r['source']}, {iso(r['updated_at'])}): {r['content']}")
        lines.append("")
    rels = con.execute("SELECT * FROM relations").fetchall()
    if rels:
        lines.append("## Graph")
        lines += [f"- {r['src']} -[{r['rel']}]-> {r['dst']}" for r in rels]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def check_backup(path) -> dict:
    """Open a backup read-only and prove it is usable: integrity check + row counts."""
    try:
        with closing(sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro&immutable=1", uri=True)) as c:
            ok = c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            mem = c.execute("SELECT COUNT(*) FROM memories WHERE status='active'").fetchone()[0]
            turns = c.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
        return {"ok": ok, "memories": mem, "turns": turns, "file": Path(path).name,
                "size_mb": round(Path(path).stat().st_size / 1e6, 1)}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "file": Path(path).name}


def backup() -> str:
    bdir = HOME / "backups"
    bdir.mkdir(parents=True, exist_ok=True)
    dst = bdir / f"brain-{datetime.now():%Y%m%d-%H%M%S}.db"
    with _DB_LOCK:
        with closing(sqlite3.connect(dst)) as b, b:
            db().backup(b)
    chk = check_backup(dst)
    THINKER["backup"] = {"at": datetime.now().strftime("%d/%m %H:%M"), **chk}
    if not chk["ok"]:
        log("BACKUP CHECK FAILED", chk)
    olds = sorted(bdir.glob("brain-*.db"))[:-14]  # keep the last 14 daily copies
    for o in olds:
        o.unlink(missing_ok=True)
    return str(dst)


def auto_backup():
    """Daily backup. Runs in the brain service (every hour it checks) and when an agent starts."""
    try:
        con = db()
        row = con.execute("SELECT v FROM meta WHERE k='last_backup'").fetchone()
        have = any((HOME / "backups").glob("brain-*.db")) if (HOME / "backups").exists() else False
        if not have or not row or now() - float(row[0]) > 86400:
            if con.execute("SELECT COUNT(*) FROM memories").fetchone()[0] > 0:   # nothing to save yet: try again later
                path = backup()
                with _DB_LOCK:
                    con.execute("INSERT OR REPLACE INTO meta VALUES ('last_backup', ?)", (str(now()),))
                    con.commit()
                log("backup saved", path)
    except Exception as e:
        log("backup failed", e)


def _tidy_backups():
    """Earlier checks opened backups in WAL mode and left empty -shm/-wal files beside them."""
    for side in (HOME / "backups").glob("brain-*.db-*"):
        try:
            if side.suffix in (".db-wal", ".db-shm") or side.name.endswith(("-wal", "-shm")):
                if side.name.endswith("-shm") or side.stat().st_size == 0:
                    side.unlink()
        except OSError:
            pass


def backup_loop():
    _tidy_backups()
    try:
        last = sorted((HOME / "backups").glob("brain-*.db"))[-1:]
        if last:
            m = datetime.fromtimestamp(last[0].stat().st_mtime).strftime("%d/%m %H:%M")
            THINKER["backup"] = {"at": m, **check_backup(last[0])}
    except Exception:
        pass
    time.sleep(30)
    while True:
        auto_backup()
        try:
            row = db().execute("SELECT v FROM meta WHERE k='last_archive'").fetchone()
            if not row or now() - float(row[0]) > 86400:
                archive_old()
                with _DB_LOCK:
                    db().execute("INSERT OR REPLACE INTO meta VALUES ('last_archive', ?)", (str(now()),)); db().commit()
        except Exception as e:
            log("archive failed", e)
        time.sleep(3600)


# ----------------------------------------------------------------- conversation archive
# Every chat turn from Codex / Claude Code transcripts is archived automatically,
# so "remember everything" works without the agent deciding what to save.
CONV_SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  agent       TEXT NOT NULL,
  session_id  TEXT NOT NULL,
  turn_index  INTEGER NOT NULL,
  title       TEXT,
  project     TEXT,
  ts          REAL NOT NULL,
  user_text   TEXT NOT NULL,
  answer_text TEXT NOT NULL DEFAULT '',
  hash        TEXT NOT NULL,
  embedding   BLOB,
  embed_model TEXT,
  UNIQUE(agent, session_id, turn_index)
);
CREATE INDEX IF NOT EXISTS ix_turns_ts ON turns(ts);
CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
  user_text, answer_text, title, content='turns', content_rowid='id', tokenize='trigram'
);
CREATE TRIGGER IF NOT EXISTS turns_ai AFTER INSERT ON turns BEGIN
  INSERT INTO turns_fts(rowid, user_text, answer_text, title) VALUES (new.id, new.user_text, new.answer_text, new.title);
END;
CREATE TRIGGER IF NOT EXISTS turns_ad AFTER DELETE ON turns BEGIN
  INSERT INTO turns_fts(turns_fts, rowid, user_text, answer_text, title) VALUES('delete', old.id, old.user_text, old.answer_text, old.title);
END;
CREATE TRIGGER IF NOT EXISTS turns_au AFTER UPDATE OF user_text, answer_text, title ON turns BEGIN
  INSERT INTO turns_fts(turns_fts, rowid, user_text, answer_text, title) VALUES('delete', old.id, old.user_text, old.answer_text, old.title);
  INSERT INTO turns_fts(rowid, user_text, answer_text, title) VALUES (new.id, new.user_text, new.answer_text, new.title);
END;
CREATE TABLE IF NOT EXISTS ingest_state (path TEXT PRIMARY KEY, mtime REAL, size INTEGER);
CREATE TABLE IF NOT EXISTS inbox_files (sha TEXT PRIMARY KEY, name TEXT, kind TEXT, ts REAL, status TEXT, detail TEXT, session_id TEXT);
"""

CODEX_HOME = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
CLAUDE_PROJECTS = Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude")) / "projects"
INGEST_EVERY_SEC = int(os.environ.get("BRAIN_INGEST_EVERY", "90"))
_PROJ_CACHE: dict[str, str | None] = {}


REDACT_FILE = HOME / "redact-hashes.txt"   # sha256 of exact strings to hide (never the strings themselves)
_REDACT_CACHE: tuple[float, set] = (0.0, set())


def _redact_hashes() -> set:
    global _REDACT_CACHE
    try:
        m = REDACT_FILE.stat().st_mtime
    except OSError:
        return set()
    if m != _REDACT_CACHE[0]:
        hs = {l.strip().lower() for l in REDACT_FILE.read_text(encoding="utf-8").splitlines() if re.fullmatch(r"[0-9a-fA-F]{64}", l.strip())}
        _REDACT_CACHE = (m, hs)
    return _REDACT_CACHE[1]


def _lp(p) -> str:
    """Windows long-path safe file name (Claude Code project folders can exceed 260 characters)."""
    s_ = str(p)
    if os.name == "nt" and len(s_) >= 240 and not s_.startswith("\\\\?\\"):
        return "\\\\?\\" + os.path.abspath(s_)
    return s_


def redact(s: str) -> str:
    for p in SECRET_PATTERNS:
        s = re.sub(p, "[REDACTED]", s)
    hs = _redact_hashes()
    if hs:
        def sub(m):
            tok = m.group(0)
            core = tok.strip("`'\"()[]{}<>,;:.!?")
            return tok.replace(core, "[REDACTED]") if core and hashlib.sha256(core.encode()).hexdigest() in hs else tok
        s = re.sub(r"\S+", sub, s)
    return s


def scrub_value(secret: str) -> dict:
    """Hide an exact string (e.g. a password typed into a chat) everywhere in the archive and memories."""
    secret = secret.strip()
    if len(secret) < 4:
        return {"ok": False, "error": "too short"}
    h = hashlib.sha256(secret.encode()).hexdigest()
    HOME.mkdir(parents=True, exist_ok=True)
    existing = _redact_hashes()
    if h not in existing:
        with open(REDACT_FILE, "a", encoding="utf-8") as f:
            f.write(h + "\n")
    return {"ok": True, **rescrub()}


def rescrub() -> dict:
    con, n_t, n_m = db(), 0, 0
    with _DB_LOCK:
        for r in con.execute("SELECT id, user_text, answer_text FROM turns").fetchall():
            u, a = redact(r["user_text"]), redact(r["answer_text"])
            if u != r["user_text"] or a != r["answer_text"]:
                con.execute("UPDATE turns SET user_text=?, answer_text=?, hash=?, embedding=NULL WHERE id=?",
                            (u, a, text_hash(u + "\x00" + a), r["id"]))
                n_t += 1
        for r in con.execute("SELECT id, content FROM memories").fetchall():
            c = redact(r["content"])
            if c != r["content"]:
                con.execute("UPDATE memories SET content=?, hash=?, embedding=NULL WHERE id=?", (c, text_hash(c), r["id"]))
                n_m += 1
        con.execute("INSERT OR REPLACE INTO meta VALUES ('redact_mtime', ?)", (str(_REDACT_CACHE[0]),))
        con.commit()
    return {"turns_scrubbed": n_t, "memories_scrubbed": n_m}


def _ts(v) -> float:
    if isinstance(v, (int, float)):
        return float(v) / (1000 if v > 1e12 else 1)
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()
    except Exception:
        return now()


def _project_for_cwd(cwd: str | None) -> str | None:
    if not cwd:
        return None
    if cwd not in _PROJ_CACHE:
        low = cwd.replace("/", "\\").lower()
        # Codex desktop puts plain chats in Documents\Codex\<date>\<slug> - not a real project
        if "\\documents\\codex\\" in low or low.endswith("\\documents\\codex"):
            _PROJ_CACHE[cwd] = None
        else:
            _PROJ_CACHE[cwd] = project_from_dir(cwd) if Path(cwd).exists() else norm_project(Path(cwd).name)
    return _PROJ_CACHE[cwd]


def _texts(content, kinds) -> str:
    if isinstance(content, str):
        return content
    out = []
    for c in content or []:
        if isinstance(c, dict) and c.get("type") in kinds and c.get("text"):
            out.append(c["text"])
    return "\n".join(out)


def _is_injected(text: str) -> bool:
    t = text.lstrip()
    return (not t or t.startswith("# AGENTS.md instructions") or t.startswith("<environment_context")
            or t.startswith("<user_instructions") or t.startswith("<INSTRUCTIONS>")
            or t.startswith("<command-") or t.startswith("<local-command") or t.startswith("<system-reminder")
            or t.startswith("Caveat: The messages below"))


def parse_codex(path: Path, titles: dict) -> dict:
    """Return {session_id, title, project, turns:[(ts, user, answer)]}."""
    sid, cwd, turns, cur = path.stem[-36:], None, [], None
    with open(_lp(path), encoding="utf-8", errors="replace") as f:
        for line in f:
            if '"session_meta"' not in line and '"message"' not in line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            p = d.get("payload") or {}
            if d.get("type") == "session_meta":
                sid = p.get("id") or sid
                cwd = p.get("cwd")
            elif d.get("type") == "response_item" and p.get("type") == "message":
                role = p.get("role")
                if role == "user":
                    text = _texts(p.get("content"), ("input_text", "text"))
                    if _is_injected(text):
                        continue
                    cur = [_ts(d.get("timestamp")), text.strip(), []]
                    turns.append(cur)
                elif role == "assistant" and cur is not None:
                    text = _texts(p.get("content"), ("output_text", "text"))
                    if text.strip():
                        cur[2].append(text.strip())
    return {"session_id": sid, "title": titles.get(sid), "project": _project_for_cwd(cwd),
            "turns": [(t, u, "\n\n".join(a)) for t, u, a in turns]}


def parse_claude_code(path: Path) -> dict:
    sid, cwd, turns, cur = path.stem, None, [], None
    with open(_lp(path), encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("isMeta") or d.get("isSidechain"):
                continue
            cwd = cwd or d.get("cwd")
            sid = d.get("sessionId") or sid
            msg = d.get("message") or {}
            if d.get("type") == "user":
                content = msg.get("content")
                if isinstance(content, list) and any(isinstance(c, dict) and c.get("type") == "tool_result" for c in content):
                    continue
                text = _texts(content, ("text",))
                if _is_injected(text):
                    continue
                cur = [_ts(d.get("timestamp")), text.strip(), []]
                turns.append(cur)
            elif d.get("type") == "assistant" and cur is not None:
                text = _texts(msg.get("content"), ("text",))
                if text.strip():
                    cur[2].append(text.strip())
    title = turns[0][1][:80] if turns else None
    return {"session_id": sid, "title": title, "project": _project_for_cwd(cwd),
            "turns": [(t, u, "\n\n".join(a)) for t, u, a in turns]}


def _embed_text_for_turn(user: str, answer: str) -> str:
    # lead with the question, then the answer; e5 reads ~512 tokens, MiniLM only ~128
    n = 900 if _is_e5() else 400
    return (user[:n] + "\n" + answer[:n + 300]).strip()


def store_session(agent: str, sess: dict) -> int:
    """Upsert turns; embeddings are filled in afterwards by ingest()."""
    con, changed = db(), 0
    for i, (ts, user, answer) in enumerate(sess["turns"]):
        user, answer = redact(user)[:20000], redact(answer)[:40000]
        h = text_hash(user + "\x00" + answer)
        row = con.execute("SELECT id, hash FROM turns WHERE agent=? AND session_id=? AND turn_index=?",
                          (agent, sess["session_id"], i)).fetchone()
        if row and row["hash"] == h:
            continue
        if row:
            con.execute("UPDATE turns SET user_text=?, answer_text=?, hash=?, title=?, project=?, embedding=NULL WHERE id=?",
                        (user, answer, h, sess["title"], sess["project"], row["id"]))
        else:
            con.execute(
                "INSERT INTO turns(agent,session_id,turn_index,title,project,ts,user_text,answer_text,hash) VALUES (?,?,?,?,?,?,?,?,?)",
                (agent, sess["session_id"], i, sess["title"], sess["project"], ts, user, answer, h))
        changed += 1
    if sess["title"]:
        con.execute("UPDATE turns SET title=? WHERE agent=? AND session_id=? AND (title IS NULL OR title!=?)",
                    (sess["title"], agent, sess["session_id"], sess["title"]))
    con.commit()
    return changed


def _codex_titles() -> dict:
    titles = {}
    idx = CODEX_HOME / "session_index.jsonl"
    if idx.exists():
        for line in idx.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                d = json.loads(line)
                titles[d["id"]] = d.get("thread_name")
            except Exception:
                pass
    return titles


def ingest(force: bool = False) -> dict:
    """Archive new/changed transcripts. Safe to run from several processes at once."""
    con = db()
    with _DB_LOCK:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute("SELECT v FROM meta WHERE k='ingest_lock'").fetchone()
        if row and not force and now() - float(row[0]) < 600:
            con.execute("COMMIT")
            return {"skipped": "another process is ingesting"}
        con.execute("INSERT OR REPLACE INTO meta VALUES ('ingest_lock', ?)", (str(now()),))
        con.execute("COMMIT")
    report = {"codex_sessions": 0, "claude_code_sessions": 0, "turns_added_or_updated": 0}
    try:
        _redact_hashes()
        seen = con.execute("SELECT v FROM meta WHERE k='redact_mtime'").fetchone()
        if _REDACT_CACHE[0] and (not seen or seen[0] != str(_REDACT_CACHE[0])):
            report["scrub"] = rescrub()
        sources = []
        if (CODEX_HOME / "sessions").exists():
            titles = _codex_titles()
            for pth in (CODEX_HOME / "sessions").rglob("rollout-*.jsonl"):
                sources.append(("codex", pth, lambda p=pth: parse_codex(p, titles)))
        if CLAUDE_PROJECTS.exists():
            for pth in CLAUDE_PROJECTS.rglob("*.jsonl"):
                sources.append(("claude-code", pth, lambda p=pth: parse_claude_code(p)))
        for agent, pth, parse in sources:
            try:
                st = os.stat(_lp(pth))
                prev = con.execute("SELECT mtime, size FROM ingest_state WHERE path=?", (str(pth),)).fetchone()
                if prev and not force and prev["mtime"] == st.st_mtime and prev["size"] == st.st_size:
                    continue
                sess = parse()
                with _DB_LOCK:
                    report["turns_added_or_updated"] += store_session(agent, sess)
                    con.execute("INSERT OR REPLACE INTO ingest_state VALUES (?,?,?)", (str(pth), st.st_mtime, st.st_size))
                    con.commit()
                report["codex_sessions" if agent == "codex" else "claude_code_sessions"] += 1
            except Exception as e:
                log("ingest failed for", pth, e)
        with _DB_LOCK:
            missing = con.execute("SELECT id, user_text, answer_text FROM turns WHERE embedding IS NULL OR embed_model!=? LIMIT 2000",
                                  (MODEL_NAME,)).fetchall()
        with _DB_LOCK:
            mm = con.execute("SELECT id, content FROM memories WHERE status IN ('active','candidate') AND (embedding IS NULL OR embed_model IS NULL OR embed_model!=?) LIMIT 500", (MODEL_NAME,)).fetchall()
        if mm and EMB.available(wait=60):
            vecs = EMB.embed([r["content"] for r in mm])
            with _DB_LOCK:
                for r, v in zip(mm, vecs):
                    con.execute("UPDATE memories SET embedding=?, embed_model=? WHERE id=?", (to_blob(v), MODEL_NAME, r["id"]))
                con.commit()
            report["re_embedded_memories"] = len(mm)
        if missing and EMB.available(wait=60):
            for j in range(0, len(missing), 32):
                batch = missing[j:j + 32]
                vecs = EMB.embed([_embed_text_for_turn(r["user_text"], r["answer_text"]) for r in batch])
                with _DB_LOCK:
                    for r, v in zip(batch, vecs):
                        con.execute("UPDATE turns SET embedding=?, embed_model=? WHERE id=?", (to_blob(v), MODEL_NAME, r["id"]))
                    con.commit()
    finally:
        with _DB_LOCK:
            con.execute("DELETE FROM meta WHERE k='ingest_lock'")
            con.commit()
    return report


# ----------------------------------------------------------------- pause ("game mode")
# Frees the GPU and most of the RAM: the local model is unloaded from the graphics card, the embedding model
# is released, and background work (digesting, archiving, reading dropped files) waits. Search by Codex/Claude
# keeps working with keyword search. Everything that piled up is processed after resuming.
_PAUSE = {"until": None}


def pause_until() -> float:
    if _PAUSE["until"] is None:
        try:
            row = db().execute("SELECT v FROM meta WHERE k='paused_until'").fetchone()
            _PAUSE["until"] = float(row[0]) if row else 0.0
        except Exception:
            _PAUSE["until"] = 0.0
    return _PAUSE["until"]


def is_paused() -> bool:
    u = pause_until()
    if u and 0 < u <= now():          # timer ran out: resume by itself
        resume_brain()
        return False
    return u == -1 or u > now()


def _unload_models():
    m = llm_model()
    if m:
        try:
            import urllib.request
            req = urllib.request.Request(OLLAMA_URL + "/api/generate", data=json.dumps({"model": m, "keep_alive": 0}).encode(),
                                         method="POST", headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=30).read()
        except Exception as e:
            log("could not unload local model", e)
    if EMB.serving and EMB.model not in (None, "remote"):
        import gc
        with EMB.lock:
            EMB.model = None
            EMB.error = "paused"
        gc.collect()


def pause_brain(minutes: float = 0) -> dict:
    until = -1.0 if not minutes else now() + float(minutes) * 60
    _PAUSE["until"] = until
    with _DB_LOCK:
        db().execute("INSERT OR REPLACE INTO meta VALUES ('paused_until', ?)", (str(until),)); db().commit()
    THINKER["state"] = "paused"; THINKER["doing"] = None; THINKER["paused_until"] = until
    threading.Thread(target=_unload_models, daemon=True).start()
    emit("pause", None, "Paused" + (f" for {int(minutes)} min" if minutes else " until resumed"), agent="you")
    return {"ok": True, "paused_until": until}


def resume_brain() -> dict:
    _PAUSE["until"] = 0.0
    with _DB_LOCK:
        db().execute("INSERT OR REPLACE INTO meta VALUES ('paused_until', '0')"); db().commit()
    THINKER["paused_until"] = 0
    if THINKER.get("state") == "paused":
        THINKER["state"] = "idle"
    if EMB.serving and EMB.model is None and EMB.error == "paused":
        EMB.error = None
        threading.Thread(target=EMB._load, daemon=True).start()
    emit("resume", None, "Resumed", agent="you")
    return {"ok": True}


def ingest_loop():
    time.sleep(5)
    while True:
        if is_paused():
            time.sleep(15)
            continue
        try:
            r = ingest()
            if r.get("turns_added_or_updated"):
                log("archived conversations:", r)
            row = db().execute("SELECT v FROM meta WHERE k='last_consolidate'").fetchone()
            if not row or now() - float(row[0]) > 3600 or r.get("turns_added_or_updated"):
                c = consolidate()
                if any(c.values()):
                    log("consolidated:", c)
        except Exception as e:
            log("ingest loop error", e)
        time.sleep(INGEST_EVERY_SEC)


def log_turn(user_message: str, answer_summary: str, conversation: str | None = None,
             project: str | None = None, agent: str | None = None) -> dict:
    """For chat apps without local transcripts (e.g. Claude desktop chat): the agent logs each turn itself."""
    agent = agent or (AGENT if AGENT != "unknown" else "chat")
    sid = (conversation or datetime.now().strftime("%Y-%m-%d")).strip()[:120]
    with _DB_LOCK:
        con = db()
        n = con.execute("SELECT COALESCE(MAX(turn_index)+1,0) FROM turns WHERE agent=? AND session_id=?", (agent, sid)).fetchone()[0]
        user, answer = redact(user_message.strip()), redact(answer_summary.strip())
        v = _embed_one(_embed_text_for_turn(user, answer))
        con.execute(
            "INSERT INTO turns(agent,session_id,turn_index,title,project,ts,user_text,answer_text,hash,embedding,embed_model) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (agent, sid, n, conversation, norm_project(project), now(), user, answer, text_hash(user + answer),
             to_blob(v) if v is not None else None, MODEL_NAME if v is not None else None))
        con.commit()
    return {"ok": True, "conversation": sid, "turn": n}


def search_conversations(query: str, k: int = 6, agent: str | None = None, days: int | None = None,
                         project: str | None = None) -> list[dict]:
    con = db()
    where, args = ["1=1"], []
    if agent:
        where.append("agent LIKE ?"); args.append(f"%{agent}%")
    if days:
        where.append("ts >= ?"); args.append(now() - days * 86400)
    if project:
        where.append("project = ?"); args.append(norm_project(project))
    w = " AND ".join(where)
    lists, sims = [], {}
    qv = _embed_one(query, "query")
    if qv is not None:
        rows = con.execute(f"SELECT id, embedding FROM turns WHERE {w} AND embedding IS NOT NULL AND embed_model=?", [*args, MODEL_NAME]).fetchall()
        if rows:
            import numpy as np

            mat = np.stack([from_blob(r["embedding"]) for r in rows])
            s = mat @ qv
            order = np.argsort(-s)[:60]
            sims = {rows[i]["id"]: float(s[i]) for i in order}
            lists.append([rows[i]["id"] for i in order if s[i] > 0.25])
    fq = _fts_query(query)
    if fq:
        try:
            lists.append([r[0] for r in con.execute(
                f"SELECT t.id FROM turns_fts JOIN turns t ON t.id=turns_fts.rowid WHERE turns_fts MATCH ? AND {w.replace('agent', 't.agent').replace('ts >=', 't.ts >=').replace('project =', 't.project =')} ORDER BY bm25(turns_fts) LIMIT 60",
                [fq, *args]).fetchall()])
        except sqlite3.OperationalError as e:
            log("turns fts", e)
    fused: dict[int, float] = {}
    for lst in lists:
        for rank, tid in enumerate(lst):
            fused[tid] = fused.get(tid, 0) + 1.0 / (60 + rank)
    if not fused:
        return []
    ids = sorted(fused, key=lambda i: -fused[i])[:k]
    rows = {r["id"]: r for r in con.execute(f"SELECT * FROM turns WHERE id IN ({','.join('?' * len(ids))})", ids)}
    out = []
    for i in ids:
        r = rows[i]
        out.append({"turn_id": r["id"], "agent": r["agent"], "conversation": r["title"] or r["session_id"],
                    "session_id": r["session_id"], "turn": r["turn_index"], "project": r["project"],
                    "date": datetime.fromtimestamp(r["ts"]).strftime("%Y-%m-%d %H:%M"),
                    "user": r["user_text"][:500], "answer": r["answer_text"][:900],
                    "similarity": round(sims.get(i, 0.0), 3)})
    return out


def get_conversation(session_id: str, from_turn: int = 0, max_turns: int = 10, agent: str | None = None) -> dict:
    con = db()
    sql, args = "SELECT * FROM turns WHERE session_id=? AND turn_index>=?", [session_id, from_turn]
    if agent:
        sql += " AND agent=?"; args.append(agent)
    rows = con.execute(sql + " ORDER BY turn_index LIMIT ?", [*args, max_turns]).fetchall()
    total = con.execute("SELECT COUNT(*) FROM turns WHERE session_id=?", (session_id,)).fetchone()[0]
    return {"session_id": session_id, "total_turns": total,
            "title": rows[0]["title"] if rows else None,
            "turns": [{"turn": r["turn_index"], "date": datetime.fromtimestamp(r["ts"]).strftime("%Y-%m-%d %H:%M"),
                       "user": r["user_text"][:4000], "answer": r["answer_text"][:6000]} for r in rows]}


def recent_conversations(days: int = 7, limit: int = 30) -> list[dict]:
    rows = db().execute(
        """SELECT agent, session_id, MAX(title) title, MAX(project) project, MIN(ts) started, MAX(ts) last, COUNT(*) n,
                  (SELECT user_text FROM turns t2 WHERE t2.session_id=t.session_id ORDER BY turn_index LIMIT 1) first_q
           FROM turns t WHERE ts >= ? GROUP BY agent, session_id ORDER BY last DESC LIMIT ?""",
        (now() - days * 86400, limit)).fetchall()
    out = []
    for r in rows:
        dg = db().execute("SELECT summary, digested_turns FROM digests WHERE agent=? AND session_id=?", (r["agent"], r["session_id"])).fetchone()
        out.append({"agent": r["agent"], "session_id": r["session_id"], "title": r["title"] or (r["first_q"] or "")[:80],
                    "project": r["project"], "date": datetime.fromtimestamp(r["last"]).strftime("%Y-%m-%d %H:%M"), "turns": r["n"],
                    "summary": dg["summary"] if dg else None, "digested": (dg["digested_turns"] if dg else 0) >= r["n"]})
    return out


# ----------------------------------------------------------------- inbox: drop files and chat exports into the brain
# Put any file in ~/.ai-brain/inbox (or drag it onto a brain window / "Drop to Brain.cmd").
#   ChatGPT export (.zip or conversations.json)  -> every chat archived as agent 'chatgpt'
#   Claude.ai export (.zip or conversations.json)  -> every chat archived as agent 'claude-chat'
#   documents (pdf, docx, xlsx, pptx, txt, md, csv, code, html, ...) -> chunked, searchable, digested by the local model
INBOX = HOME / "inbox"
INBOX_EVERY_SEC = 8
DOC_CHUNK = 1400
DOC_MAX_CHUNKS = 400
TEXT_EXT = {".txt", ".md", ".markdown", ".csv", ".tsv", ".log", ".json", ".jsonl", ".yaml", ".yml", ".xml", ".ini", ".cfg",
            ".conf", ".toml", ".env.example", ".sql", ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".cs", ".go", ".rs", ".php",
            ".rb", ".c", ".cpp", ".h", ".hpp", ".css", ".scss", ".sh", ".ps1", ".bat", ".cmd", ".kt", ".swift", ".vue", ".srt", ".rtf"}
HTML_EXT = {".html", ".htm"}
OFFICE_EXT = {".docx", ".pptx", ".xlsx", ".xlsm", ".pdf"}
SKIP_SUFFIX = (".crdownload", ".part", ".tmp", ".partial", ".download")
INBOX_STATE = {"busy": None, "done": 0, "last": None}


def _decode(b: bytes) -> str:
    for enc in ("utf-8-sig", "cp874", "utf-16"):
        try:
            return b.decode(enc)
        except Exception:
            pass
    return b.decode("latin-1", errors="replace")


def _xml_text(x: str, para_tags=("</w:p>", "</a:p>", "</p>", "<br", "</tr>", "</div>", "</li>", "</h")) -> str:
    import html as _h
    for t in para_tags:
        x = x.replace(t, "\n" + t)
    x = re.sub(r"<w:tab/>", "\t", x)
    x = re.sub(r"<[^>]+>", "", x)
    x = _h.unescape(x)
    return re.sub(r"\n\s*\n\s*\n+", "\n\n", re.sub(r"[ \t]+", " ", x)).strip()


def _html_text(s: str) -> str:
    s = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", "", s)
    return _xml_text(s)


def _docx_text(z) -> str:
    parts = [n for n in z.namelist() if re.fullmatch(r"word/(document|header\d*|footer\d*|footnotes)\.xml", n)]
    parts.sort(key=lambda n: (n != "word/document.xml", n))
    return "\n\n".join(_xml_text(z.read(n).decode("utf-8", "replace")) for n in parts)


def _pptx_text(z) -> str:
    sl = sorted((n for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)), key=lambda n: int(re.findall(r"\d+", n)[-1]))
    out = []
    for i, n in enumerate(sl, 1):
        t = _xml_text(z.read(n).decode("utf-8", "replace"))
        num = re.findall(r"\d+", n)[-1]
        notes = f"ppt/notesSlides/notesSlide{num}.xml"
        if notes in z.namelist():
            nt = _xml_text(z.read(notes).decode("utf-8", "replace"))
            if nt:
                t += "\n(โน้ต) " + nt
        out.append(f"--- สไลด์ {i} ---\n{t}")
    return "\n\n".join(out)


def _xlsx_text(z, max_rows=3000) -> str:
    import html as _h
    names = z.namelist()
    shared = []
    if "xl/sharedStrings.xml" in names:
        x = z.read("xl/sharedStrings.xml").decode("utf-8", "replace")
        for si in re.findall(r"(?s)<si>(.*?)</si>", x):
            shared.append(_h.unescape("".join(re.findall(r"(?s)<t[^>]*>(.*?)</t>", si))))
    sheet_names = {}
    if "xl/workbook.xml" in names and "xl/_rels/workbook.xml.rels" in names:
        rels = {}
        for el in re.findall(r"<Relationship\b[^>]*>", z.read("xl/_rels/workbook.xml.rels").decode("utf-8", "replace")):
            i_, t_ = re.search(r'\bId="([^"]+)"', el), re.search(r'\bTarget="([^"]+)"', el)
            if i_ and t_:
                rels[i_.group(1)] = t_.group(1)
        for nm, rid in re.findall(r'<sheet[^>]*name="([^"]+)"[^>]*r:id="([^"]+)"', z.read("xl/workbook.xml").decode("utf-8", "replace")):
            t = rels.get(rid, "")
            sheet_names["xl/" + t.lstrip("/").replace("xl/", "")] = _h.unescape(nm)
    out, rows_total = [], 0
    for n in sorted(x for x in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", x)):
        x = z.read(n).decode("utf-8", "replace")
        lines = []
        for row in re.findall(r"(?s)<row[^>]*>(.*?)</row>", x):
            cells = []
            for attrs, body in re.findall(r"(?s)<c([^>]*)>(.*?)</c>", row):
                v = re.search(r"(?s)<v>(.*?)</v>", body)
                if 't="s"' in attrs and v:
                    try:
                        cells.append(shared[int(v.group(1))])
                    except Exception:
                        cells.append("")
                elif 't="inlineStr"' in attrs:
                    cells.append(_h.unescape("".join(re.findall(r"(?s)<t[^>]*>(.*?)</t>", body))))
                elif v:
                    cells.append(_h.unescape(v.group(1)))
            if any(c.strip() for c in cells):
                lines.append(" | ".join(c.strip() for c in cells))
            rows_total += 1
            if rows_total >= max_rows:
                break
        if lines:
            out.append(f"--- ชีต {sheet_names.get(n, n.rsplit('/', 1)[-1])} ---\n" + "\n".join(lines))
        if rows_total >= max_rows:
            out.append(f"(ตัดเหลือ {max_rows} แถวแรก)")
            break
    return "\n\n".join(out)


_THAI_MARKS = "\u0e31\u0e33\u0e34\u0e35\u0e36\u0e37\u0e38\u0e39\u0e3a\u0e47\u0e48\u0e49\u0e4a\u0e4b\u0e4c\u0e4d\u0e4e"


def fix_thai(s: str) -> str:
    """Repair the usual damage in Thai text pulled out of PDFs: doubled vowel/tone marks,
    glyph fragments (U+FFFD) and line breaks that split a word before a combining mark."""
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("\ufffd", "")
    s = re.sub(f"([{_THAI_MARKS}])\\1+", r"\1", s)
    s = re.sub(f"[ \\t]+(?=[{_THAI_MARKS}])", "", s)
    s = re.sub(f"(?<=[\u0e01-\u0e4e])\\n(?=[{_THAI_MARKS}\u0e30\u0e32\u0e45])", "", s)
    # a long Thai line that breaks straight into more Thai is a wrapped line: join it (Thai has no spaces)
    lines, out = s.split("\n"), []
    for ln in lines:
        if out and len(out[-1]) >= 40 and out[-1][-1:] >= "\u0e01" and out[-1][-1:] <= "\u0e4e" and ln[:1] >= "\u0e01" and ln[:1] <= "\u0e4e":
            out[-1] += ln
        else:
            out.append(ln)
    return "\n".join(out)


_PDFIUM = {"tried": False}


def _pdfium():
    """pypdfium2 reads Thai PDFs far better than pypdf. Install it into the venv on first use."""
    try:
        import pypdfium2
        return pypdfium2
    except ImportError:
        pass
    if _PDFIUM["tried"]:
        return None
    _PDFIUM["tried"] = True
    try:
        import subprocess
        exe = Path(sys.executable)
        py = exe.with_name("python.exe") if exe.name.lower() == "pythonw.exe" and exe.with_name("python.exe").exists() else exe
        subprocess.run([str(py), "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "pypdfium2"],
                       timeout=300, capture_output=True, creationflags=0x08000000 if os.name == "nt" else 0)
        import importlib
        importlib.invalidate_caches()
        import pypdfium2
        return pypdfium2
    except Exception as e:
        log("pypdfium2 unavailable:", e)
        return None


PDF_READER = {"name": None}


def _pdf_text(path: Path) -> str:
    out = []
    pdfium = _pdfium()
    if pdfium is not None:
        doc = pdfium.PdfDocument(_lp(path))
        try:
            for i in range(len(doc)):
                try:
                    t = fix_thai(doc[i].get_textpage().get_text_range() or "").strip()
                except Exception:
                    t = ""
                if t:
                    out.append(f"--- page {i + 1} ---\n{t}")
        finally:
            doc.close()
        PDF_READER["name"] = "pdfium"
    else:
        try:
            from pypdf import PdfReader
        except ImportError:
            raise RuntimeError("PDF reader missing (run setup-inbox.cmd)")
        for i, p in enumerate(PdfReader(_lp(path)).pages, 1):
            try:
                t = fix_thai(p.extract_text() or "").strip()
            except Exception:
                t = ""
            if t:
                out.append(f"--- page {i} ---\n{t}")
        PDF_READER["name"] = "pypdf"
    if not out:
        raise RuntimeError("This PDF has no text layer (probably a scan)")
    return "\n\n".join(out)


def extract_text(path: Path, data: bytes | None = None) -> str:
    import io
    import zipfile
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _pdf_text(path)
    if ext in (".docx", ".pptx", ".xlsx", ".xlsm"):
        with zipfile.ZipFile(io.BytesIO(data) if data is not None else _lp(path)) as z:
            return _docx_text(z) if ext == ".docx" else _pptx_text(z) if ext == ".pptx" else _xlsx_text(z)
    raw = data if data is not None else Path(_lp(path)).read_bytes()
    if ext in HTML_EXT:
        return _html_text(_decode(raw))
    if ext == ".rtf":
        s = _decode(raw)
        s = re.sub(r"\\'([0-9a-f]{2})", lambda m: bytes([int(m.group(1), 16)]).decode("cp874", "replace"), s)
        return re.sub(r"\\[a-z]+-?\d* ?|[{}]", "", s).strip()
    if ext in TEXT_EXT or not ext:
        return _decode(raw)
    raise RuntimeError(f"Unsupported file type {ext or '(no extension)'}")


def _chunks(text: str, size: int = DOC_CHUNK, overlap: int = 150) -> list[str]:
    text = re.sub(r"\r\n?", "\n", text).strip()
    out, i = [], 0
    while i < len(text) and len(out) < DOC_MAX_CHUNKS:
        j = min(len(text), i + size)
        if j < len(text):
            cut = max(text.rfind("\n\n", i + size // 2, j), text.rfind("\n", i + size // 2, j), text.rfind(". ", i + size // 2, j))
            if cut > i:
                j = cut + 1
        out.append(text[i:j].strip())
        if j >= len(text):
            break
        k = text.find(" ", j - overlap, j)        # start the overlap on a word boundary
        i = max(k + 1 if k >= 0 else j - overlap, i + 1)
    return [c for c in out if c]


# ---- chat exports
def _chatgpt_conv(c: dict) -> dict | None:
    mp = c.get("mapping") or {}
    node, path = c.get("current_node"), []
    while node and node in mp and len(path) < 5000:
        path.append(mp[node]); node = mp[node].get("parent")
    path.reverse()
    if not path:
        path = sorted(mp.values(), key=lambda n: ((n.get("message") or {}).get("create_time") or 0))
    turns, cur = [], None
    for n in path:
        m = n.get("message") or {}
        role = (m.get("author") or {}).get("role")
        meta = m.get("metadata") or {}
        if meta.get("is_visually_hidden_from_conversation"):
            continue
        ct = m.get("content") or {}
        parts = ct.get("parts") or ([ct.get("text")] if ct.get("text") else [])
        text = "\n".join(p for p in parts if isinstance(p, str)).strip()
        if not text:
            continue
        ts = m.get("create_time") or c.get("create_time") or now()
        if role == "user":
            cur = [float(ts), text, []]; turns.append(cur)
        elif role == "assistant" and cur is not None and ct.get("content_type") in (None, "text", "multimodal_text"):
            cur[2].append(text)
    if not turns:
        return None
    return {"session_id": str(c.get("conversation_id") or c.get("id") or text_hash(json.dumps(c.get("title"))))[:64],
            "title": (c.get("title") or turns[0][1][:80])[:120], "project": None,
            "turns": [(t, u, "\n\n".join(a)) for t, u, a in turns]}


def _claude_conv(c: dict) -> dict | None:
    turns, cur = [], None
    for m in c.get("chat_messages") or []:
        text = (m.get("text") or "").strip() or _texts(m.get("content"), ("text",)).strip()
        if not text:
            continue
        ts = _ts(m.get("created_at") or c.get("created_at"))
        if m.get("sender") == "human":
            cur = [ts, text, []]; turns.append(cur)
        elif m.get("sender") == "assistant" and cur is not None:
            cur[2].append(text)
    if not turns:
        return None
    return {"session_id": str(c.get("uuid") or text_hash(c.get("name") or ""))[:64],
            "title": (c.get("name") or turns[0][1][:80])[:120], "project": None,
            "turns": [(t, u, "\n\n".join(a)) for t, u, a in turns]}


def import_chat_export(data) -> dict | None:
    """data = parsed conversations.json. Returns report, or None if it is not a known chat export."""
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        return None
    if "mapping" in data[0]:
        agent, parse = "chatgpt", _chatgpt_conv
    elif "chat_messages" in data[0]:
        agent, parse = "claude-chat", _claude_conv
    else:
        return None
    n_conv = n_turns = 0
    for c in data:
        try:
            s = parse(c)
        except Exception as e:
            log("chat export conv failed", e); continue
        if not s:
            continue
        with _DB_LOCK:
            n_turns += store_session(agent, s)
        n_conv += 1
    return {"agent": agent, "conversations": n_conv, "turns_added_or_updated": n_turns}


# ---- documents
def import_document(name: str, text: str, sha: str, ts: float | None = None) -> dict:
    text = redact(text)
    ch = _chunks(text)
    if not ch:
        raise RuntimeError("No text found in the file")
    sid = "file:" + sha[:12]
    con = db()
    with _DB_LOCK:   # a newer version of the same file name replaces the old copy
        for r in con.execute("SELECT session_id FROM inbox_files WHERE name=? AND kind='doc' AND session_id!=?", (name, sid)).fetchall():
            con.execute("DELETE FROM turns WHERE agent='file' AND session_id=?", (r[0],))
            con.execute("DELETE FROM digests WHERE agent='file' AND session_id=?", (r[0],))
        con.commit()
    n = len(ch)
    sess = {"session_id": sid, "title": f"📄 {name}", "project": None,
            "turns": [(ts or now(), f"[ไฟล์ {name} · ส่วน {i + 1}/{n}]", c) for i, c in enumerate(ch)]}
    with _DB_LOCK:
        changed = store_session("file", sess)
        extra = con.execute("DELETE FROM turns WHERE agent='file' AND session_id=? AND turn_index>=?", (sid, n)).rowcount
        if changed or extra:      # new text for a file read before: let it be digested again
            con.execute("DELETE FROM digests WHERE agent='file' AND session_id=?", (sid,))
        con.commit()
    return {"session_id": sid, "chunks": n, "chars": len(text), "truncated": len(ch) >= DOC_MAX_CHUNKS}


def _inbox_record(sha, name, kind, status, detail, sid=None):
    con = db()
    with _DB_LOCK:
        con.execute("INSERT OR REPLACE INTO inbox_files VALUES (?,?,?,?,?,?,?)", (sha, name, kind, now(), status, detail, sid))
        con.commit()


def _move_to(path: Path, sub: str):
    d = INBOX / sub
    d.mkdir(parents=True, exist_ok=True)
    dst = d / path.name
    k = 1
    while dst.exists():
        dst = d / f"{path.stem} ({k}){path.suffix}"; k += 1
    try:
        os.replace(_lp(path), _lp(dst))
    except OSError as e:
        log("inbox move failed", path, e)


def process_inbox_file(path: Path) -> dict:
    """Import one dropped file. Returns {'status': ok|duplicate|skipped|failed, ...}."""
    import io
    import zipfile
    name, ext = path.name, path.suffix.lower()
    raw = Path(_lp(path)).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    con = db()
    with _DB_LOCK:
        prev = con.execute("SELECT status FROM inbox_files WHERE sha=?", (sha,)).fetchone()
    if prev and prev[0] == "ok" and not (ext == ".pdf" and _pdf_needs_reread(sha)):
        return {"status": "duplicate", "name": name}
    INBOX_STATE["busy"] = name
    try:
        # chat exports: zip with conversations.json, or the json itself
        if ext == ".zip":
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                conv = next((n for n in z.namelist() if n.rsplit("/", 1)[-1] == "conversations.json"), None)
                if conv:
                    rep = import_chat_export(json.loads(z.read(conv).decode("utf-8", "replace")))
                    if rep:
                        _inbox_record(sha, name, "chats", "ok", json.dumps(rep, ensure_ascii=False))
                        label = "ChatGPT" if rep["agent"] == "chatgpt" else "Claude"
                        emit("import_chats", None, f"{label}: {rep['conversations']} chats from {name}", agent=rep["agent"])
                        return {"status": "ok", "name": name, **rep}
                # a normal zip: import every supported file inside
                done, failed = [], []
                for n in z.namelist()[:300]:
                    p = Path(n)
                    if n.endswith("/") or p.suffix.lower() not in TEXT_EXT | HTML_EXT | OFFICE_EXT - {".pdf"}:
                        continue
                    try:
                        b = z.read(n)
                        txt = extract_text(p, b)
                        if txt.strip():
                            import_document(f"{name}/{n}", txt, hashlib.sha256(b).hexdigest())
                            done.append(n)
                    except Exception as e:
                        failed.append(f"{n}: {e}")
                if not done:
                    raise RuntimeError("No readable files in the zip")
                _inbox_record(sha, name, "zip", "ok", json.dumps({"files": len(done), "failed": failed[:10]}, ensure_ascii=False))
                emit("file_in", None, f"{name}: {len(done)} files inside", agent="file")
                return {"status": "ok", "name": name, "files": len(done)}
        if ext == ".json" and len(raw) > 2:
            try:
                rep = import_chat_export(json.loads(_decode(raw)))
            except Exception:
                rep = None
            if rep:
                _inbox_record(sha, name, "chats", "ok", json.dumps(rep, ensure_ascii=False))
                emit("import_chats", None, f"{'ChatGPT' if rep['agent'] == 'chatgpt' else 'Claude'}: {rep['conversations']} chats", agent=rep["agent"])
                return {"status": "ok", "name": name, **rep}
        txt = extract_text(path, None if ext == ".pdf" else raw)
        rep = import_document(name, txt, sha, path.stat().st_mtime)
        if ext == ".pdf":
            rep["reader"] = PDF_READER["name"]
        _inbox_record(sha, name, "doc", "ok", json.dumps(rep, ensure_ascii=False), rep["session_id"])
        emit("file_in", None, f"{name} · {rep['chunks']} parts", conv=f"c:file:{rep['session_id']}", agent="file")
        return {"status": "ok", "name": name, **rep}
    except Exception as e:
        msg = str(e)[:300]
        skipped = msg.startswith("Unsupported")
        _inbox_record(sha, name, "doc", "skipped" if skipped else "failed", msg)
        emit("file_fail", None, f"{name}: {msg}", agent="file")
        return {"status": "skipped" if skipped else "failed", "name": name, "error": msg}
    finally:
        INBOX_STATE["busy"] = None


def _pdf_needs_reread(sha: str) -> bool:
    row = db().execute("SELECT detail FROM inbox_files WHERE sha=?", (sha,)).fetchone()
    return bool(row) and '"reader": "pdfium"' not in (row[0] or "") and _pdfium() is not None


def requeue_old_pdfs() -> int:
    """PDFs imported with the old reader (garbled Thai) go back into the inbox once pdfium is available."""
    if _pdfium() is None:
        return 0
    n = 0
    for r in db().execute("SELECT name, detail FROM inbox_files WHERE status='ok' AND kind='doc'").fetchall():
        if r["name"].lower().endswith(".pdf") and '"reader": "pdfium"' not in (r["detail"] or ""):
            src = INBOX / "done" / r["name"]
            if src.exists() and not (INBOX / r["name"]).exists():
                try:
                    os.replace(_lp(src), _lp(INBOX / r["name"]))
                    os.utime(_lp(INBOX / r["name"]), (now() - 10, now() - 10))
                    n += 1
                except OSError as e:
                    log("requeue pdf", e)
    return n


def scan_inbox() -> list[dict]:
    INBOX.mkdir(parents=True, exist_ok=True)
    out = []
    for p in sorted(INBOX.iterdir(), key=lambda x: x.stat().st_mtime if x.exists() else 0):
        if not p.is_file() or p.name.startswith(("~$", ".")) or p.name.lower().endswith(SKIP_SUFFIX) or p.name == "desktop.ini":
            continue
        try:
            st = p.stat()
            if now() - st.st_mtime < 3:      # still being copied
                continue
            r = process_inbox_file(p)
        except Exception as e:
            r = {"status": "failed", "name": p.name, "error": str(e)}
        _move_to(p, {"ok": "done", "duplicate": "done"}.get(r["status"], r["status"]))
        INBOX_STATE["done"] += 1
        INBOX_STATE["last"] = r
        out.append(r)
        log("inbox:", r)
    return out


def inbox_loop():
    time.sleep(8)
    try:
        if requeue_old_pdfs():
            log("re-reading PDFs with the better Thai reader")
    except Exception as e:
        log("requeue failed", e)
    while True:
        if is_paused():
            time.sleep(15)
            continue
        try:
            if scan_inbox():
                ingest(force=False)       # embed the new turns right away
        except Exception as e:
            log("inbox loop error", e)
        time.sleep(INBOX_EVERY_SEC)


def inbox_list(limit: int = 30) -> list[dict]:
    rows = db().execute("SELECT * FROM inbox_files ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
    return [{"name": r["name"], "kind": r["kind"], "status": r["status"], "detail": r["detail"],
             "date": datetime.fromtimestamp(r["ts"]).strftime("%Y-%m-%d %H:%M"), "session_id": r["session_id"]} for r in rows]


def save_upload(name: str, data: bytes) -> dict:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", Path(name or "file").name).strip(" .") or "file"
    INBOX.mkdir(parents=True, exist_ok=True)
    dst = INBOX / name
    k = 1
    while dst.exists():
        dst = INBOX / f"{Path(name).stem} ({k}){Path(name).suffix}"; k += 1
    tmp = dst.with_name(dst.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, dst)
    os.utime(dst, (now() - 5, now() - 5))   # ready for the next scan
    return {"ok": True, "saved": dst.name}


# ----------------------------------------------------------------- memory tiers: short-term / long-term / learned
# short  : working notes (type 'note') that expire, plus conversation turns from the last SHORT_TERM_HOURS
# long   : curated memories (facts, decisions, preferences, ...) and the full conversation archive
# learned: lessons (type 'lesson') with confidence that grows each time the same lesson is confirmed again;
#          candidates are detected automatically from user corrections and must be confirmed by an agent
SHORT_TERM_HOURS = int(os.environ.get("BRAIN_SHORT_TERM_HOURS", "72"))
NOTE_TTL_HOURS = int(os.environ.get("BRAIN_NOTE_TTL_HOURS", "72"))
LESSON_SIM = 0.85
CORRECTION_RE = re.compile(
    r"^\s*(ไม่ใช่|ผิด|ไม่ถูก|อย่า|ห้าม|ทำไม|ไม่เอา|เปล่า|ยัง(ไม่|ใช้ไม่)|บอกแล้ว|เอ๋อ|no[,.! ]|nope|wrong|don'?t|stop|why did)"
    r"|(ต่อไป(ให้|อย่า|ห้าม)|จากนี้|ทุกครั้ง(ที่|ให้)|ไม่ต้อง.{0,20}อีก|ครั้งหน้า|รอบก่อน(ไม่|ก็)|next time|from now on|always |never )",
    re.I)


def tier_of(type_: str) -> str:
    return "short" if type_ == "note" else "learned" if type_ == "lesson" else "long"


_CTX = threading.local()   # _CTX.conv = graph id of the conversation being digested (for event animations)


def emit(kind: str, memory_id: int | None = None, text: str = "", conv: str | None = None, agent: str | None = None):
    """Activity feed used by the UIs to animate knowledge being created."""
    try:
        with _DB_LOCK:
            db().execute("INSERT INTO events(ts, kind, memory_id, conv, text, agent) VALUES (?,?,?,?,?,?)",
                         (now(), kind, memory_id, conv or getattr(_CTX, "conv", None), (text or "")[:300], agent or AGENT))
            db().execute("DELETE FROM events WHERE id < (SELECT MAX(id) - 2000 FROM events)")
            db().commit()
    except Exception as e:
        log("emit failed", e)


def events_since(since: int = 0, limit: int = 50) -> list[dict]:
    with _DB_LOCK:
        rows = db().execute("SELECT * FROM events WHERE id > ? ORDER BY id DESC LIMIT ?", (since, limit)).fetchall()
    return [{"id": r["id"], "ts": datetime.fromtimestamp(r["ts"]).strftime("%H:%M:%S"), "kind": r["kind"],
             "memory_id": r["memory_id"], "conv": r["conv"], "text": r["text"], "agent": r["agent"]} for r in reversed(rows)]


def emit_retrieval(kind: str, text: str, mems=(), convs=(), ids=(), agent: str | None = None):
    """Tell the UIs that an AI pulled knowledge OUT of the brain (they animate the nodes flying to that AI)."""
    out = [f"m{m['id']}" for m in mems] + [f"c:{c['agent']}:{c['session_id']}" for c in convs] + list(ids)
    out = list(dict.fromkeys(out))[:40]
    if out or kind == "context":
        emit(kind, None, text, conv=",".join(out), agent=agent)


def migrate(con: sqlite3.Connection):
    con.execute("""CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
                   kind TEXT NOT NULL, memory_id INTEGER, conv TEXT, text TEXT, agent TEXT)""")
    con.execute("""CREATE TABLE IF NOT EXISTS digests (agent TEXT NOT NULL, session_id TEXT NOT NULL,
                   digested_turns INTEGER NOT NULL DEFAULT 0, summary TEXT, project TEXT, updated_at REAL,
                   digested_by TEXT, embedding BLOB, embed_model TEXT, PRIMARY KEY(agent, session_id))""")
    cols = {r[1] for r in con.execute("PRAGMA table_info(memories)")}
    for col, ddl in (("tier", "TEXT NOT NULL DEFAULT 'long'"), ("expires_at", "REAL"), ("origin", "TEXT"),
                     ("confidence", "REAL"), ("reinforced", "INTEGER NOT NULL DEFAULT 0")):
        if col not in cols:
            con.execute(f"ALTER TABLE memories ADD COLUMN {col} {ddl}")
    con.execute("UPDATE memories SET tier='learned' WHERE type='lesson' AND tier!='learned'")
    con.execute("UPDATE memories SET tier='short' WHERE type='note' AND tier!='short'")
    con.commit()


def note(content: str, project: str | None = None, ttl_hours: int | None = None, importance: int = 3) -> dict:
    """Short-term working note: expires automatically unless it keeps being used."""
    res = remember(content, "note", project, importance)
    if res.get("ok"):
        exp = now() + 3600 * (ttl_hours or NOTE_TTL_HOURS)
        with _DB_LOCK:
            db().execute("UPDATE memories SET tier='short', expires_at=? WHERE id=?", (exp, res["id"]))
            db().commit()
        res["expires"] = datetime.fromtimestamp(exp).strftime("%Y-%m-%d %H:%M")
    return res


def learn(lesson: str, when: str | None = None, project: str | None = None, evidence: str | None = None,
          confirm_id: int | None = None, importance: int = 4) -> dict:
    """Record or reinforce a learned lesson ("when X, do Y")."""
    text = lesson.strip()
    if when:
        text = f"เมื่อ {when.strip()}: {text}"
    if contains_secret(text):
        return {"ok": False, "error": "refused: looks like a secret"}
    con, t = db(), now()
    with _DB_LOCK:
        if confirm_id:
            row = con.execute("SELECT * FROM memories WHERE id=? AND type='lesson'", (confirm_id,)).fetchone()
            if not row:
                return {"ok": False, "error": f"lesson {confirm_id} not found"}
            v = _embed_one(text)
            con.execute("""UPDATE memories SET content=?, hash=?, status='active', confidence=MAX(COALESCE(confidence,0),0.6),
                           reinforced=reinforced+1, updated_at=?, importance=?, embedding=?, embed_model=?, scope=?,
                           note=COALESCE(note,'')||? WHERE id=?""",
                        (text, text_hash(text), t, importance, to_blob(v) if v is not None else None,
                         MODEL_NAME if v is not None else None, scope_of(project) if project else row["scope"],
                         f"\n[{iso(t)}] confirmed by {AGENT}" + (f": {evidence}" if evidence else ""), confirm_id))
            con.commit()
            emit("confirm", confirm_id, text)
            return {"ok": True, "id": confirm_id, "action": "candidate_confirmed"}
        v = _embed_one(text)
        if v is not None:
            rows = con.execute("SELECT id, embedding, confidence FROM memories WHERE type='lesson' AND status IN ('active','candidate') "
                               "AND embedding IS NOT NULL AND embed_model=?", (MODEL_NAME,)).fetchall()
            best, bs = None, 0.0
            for r in rows:
                s = float(from_blob(r["embedding"]) @ v)
                if s > bs:
                    best, bs = r, s
            if best is not None and bs >= LESSON_SIM:
                conf = min(1.0, (best["confidence"] or 0.5) + 0.15)
                con.execute("""UPDATE memories SET confidence=?, reinforced=reinforced+1, updated_at=?, status='active',
                               importance=MAX(importance,?), note=COALESCE(note,'')||? WHERE id=?""",
                            (conf, t, importance, f"\n[{iso(t)}] reinforced by {AGENT}" + (f": {evidence}" if evidence else ""), best["id"]))
                con.commit()
                emit("reinforce", best["id"], f"{round(conf * 100)}% · {text}")
                return {"ok": True, "id": best["id"], "action": "reinforced", "confidence": round(conf, 2), "similarity": round(bs, 3)}
    res = remember(text, "lesson", project, importance)
    if res.get("ok"):
        with _DB_LOCK:
            con.execute("UPDATE memories SET tier='learned', confidence=COALESCE(confidence,0.6), note=? WHERE id=?",
                        (f"[{iso(t)}] learned by {AGENT}" + (f": {evidence}" if evidence else ""), res["id"]))
            con.commit()
    return res


def promote(memory_id: int, type_: str = "fact", importance: int | None = None) -> dict:
    """Move a short-term note into long-term memory."""
    type_ = type_ if type_ in TYPES and type_ not in ("note", "lesson") else "fact"
    with _DB_LOCK:
        n = db().execute("UPDATE memories SET type=?, tier='long', expires_at=NULL, importance=COALESCE(?,importance), updated_at=? "
                         "WHERE id=? AND status='active'", (type_, importance, now(), memory_id)).rowcount
        db().commit()
    return {"ok": bool(n), "id": memory_id, "tier": "long"}


def consolidate() -> dict:
    """'Sleep' cycle: expire short-term notes (promote the ones used often) and find lesson candidates in new chats."""
    con, t, rep = db(), now(), {"expired": 0, "auto_promoted": 0, "lesson_candidates": 0}
    try:
        rep["merged_project_aliases"] = apply_project_aliases()
    except Exception as e:
        log("alias merge failed", e)
    with _DB_LOCK:
        for r in con.execute("SELECT id, access_count FROM memories WHERE status='active' AND type='note' AND expires_at IS NOT NULL AND expires_at < ?", (t,)).fetchall():
            if r["access_count"] >= 3:
                con.execute("UPDATE memories SET type='fact', tier='long', expires_at=NULL, note=COALESCE(note,'')||? WHERE id=?",
                            (f"\n[{iso(t)}] auto-promoted from short-term (used {r['access_count']}x)", r["id"]))
                rep["auto_promoted"] += 1
            else:
                con.execute("UPDATE memories SET status='expired', updated_at=? WHERE id=?", (t, r["id"]))
                rep["expired"] += 1
        last = int((con.execute("SELECT v FROM meta WHERE k='lesson_scan_turn'").fetchone() or [0])[0])
        rows = con.execute("SELECT * FROM turns WHERE id > ? AND turn_index > 0 ORDER BY id LIMIT 2000", (last,)).fetchall()
        for r in rows:
            u = (r["user_text"] or "").strip()
            if 2 <= len(u) <= 600 and CORRECTION_RE.search(u[:200]) and "[REDACTED]" not in u:
                prev = con.execute("SELECT answer_text FROM turns WHERE agent=? AND session_id=? AND turn_index=?",
                                   (r["agent"], r["session_id"], r["turn_index"] - 1)).fetchone()
                ctx = re.sub(r"\s+", " ", (prev["answer_text"] if prev else ""))[:160]
                content = f"[รอยืนยัน] ผู้ใช้แก้/สั่งไว้ในแชต \"{r['title'] or r['session_id']}\": \"{u[:240]}\"" + (f" — หลังจาก AI ตอบว่า: {ctx}…" if ctx else "")
                h = text_hash(content)
                if not con.execute("SELECT 1 FROM memories WHERE hash=?", (h,)).fetchone():
                    con.execute("""INSERT INTO memories(content,type,scope,tags,importance,source,created_at,updated_at,hash,status,tier,confidence,note)
                                   VALUES (?,?,?,?,?,?,?,?,?,'candidate','learned',0.3,?)""",
                                (content, "lesson", f"project:{r['project']}" if r["project"] else "global", "auto", 3, "auto",
                                 r["ts"], r["ts"], h, f"from turn #{r['id']} ({r['agent']})"))
                    rep["lesson_candidates"] += 1
            last = r["id"]
        con.execute("INSERT OR REPLACE INTO meta VALUES ('lesson_scan_turn', ?)", (str(last),))
        con.execute("INSERT OR REPLACE INTO meta VALUES ('last_consolidate', ?)", (str(t),))
        con.commit()
    try:
        rep["todo_done_suggestions"] = scan_done_todos()
    except Exception as e:
        log("todo scan failed", e)
    return rep


# ----------------------------------------------------------------- housekeeping: archive old rows
ARCHIVE_HOURS = float(os.environ.get("BRAIN_ARCHIVE_HOURS", "12"))


def _archive_db():
    a = sqlite3.connect(HOME / "archive.db")
    a.execute("""CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY, content, type, scope, tags, importance, source,
                 created_at, updated_at, last_accessed, access_count, status, superseded_by, note, hash, embedding, embed_model,
                 tier, expires_at, confidence, reinforced, origin, archived_at REAL)""")
    a.execute("CREATE TABLE IF NOT EXISTS memory_entities (memory_id INTEGER, entity TEXT, archived_at REAL)")
    return a


def archive_old(hours: float | None = None) -> dict:
    """Move rejected / deleted / expired / superseded memories older than `hours` into archive.db (same folder).
    Rows that the evidence guard still points at are kept. Nothing is lost: `brain unarchive` brings them back."""
    hours = ARCHIVE_HOURS if hours is None else hours
    con, cutoff = db(), now() - hours * 3600
    with _DB_LOCK:
        keep = set()
        for t_, col in (("auto_digest_proposals", "memory_id"), ("knowledge_investigations", "memory_id"), ("grounded_claims", "memory_id")):
            if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (t_,)).fetchone():
                keep |= {r[0] for r in con.execute(f"SELECT {col} FROM {t_} WHERE {col} IS NOT NULL")}
        rows = [r for r in con.execute("SELECT * FROM memories WHERE status IN ('rejected','deleted','expired','superseded') AND updated_at < ?",
                                       (cutoff,)).fetchall() if r["id"] not in keep]
        if not rows:
            return {"archived": 0}
        cols = list(rows[0].keys())
        a = _archive_db()
        try:
            a.executemany(f"INSERT OR REPLACE INTO memories ({','.join(cols)}, archived_at) VALUES ({','.join('?' * len(cols))}, ?)",
                          [tuple(r[c] for c in cols) + (now(),) for r in rows])
            ids = [r["id"] for r in rows]
            ents = []
            for i in range(0, len(ids), 500):
                part = ids[i:i + 500]
                ents += con.execute(f"SELECT memory_id, entity FROM memory_entities WHERE memory_id IN ({','.join('?' * len(part))})", part).fetchall()
            a.executemany("INSERT INTO memory_entities VALUES (?,?,?)", [(e[0], e[1], now()) for e in ents])
            a.commit()
        finally:
            a.close()
        con.executemany("DELETE FROM memory_entities WHERE memory_id=?", [(i,) for i in ids])
        con.executemany("DELETE FROM memories WHERE id=?", [(i,) for i in ids])
        con.commit()
    by = {}
    for r in rows:
        by[r["status"]] = by.get(r["status"], 0) + 1
    log("archived old memories:", by)
    return {"archived": len(rows), "by_status": by}


def unarchive(ids: list[int] | None = None) -> int:
    """Bring archived memories back (all of them when ids is None)."""
    if not (HOME / "archive.db").exists():
        return 0
    a = _archive_db()
    a.row_factory = sqlite3.Row
    try:
        q = "SELECT * FROM memories" + (f" WHERE id IN ({','.join('?' * len(ids))})" if ids else "")
        rows = a.execute(q, ids or []).fetchall()
        if not rows:
            return 0
        cols = [c for c in rows[0].keys() if c != "archived_at"]
        con = db()
        with _DB_LOCK:
            con.executemany(f"INSERT OR IGNORE INTO memories ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                            [tuple(r[c] for c in cols) for r in rows])
            got = [r["id"] for r in rows]
            for e in a.execute(f"SELECT memory_id, entity FROM memory_entities WHERE memory_id IN ({','.join('?' * len(got))})", got):
                con.execute("INSERT OR IGNORE INTO memory_entities VALUES (?,?)", (e[0], e[1]))
            con.commit()
        a.executemany("DELETE FROM memories WHERE id=?", [(i,) for i in got])
        a.executemany("DELETE FROM memory_entities WHERE memory_id=?", [(i,) for i in got])
        a.commit()
        return len(rows)
    finally:
        a.close()


# ----------------------------------------------------------------- open tasks that look finished
DONE_RE = re.compile(r"(เสร็จแล้ว|ทำแล้ว|เรียบร้อยแล้ว|แก้แล้ว|ปิดงาน|deploy\s*แล้ว|ส่งแล้ว|ใช้ได้แล้ว|ผ่านแล้ว|ขึ้นแล้ว|"
                     r"\bdone\b|\bfinished\b|\bfixed\b|\bcompleted\b|\bdeployed\b|\bresolved\b)", re.I)
_TOKEN_STOP = {"the", "and", "for", "with", "this", "that", "from", "เสร็จแล้ว", "ทำแล้ว"}


def _key_tokens(text: str) -> set:
    """Latin words / codes / numbers that identify a task (Acme, 401, Demo-42...)."""
    return {t.lower() for t in re.findall(r"[A-Za-z][A-Za-z0-9_\-]{2,}|\d{3,}", text or "")} - _TOKEN_STOP


def scan_done_todos(limit: int = 1500) -> int:
    """When a chat says something is done and clearly talks about an open task, suggest closing that task.
    Only a suggestion: the user confirms in the app (nothing is closed automatically)."""
    import numpy as np
    con = db()
    with _DB_LOCK:
        con.execute("""CREATE TABLE IF NOT EXISTS todo_suggestions (memory_id INTEGER PRIMARY KEY, turn_id INTEGER, sim REAL,
                       quote TEXT, conv TEXT, status TEXT NOT NULL DEFAULT 'pending', created_at REAL)""")
        last = int((con.execute("SELECT v FROM meta WHERE k='todo_scan_turn'").fetchone() or [0])[0])
        todos = con.execute("SELECT id, content, embedding, embed_model, created_at FROM memories WHERE status='active' AND type='todo'").fetchall()
        rows = con.execute("SELECT id, ts, title, session_id, user_text, answer_text, embedding, embed_model FROM turns WHERE id > ? ORDER BY id LIMIT ?",
                           (last, limit)).fetchall()
        done_ids = {r[0] for r in con.execute("SELECT memory_id FROM todo_suggestions")}
    new = 0
    tv = {t["id"]: from_blob(t["embedding"]) for t in todos if t["embedding"] and t["embed_model"] == MODEL_NAME}
    tk = {t["id"]: _key_tokens(t["content"]) for t in todos}
    for r in rows:
        last = r["id"]
        text = f"{r['user_text'] or ''}\n{(r['answer_text'] or '')[:1200]}"
        if not DONE_RE.search((r["user_text"] or "")[:600]):   # the user says it is done (AI replies say "passed" too often)
            continue
        toks = _key_tokens(text)
        rv = from_blob(r["embedding"]) if r["embedding"] and r["embed_model"] == MODEL_NAME else None
        best = None
        for t in todos:
            if t["id"] in done_ids or r["ts"] <= t["created_at"]:
                continue                      # only chats that happened after the task was written down
            overlap = len(tk[t["id"]] & toks)
            sim = float(np.dot(tv[t["id"]], rv)) if rv is not None and t["id"] in tv else 0.0
            has_vec = rv is not None and t["id"] in tv
            if (has_vec and overlap >= 2 and sim >= 0.80) or (not has_vec and overlap >= 3):
                score = sim + overlap * 0.02
                if not best or score > best[0]:
                    best = (score, t, sim)
        if best:
            ut = r["user_text"] or ""
            m = DONE_RE.search(ut)
            a, b = max(0, m.start() - 140), m.end() + 60
            quote = re.sub(r"\s+", " ", ut[a:b]).strip()[:240]
            with _DB_LOCK:
                con.execute("INSERT OR IGNORE INTO todo_suggestions VALUES (?,?,?,?,?,'pending',?)",
                            (best[1]["id"], r["id"], round(best[2], 3), quote, r["title"] or r["session_id"], now()))
                con.commit()
            done_ids.add(best[1]["id"])
            emit("todo_done", best[1]["id"], best[1]["content"][:160], agent="brain")
            new += 1
    with _DB_LOCK:
        con.execute("INSERT OR REPLACE INTO meta VALUES ('todo_scan_turn', ?)", (str(last),))
        con.commit()
    return new


def todo_suggestions() -> list[dict]:
    con = db()
    try:
        rows = con.execute("""SELECT s.*, m.content FROM todo_suggestions s JOIN memories m ON m.id=s.memory_id
                              WHERE s.status='pending' AND m.status='active' AND m.type='todo'""").fetchall()
    except sqlite3.OperationalError:
        return []
    return [{"id": r["memory_id"], "turn_id": r["turn_id"], "sim": r["sim"], "quote": r["quote"], "conv": r["conv"]} for r in rows]


def answer_todo_suggestion(memory_id: int, close: bool) -> dict:
    con = db()
    with _DB_LOCK:
        con.execute("UPDATE todo_suggestions SET status=? WHERE memory_id=?", ("closed" if close else "kept", memory_id))
        con.commit()
    return forget(memory_id, "done (confirmed from chat)") if close else {"ok": True, "kept": memory_id}


def import_seed_lessons():
    """One-time import of ~/.ai-brain/seed-lessons.json (list of {lesson, when, project, importance})."""
    f = HOME / "seed-lessons.json"
    if not f.exists():
        return
    try:
        items = json.loads(f.read_text(encoding="utf-8"))
        f.rename(f.with_suffix(".json.done"))
        for it in items:
            learn(it["lesson"], it.get("when"), it.get("project"), it.get("evidence"), importance=int(it.get("importance", 4)))
        log(f"imported {len(items)} seed lessons")
    except Exception as e:
        log("seed import failed", e)


def tier_counts() -> dict:
    con = db()
    with _DB_LOCK:
        st = con.execute("SELECT COUNT(*) FROM memories WHERE status='active' AND tier='short'").fetchone()[0]
        recent = con.execute("SELECT COUNT(*) FROM turns WHERE ts >= ?", (now() - SHORT_TERM_HOURS * 3600,)).fetchone()[0]
        lt = con.execute("SELECT COUNT(*) FROM memories WHERE status='active' AND tier='long'").fetchone()[0]
        arch = con.execute("SELECT COUNT(*) FROM turns WHERE ts < ?", (now() - SHORT_TERM_HOURS * 3600,)).fetchone()[0]
        le = con.execute("SELECT COUNT(*) FROM memories WHERE status='active' AND tier='learned'").fetchone()[0]
        cand = con.execute("SELECT COUNT(*) FROM memories WHERE status='candidate'").fetchone()[0]
    return {"short_notes": st, "short_turns": recent, "long_memories": lt, "long_archive_turns": arch,
            "lessons": le, "lesson_candidates": cand, "short_term_hours": SHORT_TERM_HOURS}


# ----------------------------------------------------------------- reflection: agents digest raw chats into knowledge
# The brain has no LLM of its own, so the agents that use it do the thinking: memory_reflect hands an agent the
# next undigested conversation, the agent writes a summary + facts/decisions/todos/lessons with memory_digest.
DIGEST_MIN_NEW_TURNS = 2
DIGEST_IDLE_MIN = 20


def pending_digests(limit: int = 20) -> list[dict]:
    con = db()
    with _DB_LOCK:
        rows = con.execute(f"""
            SELECT t.agent, t.session_id, MAX(t.title) title, COUNT(*) n, MAX(t.ts) last, MAX(t.project) project,
                   COALESCE(d.digested_turns, 0) done
            FROM turns t LEFT JOIN digests d ON d.agent=t.agent AND d.session_id=t.session_id
            GROUP BY t.agent, t.session_id
            HAVING n - done >= {DIGEST_MIN_NEW_TURNS} OR (n > done AND last < ?)
            ORDER BY last DESC LIMIT ?""", (now() - DIGEST_IDLE_MIN * 60, limit)).fetchall()
    return [{"agent": r["agent"], "conversation_id": r["session_id"], "title": r["title"], "turns": r["n"],
             "undigested": r["n"] - r["done"], "project": r["project"],
             "last": datetime.fromtimestamp(r["last"]).strftime("%Y-%m-%d %H:%M")} for r in rows]


def reflect(max_chars: int = 14000, conversation_id: str | None = None) -> dict:
    pend = pending_digests(50)
    if conversation_id:
        pend = [p for p in pend if p["conversation_id"] == conversation_id] or pend
    if not pend:
        return {"done": True, "message": "Nothing to digest. All conversations are already turned into knowledge."}
    p = pend[0]
    con = db()
    with _DB_LOCK:
        d = con.execute("SELECT * FROM digests WHERE agent=? AND session_id=?", (p["agent"], p["conversation_id"])).fetchone()
        start = d["digested_turns"] if d else 0
        rows = con.execute("SELECT * FROM turns WHERE agent=? AND session_id=? AND turn_index>=? ORDER BY turn_index",
                           (p["agent"], p["conversation_id"], start)).fetchall()
        known = con.execute("SELECT id, type, scope, content FROM memories WHERE status='active' AND type!='note' "
                            "ORDER BY updated_at DESC LIMIT 60").fetchall()
    parts, used, last = [], 0, start - 1
    for r in rows:
        chunk = f"\n### turn {r['turn_index']} ({datetime.fromtimestamp(r['ts']).strftime('%m-%d %H:%M')})\nUSER: {r['user_text'][:1200]}\nAI: {r['answer_text'][-1600:]}\n"
        if used + len(chunk) > max_chars and parts:
            break
        parts.append(chunk); used += len(chunk); last = r["turn_index"]
    return {
        "conversation_id": p["conversation_id"], "agent": p["agent"], "title": p["title"], "project": p["project"],
        "turns_in_this_batch": f"{start}..{last} of {p['turns'] - 1}", "through_turn": last,
        "previous_summary": d["summary"] if d else None,
        "transcript": "".join(parts),
        "already_known_memories": [f"#{k['id']} [{k['type']}|{k['scope']}] {k['content'][:160]}" for k in known],
        "remaining_conversations_to_digest": len(pend) - 1,
        "instructions": (
            "Read the transcript and call memory_digest ONCE with: conversation_id, through_turn, "
            "summary (3-6 sentences in Thai: goal, what was done, outcome, what is still open — merge with previous_summary), "
            "and only NEW durable items not already in already_known_memories: facts, decisions (with why), todos (still open), "
            "lessons ('when X, do Y' learned from mistakes or user corrections), preferences (about the user). "
            "Each item one self-contained sentence. Skip chit-chat, secrets and temporary state. "
            "Use project = the repo/system name the conversation is about (e.g. acme-shuttle or demo-forklift) or null for general. Then continue with the next conversation if asked."),
    }


def digest(conversation_id: str, summary: str, through_turn: int | None = None, project: str | None = None,
           facts: list[str] | None = None, decisions: list[str] | None = None, todos: list[str] | None = None,
           lessons: list[str] | None = None, preferences: list[str] | None = None, agent: str | None = None) -> dict:
    con = db()
    with _DB_LOCK:
        r = con.execute("SELECT agent, MAX(turn_index) mx, MAX(title) title FROM turns WHERE session_id=? "
                        + ("AND agent=? " if agent else "") + "GROUP BY agent ORDER BY MAX(ts) DESC LIMIT 1",
                        (conversation_id, agent) if agent else (conversation_id,)).fetchone()
    if not r:
        return {"ok": False, "error": f"conversation {conversation_id} not found"}
    ag, mx, title = r["agent"], r["mx"], r["title"]
    upto = mx if through_turn is None else min(int(through_turn), mx)
    proj = norm_project(project)
    saved = {"facts": [], "decisions": [], "todos": [], "lessons": [], "preferences": []}
    _CTX.conv = f"c:{ag}:{conversation_id}"

    def keep(kind, items, type_, imp):
        for it in items or []:
            it = (it or "").strip()
            if len(it) < 8:
                continue
            res = learn(it, project=proj, evidence=f"digest of '{title}'") if type_ == "lesson" else \
                remember(it, type_, None if type_ == "preference" else proj, imp, source=f"digest:{AGENT}")
            if res.get("ok"):
                with _DB_LOCK:
                    con.execute("UPDATE memories SET origin=COALESCE(origin,?) WHERE id=?", (f"{ag}:{conversation_id}", res["id"]))
                    con.commit()
                saved[kind].append(res["id"])

    keep("facts", facts, "fact", 3)
    keep("decisions", decisions, "decision", 4)
    keep("todos", todos, "todo", 4)
    keep("lessons", lessons, "lesson", 4)
    keep("preferences", preferences, "preference", 4)
    _CTX.conv = None
    summary = redact(summary.strip())
    v = _embed_one(f"{title}\n{summary}")
    with _DB_LOCK:
        con.execute("""INSERT INTO digests(agent, session_id, digested_turns, summary, project, updated_at, digested_by, embedding, embed_model)
                       VALUES (?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(agent, session_id) DO UPDATE SET digested_turns=excluded.digested_turns, summary=excluded.summary,
                       project=COALESCE(excluded.project, digests.project), updated_at=excluded.updated_at, digested_by=excluded.digested_by,
                       embedding=excluded.embedding, embed_model=excluded.embed_model""",
                    (ag, conversation_id, upto + 1, summary, proj, now(), AGENT,
                     to_blob(v) if v is not None else None, MODEL_NAME if v is not None else None))
        if proj:
            con.execute("UPDATE turns SET project=? WHERE agent=? AND session_id=? AND project IS NULL", (proj, ag, conversation_id))
        con.commit()
    left = len(pending_digests(50))
    emit("digest", None, f"{title}: {summary[:200]}", conv=f"c:{ag}:{conversation_id}")
    return {"ok": True, "conversation_id": conversation_id, "digested_through_turn": upto, "saved": saved,
            "remaining_conversations_to_digest": left,
            "hint": "Call memory_reflect again to digest the next one." if left else "All conversations digested."}


# ----------------------------------------------------------------- local thinker (free LLM on this PC via Ollama)
# With BRAIN_LLM=ollama:<model> in config.env, the brain service thinks on its own in the background:
# digests raw conversations into summaries/facts/decisions/todos/lessons and reviews lesson candidates.
BRAIN_LLM = os.environ.get("BRAIN_LLM", "").strip()
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
if not OLLAMA_URL.startswith("http"):
    OLLAMA_URL = "http://" + OLLAMA_URL
THINK_EVERY_MIN = float(os.environ.get("BRAIN_THINK_EVERY_MIN", "3"))
THINK_PAUSE_SEC = float(os.environ.get("BRAIN_THINK_PAUSE_SEC", "30"))
THINKER = {"conv": None, "model": None, "state": "off", "last": None, "doing": None, "digested": 0, "reviewed": 0, "errors": 0, "last_error": None}

DIGEST_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "project": {"type": "string"},
        "facts": {"type": "array", "items": {"type": "string"}},
        "decisions": {"type": "array", "items": {"type": "string"}},
        "todos": {"type": "array", "items": {"type": "string"}},
        "lessons": {"type": "array", "items": {"type": "string"}},
        "preferences": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "project", "facts", "decisions", "todos", "lessons", "preferences"],
}
REVIEW_SCHEMA = {
    "type": "object",
    "properties": {"is_lesson": {"type": "boolean"}, "rule": {"type": "string"}},
    "required": ["is_lesson", "rule"],
}


def llm_model() -> str | None:
    return BRAIN_LLM.split(":", 1)[1] if BRAIN_LLM.lower().startswith("ollama:") else None


def ollama_chat(messages: list[dict], schema: dict | None = None, timeout: int = 600) -> str:
    import urllib.request

    if "qwen3" in (llm_model() or "") and messages and messages[0]["role"] == "system":
        messages = [{"role": "system", "content": messages[0]["content"] + " /no_think"}] + messages[1:]
    body = {"model": llm_model(), "messages": messages, "stream": False, "think": False, "keep_alive": "15m",
            "options": {"temperature": 0.2, "num_ctx": 8192}}
    if schema:
        body["format"] = schema
    req = urllib.request.Request(OLLAMA_URL + "/api/chat", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read().decode())
    return (out.get("message") or {}).get("content", "")


def _ollama_exe() -> str | None:
    import shutil
    for c in (shutil.which("ollama"), os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Ollama", "ollama.exe"),
              os.path.join(os.environ.get("ProgramFiles", ""), "Ollama", "ollama.exe")):
        if c and os.path.exists(c):
            return c
    return None


def _ollama_models() -> list[str] | None:
    import urllib.request
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=3) as r:
            return [m.get("name", "") for m in json.loads(r.read().decode()).get("models", [])]
    except Exception:
        return None


_HEAL = {"serve": 0.0, "pull": 0.0}


def ollama_heal():
    """Self-repair: start Ollama if installed but not running; pull the model if it is missing."""
    exe = _ollama_exe()
    models = _ollama_models()
    flags = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    if os.name == "nt":
        flags["creationflags"] = 0x00000008 | 0x00000200 | 0x08000000  # detached, new group, no window
    if models is None:
        if not exe:
            THINKER["state"] = "ยังไม่ได้ติดตั้ง Ollama"
            return
        THINKER["state"] = "กำลังเปิด Ollama"
        if now() - _HEAL["serve"] > 300:
            _HEAL["serve"] = now()
            try:
                subprocess.Popen([exe, "serve"], **flags); log("started ollama serve")
            except Exception as e:
                THINKER["last_error"] = f"start ollama: {e}"[:200]
        return
    m = llm_model()
    if not any(n == m or n == m + ":latest" for n in models):
        THINKER["state"] = f"กำลังดาวน์โหลดโมเดล {m}"
        if exe and now() - _HEAL["pull"] > 1800:
            _HEAL["pull"] = now()
            try:
                subprocess.Popen([exe, "pull", m], **flags); log("pulling", m)
            except Exception as e:
                THINKER["last_error"] = f"pull: {e}"[:200]


def ollama_ok() -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=3) as r:
            names = [m.get("name", "") for m in json.loads(r.read().decode()).get("models", [])]
        m = llm_model()
        return any(n == m or n.split(":")[0] == m or n == m + ":latest" for n in names)
    except Exception:
        return False


def _json_loose(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    a, b = text.find("{"), text.rfind("}")
    return json.loads(text[a:b + 1] if a >= 0 else text)


PROJECT_ALIASES = PROJECTS.get("aliases", {})
if "BRAIN_PROJECT_ALIASES" in os.environ:
    PROJECT_ALIASES = dict(x.split("=", 1) for x in os.environ["BRAIN_PROJECT_ALIASES"].split(",") if "=" in x)


def canonical_project(name: str | None, fallback: str | None = None) -> str | None:
    """Map a model-invented project name onto an existing project so knowledge does not split."""
    p = norm_project(name) if name else None
    if not p:
        return norm_project(fallback) if fallback else None
    if p in PROJECT_ALIASES:
        return PROJECT_ALIASES[p]
    known = [r[0][8:] for r in db().execute("SELECT DISTINCT scope FROM memories WHERE scope LIKE 'project:%' AND status='active'")]
    if p in known:
        return p
    toks = set(re.split(r"[-_ ]+", p)) - {"system", "platform", "project", "web", "site", "uat", "app"}
    best, score = None, 0
    for k in known:
        kt = set(re.split(r"[-_ ]+", k))
        sc = len(toks & kt)
        if sc > score:
            best, score = k, sc
    return best if score else (norm_project(fallback) if fallback else p)


def apply_project_aliases() -> int:
    n = 0
    with _DB_LOCK:
        for a, b in PROJECT_ALIASES.items():
            n += db().execute("UPDATE memories SET scope=? WHERE scope=?", (f"project:{b}", f"project:{a}")).rowcount
            db().execute("UPDATE turns SET project=? WHERE project=?", (b, a))
            db().execute("UPDATE digests SET project=? WHERE project=?", (b, a))
        db().commit()
    return n


FILE_SCHEMA = {"type": "object", "properties": {"summary": {"type": "string"}, "project": {"type": "string"},
               "facts": {"type": "array", "items": {"type": "string"}}}, "required": ["summary", "project", "facts"]}


def redigest_empty_documents():
    """Documents digested before the guard accepted lightly cleaned document facts saved nothing.
    Once, let those files be digested again under the current rules (the source chunks are untouched)."""
    con = db()
    with _DB_LOCK:
        if con.execute("SELECT 1 FROM meta WHERE k='redigest_docs_v5'").fetchone():
            return 0
        # The first sentence-pick run (28 Nov 2026) accepted headings and half-cut lines from documents: drop them.
        bad = [r[0] for r in con.execute("SELECT id FROM memories WHERE origin LIKE 'file:%' AND status='active' AND created_at BETWEEN 1795849200 AND 1795852800")]
        if bad:
            q = ','.join('?' * len(bad))
            con.execute(f"UPDATE memories SET status='deleted', updated_at=? WHERE id IN ({q})", (now(), *bad))
            if con.execute("SELECT 1 FROM sqlite_master WHERE name='auto_digest_proposals'").fetchone():
                con.execute(f"UPDATE auto_digest_proposals SET status='rejected' WHERE memory_id IN ({q})", bad)
        has_props = con.execute("SELECT 1 FROM sqlite_master WHERE name='auto_digest_proposals'").fetchone()
        n = 0
        for (sid,) in con.execute("SELECT session_id FROM digests WHERE agent='file'").fetchall():
            ok = con.execute("SELECT COUNT(*) FROM auto_digest_proposals WHERE origin=? AND status IN ('accepted','approved','resolved')",
                             (f"file:{sid}",)).fetchone()[0] if has_props else 0
            mem = con.execute("SELECT COUNT(*) FROM memories WHERE origin=? AND status='active'", (f"file:{sid}",)).fetchone()[0]
            if not ok and not mem:
                con.execute("DELETE FROM digests WHERE agent='file' AND session_id=?", (sid,))
                n += 1
        con.execute("INSERT OR REPLACE INTO meta VALUES ('redigest_docs_v5', ?)", (str(now()),))
        con.commit()
    if n:
        log("documents queued to be digested again:", n)
    return n


def cleanup_file_digests_v1():
    """Version 1 digested files chunk by chunk and invented preferences/lessons from spreadsheets: undo that once."""
    con = db()
    with _DB_LOCK:
        if con.execute("SELECT 1 FROM meta WHERE k='file_digest_v2'").fetchone():
            return
        n = con.execute("UPDATE memories SET status='deleted', updated_at=? WHERE origin LIKE 'file:%' AND status IN ('active','candidate')",
                        (now(),)).rowcount
        con.execute("DELETE FROM digests WHERE agent='file'")
        con.execute("INSERT OR REPLACE INTO meta VALUES ('file_digest_v2', ?)", (str(now()),))
        con.commit()
    if n:
        log("removed", n, "memories guessed from file chunks (v1)")


def think_digest_file(p: dict) -> bool:
    """A dropped file is read ONCE: a summary + a few key facts from a sample. Its chunks stay searchable as-is."""
    con = db()
    sid = p["conversation_id"]
    with _DB_LOCK:
        rows = con.execute("SELECT turn_index, answer_text FROM turns WHERE agent='file' AND session_id=? ORDER BY turn_index", (sid,)).fetchall()
    if not rows:
        return False
    title = (p["title"] or sid).replace("📄 ", "")
    sheet = title.lower().endswith((".xlsx", ".xlsm", ".csv", ".tsv"))
    n, budget = len(rows), 6500
    pick = list(range(min(3, n))) + [round(i * (n - 1) / 4) for i in range(1, 5)]
    sample, used = [], 0
    for i in dict.fromkeys(pick):
        t = rows[i]["answer_text"][:1400 if not sheet else 900]
        if used + len(t) > budget:
            break
        sample.append(f"[ส่วน {i + 1}/{n}]\n{t}"); used += len(t)
    THINKER["doing"] = f"อ่านไฟล์: {title}"
    THINKER["conv"] = f"c:file:{sid}"
    emit("thinking", None, p["title"], conv=THINKER["conv"], agent=f"local:{llm_model()}")
    projects = sorted({row[0][8:] for row in con.execute("SELECT DISTINCT scope FROM memories WHERE scope LIKE 'project:%'")})
    sys_p = ("คุณอ่านไฟล์เอกสารที่ผู้ใช้ส่งเข้าความจำ แล้วสรุปเป็นภาษาไทยเท่านั้น ตอบ JSON ตาม schema. "
             "summary: 2-4 ประโยค บอกว่าไฟล์นี้คืออะไร เนื้อหาเกี่ยวกับอะไร ช่วงเวลา/ขอบเขต และมีข้อมูลอะไรให้ค้นได้. "
             + ("ไฟล์นี้เป็นตารางข้อมูล: facts ใส่ได้ไม่เกิน 2 ข้อ เฉพาะตัวเลขสรุปที่เขียนไว้ชัดในไฟล์ (เช่น ยอดรวม) ห้ามเดาความหมายคอลัมน์ ห้ามคาดเดาความต้องการของผู้ใช้. "
                if sheet else "facts: ไม่เกิน 5 ข้อ ข้อมูลสำคัญที่น่าจะถูกถามภายหลัง (ค่าตั้ง ตัวเลข ชื่อ ข้อกำหนด) ที่เขียนไว้ในไฟล์จริง. ")
             + f"ทุกข้อขึ้นต้นด้วยชื่อไฟล์หรือเรื่องของเอกสาร. ห้ามเขียนเรื่องผู้ใช้ ห้ามใส่รหัสผ่าน. project: เลือกจาก {projects} หรือ '' ถ้าไม่แน่ใจ.")
    out = _json_loose(ollama_chat([{"role": "system", "content": sys_p},
                                   {"role": "user", "content": f"ชื่อไฟล์: {title}\nจำนวนส่วนทั้งหมด: {n}\n\nตัวอย่างเนื้อหา:\n" + "\n\n".join(sample)}],
                                  FILE_SCHEMA, timeout=600))
    facts = [x for x in (out.get("facts") or []) if isinstance(x, str) and len(x.strip()) >= 20][:2 if sheet else 5]
    global AGENT
    prev_agent, AGENT = AGENT, f"local:{llm_model()}"
    try:
        digest(sid, str(out.get("summary", ""))[:1200] or title, n - 1, canonical_project(out.get("project")), facts, agent="file")
    finally:
        AGENT = prev_agent
    THINKER["digested"] += 1
    return True


def think_digest_one() -> bool:
    pend = pending_digests(50)
    if pend and pend[0]["agent"] == "file":
        return think_digest_file(pend[0])
    r = reflect(max_chars=9000)
    if r.get("done"):
        return False
    if r["agent"] == "file":           # reflect picked a file anyway: use the one-pass reader
        return think_digest_file(next(p for p in pend if p["conversation_id"] == r["conversation_id"]))
    THINKER["doing"] = f"ย่อยแชต: {r['title']}"
    THINKER["conv"] = f"c:{r['agent']}:{r['conversation_id']}"
    emit("thinking", None, r["title"], conv=THINKER["conv"], agent=f"local:{llm_model()}")
    projects = sorted({row[0][8:] for row in db().execute("SELECT DISTINCT scope FROM memories WHERE scope LIKE 'project:%'")})
    known = "\n".join(r["already_known_memories"][:40])
    sys_p = ("คุณคือส่วนความคิดของ 'Shared Brain' ความจำร่วมของผู้ใช้กับ AI. งานของคุณคืออ่านบทสนทนาแล้วสกัดความรู้ที่ใช้ซ้ำได้. "
             "ตอบเป็น JSON ตาม schema เท่านั้น เขียนภาษาไทย (คำเทคนิค/ชื่อเฉพาะใช้อังกฤษได้). "
             "summary: 3-6 ประโยค บอกเป้าหมาย สิ่งที่ทำ ผลลัพธ์ และสิ่งที่ยังค้าง (รวมกับสรุปเดิมถ้ามี). "
             "facts/decisions/todos/lessons/preferences: ใส่เฉพาะของใหม่ที่ไม่ซ้ำกับรายการที่รู้แล้ว แต่ละข้อเป็นประโยคเดียวที่เข้าใจได้โดยไม่ต้องอ่านแชต. "
             "ทุกข้อต้องระบุชื่อระบบ/สิ่งที่พูดถึงให้ชัด ห้ามเขียนลอย ๆ เช่น 'สรุปจุดที่ควรทำต่อ'. "
             "decisions ต้องมีเหตุผล. todos เฉพาะงานที่ยังไม่เสร็จ ณ ตอนจบบทสนทนา (ถ้าภายหลังผู้ใช้บอกว่าเสร็จแล้ว ห้ามใส่). lessons เขียนแบบ 'เมื่อ ... ให้ ...' จากความผิดพลาดหรือตอนที่ผู้ใช้แก้ AI. "
             "preferences คือสิ่งที่ผู้ใช้ชอบ/ไม่ชอบ. ห้ามใส่รหัสผ่าน token หรือข้อมูลส่วนตัว. ถ้าไม่มีให้ใส่ array ว่าง. "
             f"project: เลือกจาก {projects} หรือชื่อสั้นภาษาอังกฤษตัวเล็กคั่นด้วย - หรือ '' ถ้าเป็นเรื่องทั่วไป.")
    if r["agent"] == "file":
        sys_p += (" ข้อความนี้คือเนื้อหาจากไฟล์เอกสารที่ผู้ใช้ส่งให้สมอง (ไม่ใช่บทสนทนา): summary ให้บอกว่าเอกสารนี้คืออะไร เกี่ยวกับอะไร ประเด็นสำคัญ. "
                  "facts ให้ดึงข้อมูลสำคัญที่น่าจะถูกถามภายหลัง (ตัวเลข ชื่อ ค่าตั้ง ข้อกำหนด) และขึ้นต้นด้วยชื่อไฟล์หรือหัวข้อเอกสาร. "
                  "todos/lessons/preferences ให้เป็น array ว่าง เว้นแต่เอกสารเขียนไว้ชัดว่าเป็นงานของผู้ใช้.")
    user_p = (f"ชื่อแชต: {r['title']}\nproject เดิม: {r['project'] or '-'}\nสรุปเดิม: {r['previous_summary'] or '-'}\n\n"
              f"สิ่งที่รู้แล้ว (ห้ามซ้ำ):\n{known}\n\nบทสนทนา (turn {r['turns_in_this_batch']}):\n{r['transcript']}")
    out = _json_loose(ollama_chat([{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}], DIGEST_SCHEMA))
    clip = lambda xs: [x for x in (xs or []) if isinstance(x, str) and len(x.strip()) >= 20][:6]
    total = int(str(r["turns_in_this_batch"]).split(" of ")[-1])
    partial = r["through_turn"] < total          # more of this conversation still to come
    proj = canonical_project(out.get("project"), r["project"])
    global AGENT
    prev_agent, AGENT = AGENT, f"local:{llm_model()}"
    try:
        res = digest(r["conversation_id"], str(out.get("summary", ""))[:1500] or r["title"], r["through_turn"],
                     proj, clip(out.get("facts")), clip(out.get("decisions")),
                     [] if partial else clip(out.get("todos")), clip(out.get("lessons")), clip(out.get("preferences")), agent=r["agent"])
        with _DB_LOCK:   # knowledge from the small local model starts with lower confidence
            for lid in (res.get("saved") or {}).get("lessons", []):
                db().execute("UPDATE memories SET confidence=MIN(confidence,0.45) WHERE id=? AND reinforced=0", (lid,))
            db().commit()
    finally:
        AGENT = prev_agent
    THINKER["digested"] += 1
    return True


def think_review_candidate() -> bool:
    con = db()
    with _DB_LOCK:
        c = con.execute("SELECT * FROM memories WHERE status='candidate' ORDER BY created_at LIMIT 1").fetchone()
    if not c:
        return False
    THINKER["doing"] = "ตรวจบทเรียนที่รอยืนยัน"
    out = _json_loose(ollama_chat([
        {"role": "system", "content": "คุณตรวจว่าเหตุการณ์ที่ผู้ใช้แก้ AI เป็นบทเรียนที่ใช้ซ้ำได้หรือไม่. ตอบ JSON เท่านั้น. "
                                      "is_lesson=true เฉพาะเมื่อสรุปเป็นกฎทั่วไปได้ชัด. rule เขียนภาษาไทยรูปแบบ 'เมื่อ ... ให้ ...' หนึ่งประโยค (ว่างได้ถ้า false)."},
        {"role": "user", "content": c["content"]}], REVIEW_SCHEMA, timeout=300))
    global AGENT
    prev_agent, AGENT = AGENT, f"local:{llm_model()}"
    try:
        if out.get("is_lesson") and len(str(out.get("rule", ""))) > 10:
            learn(str(out["rule"])[:400], confirm_id=c["id"], evidence="reviewed by local model", importance=3)
            with _DB_LOCK:
                con.execute("UPDATE memories SET confidence=0.5 WHERE id=? AND reinforced<=1", (c["id"],)); con.commit()
        else:
            with _DB_LOCK:
                con.execute("UPDATE memories SET status='rejected', updated_at=? WHERE id=?", (now(), c["id"])); con.commit()
    finally:
        AGENT = prev_agent
    THINKER["reviewed"] += 1
    return True


def ask_brain(question: str) -> dict:
    """Answer a question from memory with the LOCAL model (no cloud credits). Returns answer + cited ids."""
    if is_paused():
        mems = recall(question, None, k=8, all_projects=True)
        return {"answer": None, "hits": [f"m{m['id']}" for m in mems], "memories": mems, "note": "brain is paused (game mode)"}
    mems = recall(question, None, k=8, all_projects=True)
    convs = search_conversations(question, k=3)
    ctx = "\n".join(f"[#{m['id']}] ({m['type']}, {m['scope']}) {m['content'][:400]}" for m in mems)
    ctx += "\n" + "\n".join(f"[chat {c['session_id'][:8]}] {c['conversation']}: Q: {c['user'][:200]} A: {c['answer'][:300]}" for c in convs)
    hits = [f"m{m['id']}" for m in mems]
    if not (llm_model() and ollama_ok()):
        return {"answer": None, "hits": hits, "memories": mems, "note": "local model not available - showing matches only"}
    try:
      out = ollama_chat([
        {"role": "system", "content": "คุณคือสมองความจำของผู้ใช้ ตอบคำถามจากความจำที่ให้มาเท่านั้น เป็นภาษาเดียวกับคำถาม กระชับ 2-5 ประโยค "
                                      "อ้างอิงหมายเลขความจำแบบ [#12] ทุกครั้งที่ใช้ ถ้าความจำไม่พอให้บอกตรง ๆ ว่ายังไม่รู้"},
        {"role": "user", "content": f"ความจำที่เกี่ยวข้อง:\n{ctx}\n\nคำถาม: {question}"}], timeout=300)
    except Exception as e:
        return {"answer": None, "hits": hits, "memories": mems, "note": f"local model error: {e}"}
    out = re.sub(r"<think>.*?</think>", "", out, flags=re.S).split("</think>")[-1].strip()
    cited = [f"m{x}" for x in re.findall(r"#(\d+)", out)]
    return {"answer": out, "hits": list(dict.fromkeys(cited + hits)), "cited": cited, "memories": mems}


# ----------------------------------------------------------------- local agent (chat with your brain, runs on this PC)
AGENT_TOOLS = [
    {"type": "function", "function": {"name": "search_memory", "description": "ค้นความจำระยะยาว (ข้อเท็จจริง การตัดสินใจ งานค้าง บทเรียน ความชอบ) ด้วยความหมาย",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "type": {"type": "string", "description": "optional: fact|decision|todo|lesson|preference|howto|bug"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "search_chats", "description": "ค้นบทสนทนาเก่าทั้งหมด (Codex, Claude, ChatGPT) และเนื้อหาในไฟล์/เอกสารที่ผู้ใช้โยนเข้าสมอง ได้ snippet + conversation_id",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "days": {"type": "integer", "description": "optional: เฉพาะ N วันล่าสุด"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "list_files", "description": "รายการไฟล์/เอกสาร/ไฟล์ export แชต ที่ผู้ใช้โยนเข้าสมอง พร้อม conversation_id สำหรับ read_chat",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "read_chat", "description": "อ่านข้อความในบทสนทนาเก่า หรือเนื้อหาไฟล์ทีละส่วน ตาม conversation_id",
        "parameters": {"type": "object", "properties": {"conversation_id": {"type": "string"}, "from_turn": {"type": "integer"}}, "required": ["conversation_id"]}}},
    {"type": "function", "function": {"name": "list_items", "description": "แสดงรายการตามประเภท เช่น งานค้างทั้งหมด บทเรียนทั้งหมด",
        "parameters": {"type": "object", "properties": {"type": {"type": "string", "description": "todo|lesson|decision|fact|preference|howto|bug|episode"}, "project": {"type": "string"}}, "required": ["type"]}}},
    {"type": "function", "function": {"name": "recent_chats", "description": "รายการบทสนทนาล่าสุดพร้อมสรุป",
        "parameters": {"type": "object", "properties": {"days": {"type": "integer"}}, "required": []}}},
    {"type": "function", "function": {"name": "remember", "description": "บันทึกความจำใหม่ ใช้เฉพาะเมื่อผู้ใช้สั่งให้จำ",
        "parameters": {"type": "object", "properties": {"content": {"type": "string"}, "type": {"type": "string"}, "project": {"type": "string"}}, "required": ["content"]}}},
]
AGENT_SYSTEM = ("คุณคือ 'Brain Agent' ผู้ช่วยที่รันบนเครื่องของผู้ใช้ ตอบคำถามจากความจำร่วม (Shared Brain) ของผู้ใช้กับ AI. "
                "ใช้เครื่องมือค้นก่อนตอบทุกครั้งที่คำถามเกี่ยวกับงาน โปรเจกต์ หรือสิ่งที่เคยคุย. ตอบเป็นภาษาเดียวกับที่ผู้ใช้ถาม (ไทยหรืออังกฤษ) กระชับ เป็นข้อ ๆ เมื่อเหมาะสม. "
                "อ้างอิงความจำด้วย [#id] และบทสนทนาด้วย (แชต: ชื่อ). ถ้าหาไม่เจอให้บอกตรง ๆ ห้ามแต่งเอง. "
                "คำถามเกี่ยวกับเอกสาร/ไฟล์ที่ผู้ใช้ส่งมา ให้ใช้ search_chats หรือ list_files แล้ว read_chat. "
                "ใช้ชื่อโปรเจกต์ตามที่ระบุในหลักฐาน.")


def _agent_tool(name: str, args: dict) -> str:
    try:
        if name == "search_memory":
            res = recall(str(args.get("query", "")), None, k=8, types=[args["type"]] if args.get("type") else None, all_projects=True)
            emit_retrieval("recall", f"{args.get('query', '')} · {len(res)} items", res, agent="local-agent")
            return "\n".join(f"[#{r['id']}] ({r['type']}, {r['scope']}, {r['updated']}) {r['content'][:350]}" for r in res) or "ไม่พบ"
        if name == "search_chats":
            res = search_conversations(str(args.get("query", "")), k=5, days=args.get("days"))
            emit_retrieval("recall", f"Chats: {args.get('query', '')} · {len(res)} items", convs=res, agent="local-agent")
            return "\n".join(f"({'ไฟล์' if c['agent'] == 'file' else 'แชต ' + c['agent']}: {c['conversation']}) id={c['session_id']} turn {c['turn']} {c['date']}: Q: {c['user'][:200]} | A: {c['answer'][:350]}" for c in res) or "ไม่พบ"
        if name == "read_chat":
            g = get_conversation(str(args.get("conversation_id", "")), int(args.get("from_turn") or 0), 3)
            ag = db().execute("SELECT agent FROM turns WHERE session_id=? LIMIT 1", (str(args.get("conversation_id", "")),)).fetchone()
            if ag:
                emit_retrieval("read", f"Read: {(g.get('title') or '')[:80]}", ids=[f"c:{ag[0]}:{args.get('conversation_id')}"], agent="local-agent")
            return "\n".join(f"turn {t['turn']} {t['date']}\nUSER: {t['user'][:600]}\nAI: {t['answer'][-900:]}" for t in g["turns"]) or "ไม่พบบทสนทนา"
        if name == "list_items":
            proj = canonical_project(args.get("project")) if args.get("project") else None
            rows = list_memories(proj, args.get("type"), 25, all_scopes=not proj)
            emit_retrieval("recall", f"List {args.get('type')} · {len(rows)} items", rows, agent="local-agent")
            return "\n".join(f"[#{r['id']}] ({r['scope']}) {r['content'][:250]}" for r in rows) or "ไม่มีรายการ"
        if name == "list_files":
            return "\n".join(f"{f['date']} {f['name']} [{f['status']}] id={f['session_id'] or '-'}" for f in inbox_list(30)) or "ยังไม่มีไฟล์"
        if name == "recent_chats":
            return "\n".join(f"{r['date']} [{r['agent']}] {r['title']}: {(r.get('summary') or '')[:250]}" for r in recent_conversations(int(args.get("days") or 7), 12)) or "ไม่มี"
        if name == "remember":
            r = remember(str(args.get("content", "")), args.get("type") or "fact", canonical_project(args.get("project")) if args.get("project") else None, 3, source="local-agent")
            return json.dumps(r, ensure_ascii=False)
    except Exception as e:
        return f"error: {e}"
    return "unknown tool"


AGENT_ACTIVE = {"ts": 0.0}
_AGENT_T = {"tool_round": 9.0, "first_token": 6.0, "tps": 10.0, "answer_tokens": 220.0, "rounds": 1.6}


def _agent_timing() -> dict:
    if not _AGENT_T.get("_loaded"):
        try:
            row = db().execute("SELECT v FROM meta WHERE k='agent_timing'").fetchone()
            if row:
                _AGENT_T.update(json.loads(row[0]))
        except Exception:
            pass
        _AGENT_T["_loaded"] = True
    return _AGENT_T


def _agent_learn(**kw):
    t = _agent_timing()
    for k, v in kw.items():
        if v and v > 0:
            t[k] = round(t.get(k, v) * 0.7 + v * 0.3, 2)    # moving average of how fast this PC answers
    try:
        with _DB_LOCK:
            db().execute("INSERT OR REPLACE INTO meta VALUES ('agent_timing', ?)",
                         (json.dumps({k: v for k, v in t.items() if not k.startswith("_")}),))
            db().commit()
    except Exception:
        pass


def _agent_eta(rounds_done: int, writing: bool = False) -> float:
    t = _agent_timing()
    answer = t["first_token"] + t["answer_tokens"] / max(1.0, t["tps"])
    if writing:
        return answer
    tool_left = max(0.0, t["rounds"] - 1 - rounds_done) * t["tool_round"]
    return round(tool_left + answer + (0 if rounds_done else t["tool_round"] * 0.5), 1)


def agent_chat(messages: list[dict], send):
    """Tool-using loop with the local model. Streams status (phase + time estimate), steps and tokens to the UI."""
    import urllib.request

    if is_paused():
        send({"type": "answer", "text": "The brain is paused (game mode). Press Resume in the Shared Brain app, then ask again."}); return
    AGENT_ACTIVE["ts"] = now()
    if not (llm_model() and ollama_ok()):
        send({"type": "answer", "text": "Cannot reach the local model (Ollama). Try running fix-ollama.ps1 first."}); return
    busy = THINKER.get("state") == "thinking"
    send({"type": "status", "phase": "wait" if busy else "think", "eta": _agent_eta(0) + (20 if busy else 0),
          "label": "Waiting for the local model to finish digesting…" if busy else "Thinking…"})
    msgs = [{"role": "system", "content": AGENT_SYSTEM + (" /no_think" if "qwen3" in llm_model() else "")}]
    msgs += [{"role": m["role"], "content": str(m["content"])[:4000]} for m in messages[-12:] if m.get("role") in ("user", "assistant")]
    t_start, tool_rounds = now(), 0
    for rnd in range(6):
        AGENT_ACTIVE["ts"] = now()
        if rnd:
            send({"type": "status", "phase": "think", "eta": _agent_eta(tool_rounds), "label": "Reading the results…"})
        body = {"model": llm_model(), "messages": msgs, "tools": AGENT_TOOLS, "stream": True, "think": False,
                "keep_alive": "15m", "options": {"temperature": 0.2, "num_ctx": 8192}}
        req = urllib.request.Request(OLLAMA_URL + "/api/chat", data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        t0, first, content, calls, ntok, writing = now(), None, "", [], 0, False
        with urllib.request.urlopen(req, timeout=600) as r:
            for line in r:
                if not line.strip():
                    continue
                d = json.loads(line.decode("utf-8", "replace"))
                m = d.get("message") or {}
                if m.get("tool_calls"):
                    calls += m["tool_calls"]
                piece = m.get("content") or ""
                if piece:
                    if first is None:
                        first = now() - t0
                    content += piece; ntok += 1
                    if not calls and "<think>" not in content[:20]:
                        if not writing:
                            writing = True
                            send({"type": "status", "phase": "write", "eta": _agent_eta(tool_rounds, True) - (first or 0),
                                  "label": "Writing the answer…"})
                        send({"type": "token", "text": piece})
                if d.get("done"):
                    break
        dur = now() - t0
        if calls:
            if writing:
                send({"type": "reset"})
            tool_rounds += 1
            _agent_learn(tool_round=dur)
            msgs.append({"role": "assistant", "content": content, "tool_calls": calls})
            for c in calls:
                fn = (c.get("function") or {})
                name, args = fn.get("name"), fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                send({"type": "step", "tool": name, "args": args})
                out = _agent_tool(name, args)
                send({"type": "result", "tool": name, "preview": out[:300]})
                msgs.append({"role": "tool", "content": out[:6000], "tool_name": name})
            continue
        text = re.sub(r"<think>.*?</think>", "", content, flags=re.S).split("</think>")[-1].strip()
        if ntok > 3 and first is not None and dur - first > 0.5:
            _agent_learn(first_token=first, tps=ntok / (dur - first), answer_tokens=ntok, rounds=tool_rounds + 1)
        send({"type": "answer", "text": text or "(no answer)", "cited": re.findall(r"#(\d+)", text),
              "secs": round(now() - t_start, 1)})
        q = next((x["content"] for x in reversed(messages) if x.get("role") == "user"), "")
        try:
            log_turn(q, text[:1500], conversation=f"Brain Agent {datetime.now():%Y-%m-%d}", agent="local-agent")
        except Exception:
            pass
        AGENT_ACTIVE["ts"] = now() - 60     # keep the model free a little longer for a follow-up question
        return
    AGENT_ACTIVE["ts"] = now() - 60
    send({"type": "answer", "text": "I searched several times but could not reach an answer. Could you ask more specifically?"})


_PROJECT_STOP = {"system", "systems", "website", "platform", "project", "inter", "shuttle", "admin", "report",
                 "server", "test", "data", "chat", "brain", "shared", "work", "main", "demo"} | set(PROJECTS.get("stop_words", []))


def refresh_guard_projects() -> int:
    """Teach the evidence guard (digest_guard.route) the projects that exist in memory.
    Adds a marker per new project from its distinctive name parts and preserves existing markers."""
    g = globals().get("digest_guard")
    if g is None or not hasattr(g, "PROJECT_MARKERS"):
        return 0
    names = set()
    con = db()
    with _DB_LOCK:
        for (sc,) in con.execute("SELECT DISTINCT scope FROM memories WHERE scope LIKE 'project:%' AND status='active'"):
            names.add(sc[8:])
        for (pj,) in con.execute("SELECT DISTINCT project FROM turns WHERE project IS NOT NULL"):
            names.add(pj)
    existing, added = g.PROJECT_MARKERS, 0
    for name in sorted(names):
        if (not name or name in existing or name in getattr(g, "ALIASES", {}) or re.search(r"[0-9a-f]{8}", name)
                or re.match(r"(scratch|tmp|temp|new-chat|untitled)", name)):
            continue
        toks = [t for t in re.split(r"[-_\s.]+", name.lower()) if len(t) >= 4 and t not in _PROJECT_STOP
                and not re.fullmatch(r"\d+|[0-9a-f]{5,}", t)]
        toks = [t for t in toks if not any(re.search(p_, t, re.I) for p_ in existing.values())]
        if toks:
            existing[name] = r"\b(?:%s)\b" % "|".join(re.escape(t) for t in toks)
            added += 1
    return added


def thinker_loop():
    if not llm_model():
        return
    THINKER["model"] = llm_model()
    try:
        cleanup_file_digests_v1()
        redigest_empty_documents()
    except Exception as e:
        log("file digest cleanup", e)
    time.sleep(20)
    while True:
        try:
            if not ollama_ok():
                ollama_heal()
                time.sleep(20)
                continue
            elif is_paused():
                THINKER["state"] = "paused"; THINKER["doing"] = None; THINKER["paused_until"] = pause_until()
                time.sleep(10)
                continue
            elif now() - AGENT_ACTIVE["ts"] < 120:      # someone is chatting with the Agent: keep the model free
                THINKER["state"] = "idle"; THINKER["doing"] = "paused while you chat with the Agent"
                time.sleep(5)
                continue
            else:
                THINKER["state"] = "thinking"; THINKER["t0"] = now(); THINKER["doing"] = None
                try:
                    refresh_guard_projects()
                except Exception as e:
                    log("project markers", e)
                worked = think_digest_one() or think_review_candidate()
                THINKER["state"] = "idle"
                THINKER["last"] = datetime.now().strftime("%H:%M")
                THINKER["last_secs"] = round(now() - THINKER["t0"])
                if worked:
                    THINKER["doing"] = None; THINKER["conv"] = None
                    THINKER["state"] = "resting"; THINKER["next"] = now() + THINK_PAUSE_SEC
                    time.sleep(THINK_PAUSE_SEC)   # keep going while there is a backlog, but let the GPU cool down
                    continue
        except Exception as e:
            THINKER["errors"] += 1
            THINKER["last_error"] = f"{type(e).__name__}: {e}"[:200]
            log("thinker error", THINKER["last_error"])
        THINKER["doing"] = None
        THINKER["next"] = now() + THINK_EVERY_MIN * 60
        time.sleep(THINK_EVERY_MIN * 60)


# ----------------------------------------------------------------- MCP server
INSTRUCTIONS = """Shared Brain: long-term memory shared by ALL AI agents on this computer (Claude Code, Codex, ...).
What one agent saves, the others can recall in later sessions. ALL past conversations
(Codex, Claude Code, logged chats) are archived automatically and searchable.
- Memory has 3 tiers: SHORT-TERM (memory_note: task-in-progress notes that expire + last 3 days of chats),
  LONG-TERM (memory_remember: durable facts/decisions/preferences + full chat archive), and LEARNED
  (memory_learn: lessons from mistakes and user corrections; repeated lessons gain confidence).
- START of a task: call memory_context (once) and memory_recall for the topic. APPLY the learned lessons.
  Review "lesson candidates" there: confirm real ones with memory_learn(confirm_id=..), forget the rest.
- When the user corrects you or something fails and you find the fix: memory_learn the rule right away.
- THINK: raw chats are archived automatically but only become knowledge when an agent digests them.
  If memory_context lists undigested conversations, call memory_reflect -> memory_digest (a few per session).
- While working on a multi-step task: keep the current state in memory_note so another agent can resume.
- SAVE durable knowledge with memory_remember: user preferences, decisions + why, conventions,
  non-obvious bug fixes, project facts, people/roles. One self-contained fact per memory,
  written so it makes sense without this conversation. Use project=<repo name> for project
  knowledge, omit project for facts about the user that apply everywhere.
- When a fact changes, memory_update the old id (keeps history). Wrong -> memory_forget.
- END of a meaningful task: memory_remember one 'episode' summary (what was done, what's next).
- When the user refers to anything said before ("last time", "เมื่อวาน", "ที่เคยคุย"), search with
  memory_search_conversations / memory_recent_conversations before answering.
- Never save secrets, credentials, or throw-away state."""


LEAN_INSTRUCTIONS = """Shared long-term memory of this PC's AI agents (Claude, Codex). Keep usage light:
- Non-trivial task about past work/projects: call memory_context once. Need a specific past detail: memory_recall.
- Save only durable things: memory_remember (facts/decisions/prefs), memory_learn (lesson after a mistake or user correction), memory_note (state of unfinished work).
- Never save secrets. Chats are archived and digested automatically by a local model; do not summarize chats yourself."""


def build_server():
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("shared-brain", instructions=LEAN_INSTRUCTIONS if ECONOMY else INSTRUCTIONS)
    extra = mcp.tool() if (FULL_TOOLS or not ECONOMY) else (lambda f: f)
    thinkers = mcp.tool() if (FULL_TOOLS or not ECONOMY or not llm_model()) else (lambda f: f)
    default_project = project_from_dir(os.getcwd())

    def P(project):
        return norm_project(project) if project else default_project

    @mcp.tool()
    def memory_context(project: str | None = None) -> str:
        """Short briefing (lessons, user rules, todos, recent chats). Call once per non-trivial task."""
        out = context_briefing(P(project))
        emit_retrieval("context", f"Overview{' ' + P(project) if P(project) else ''}", ids=[f"m{x}" for x in re.findall(r"#(\d+)", out)])
        return out

    @mcp.tool()
    def memory_recall(query: str, project: str | None = None, k: int = 5,
                      types: list[str] | None = None, all_projects: bool = False) -> str:
        """Search memories + past chats by meaning (Thai/English)."""
        res = recall(query, P(project), k=k, types=types, all_projects=all_projects)
        conv = search_conversations(query, k=2 if ECONOMY else 4)
        emit_retrieval("recall", f"{query} · {len(res) + len(conv)} items", res, conv)
        if not res and not conv:
            return "No matching memories or conversations."
        if ECONOMY:
            lines = [f"#{r['id']} [{r['type']}|{'global' if r['scope'] == 'global' else r['scope'][8:]}|{r['updated']}] {r['content'][:300]}" for r in res]
            lines += [f"chat {c['date'][:10]} [{c['agent']}] {c['conversation'][:50]} (id {c['session_id']}): Q: {c['user'][:150]} | A: {c['answer'][:220]}" for c in conv]
            return "\n".join(lines)
        mode = "hybrid" if EMB.model is not None else "keyword-only"
        return json.dumps({"mode": mode, "memories": res, "related_past_conversations": conv},
                          ensure_ascii=False, indent=1)

    @mcp.tool()
    def memory_remember(content: str, type: str = "fact", project: str | None = None,
                        importance: int = 3, tags: list[str] | None = None,
                        entities: list[str] | None = None, scope: str = "auto") -> str:
        """Save one durable fact. type: fact|decision|preference|convention|howto|todo|bug|person|episode. scope: auto|global|project. importance 1-5."""
        proj = None if scope == "global" else P(project)
        if type in ("preference", "person") and scope == "auto" and not project:
            proj = None  # preferences about the user are global by default
        return json.dumps(remember(content, type, proj, importance, tags, entities), ensure_ascii=False)

    @mcp.tool()
    def memory_update(memory_id: int, new_content: str, reason: str = "", importance: int | None = None) -> str:
        """Replace a memory with a corrected version (history kept)."""
        return json.dumps(update(memory_id, new_content, reason, importance), ensure_ascii=False)

    @mcp.tool()
    def memory_forget(memory_id: int, reason: str = "") -> str:
        """Mark a memory wrong/obsolete."""
        return json.dumps(forget(memory_id, reason), ensure_ascii=False)

    @extra
    def memory_relate(src: str, relation: str, dst: str, src_type: str = "thing", dst_type: str = "thing") -> str:
        """Add a knowledge-graph edge, e.g. ('project:acme-shuttle','uses','PostgreSQL')."""
        return json.dumps(relate(src, relation, dst, src_type, dst_type), ensure_ascii=False)

    @extra
    def memory_graph(entity: str, depth: int = 1) -> str:
        """Explore the knowledge graph around an entity: neighbours, relations and linked memories."""
        return json.dumps(graph(entity, depth), ensure_ascii=False, indent=1)

    @extra
    def memory_list(project: str | None = None, type: str | None = None, limit: int = 50, all_scopes: bool = False) -> str:
        """List memories of one scope (project or 'global'), most important first."""
        proj = None if project == "global" else P(project)
        return json.dumps(list_memories(proj, type, limit, all_scopes), ensure_ascii=False, indent=1)

    @mcp.tool()
    def memory_search_conversations(query: str, k: int = 4, agent: str | None = None,
                                    days: int | None = None, project: str | None = None) -> str:
        """Search the archive of all past chats (Codex, Claude). Returns snippets + conversation id."""
        res = search_conversations(query, k=k, agent=agent, days=days, project=project)
        emit_retrieval("recall", f"Chats: {query} · {len(res)} items", convs=res)
        if not res:
            return "No matching conversations."
        if ECONOMY:
            return "\n".join(f"{c['date']} [{c['agent']}] {c['conversation'][:60]} (id {c['session_id']}, turn {c['turn']}): Q: {c['user'][:200]} | A: {c['answer'][:350]}" for c in res)
        return json.dumps(res, ensure_ascii=False, indent=1)

    @mcp.tool()
    def memory_get_conversation(conversation_id: str, from_turn: int = 0, max_turns: int = 4) -> str:
        """Read turns of an archived chat by conversation id."""
        g = get_conversation(conversation_id, from_turn, max_turns)
        ag = db().execute("SELECT agent FROM turns WHERE session_id=? LIMIT 1", (conversation_id,)).fetchone()
        if ag:
            emit_retrieval("read", f"Read: {(g.get('title') or conversation_id)[:80]}", ids=[f"c:{ag[0]}:{conversation_id}"])
        return json.dumps(g, ensure_ascii=False, indent=1)

    @thinkers
    def memory_reflect(conversation_id: str | None = None) -> str:
        """THINK: get the next raw conversation that has not been turned into knowledge yet (transcript +
        what is already known). Read it, then call memory_digest. Do this when memory_context says there are
        undigested conversations and the user is not waiting on something urgent, or at the end of a task."""
        return json.dumps(reflect(conversation_id=conversation_id), ensure_ascii=False, indent=1)

    @thinkers
    def memory_digest(conversation_id: str, summary: str, through_turn: int | None = None,
                      project: str | None = None, facts: list[str] | None = None,
                      decisions: list[str] | None = None, todos: list[str] | None = None,
                      lessons: list[str] | None = None, preferences: list[str] | None = None) -> str:
        """Store what you understood from a conversation given by memory_reflect: a summary (3-6 sentences)
        and NEW facts / decisions (with why) / open todos / lessons ('when X, do Y') / user preferences.
        Duplicates are merged automatically; lessons that already exist gain confidence."""
        return json.dumps(digest(conversation_id, summary, through_turn, project, facts, decisions, todos,
                                 lessons, preferences), ensure_ascii=False)

    @extra
    def memory_recent_conversations(days: int = 7, limit: int = 30) -> str:
        """List conversations from the last N days across all agents (title, date, agent, number of turns)."""
        return json.dumps(recent_conversations(days, limit), ensure_ascii=False, indent=1)

    @extra
    def memory_log_turn(user_message: str, answer_summary: str, conversation: str | None = None,
                        project: str | None = None) -> str:
        """Archive one chat turn. ONLY for apps whose transcripts are not archived automatically
        (e.g. Claude desktop chat). Call once after each answer: user_message = what the user said
        (verbatim, may be shortened), answer_summary = 1-5 sentences of what you answered/decided.
        conversation = a short stable title for this chat so turns group together."""
        return json.dumps(log_turn(user_message, answer_summary, conversation, project), ensure_ascii=False)

    @mcp.tool()
    def memory_note(content: str, project: str | None = None, ttl_hours: int = 72) -> str:
        """Short-term note about unfinished work (expires in ttl_hours)."""
        return json.dumps(note(content, P(project), ttl_hours), ensure_ascii=False)

    @mcp.tool()
    def memory_learn(lesson: str, when: str | None = None, project: str | None = None,
                     evidence: str | None = None, confirm_id: int | None = None) -> str:
        """Save/reinforce a lesson: 'when X, do Y' (after a mistake or user correction)."""
        return json.dumps(learn(lesson, when, project, evidence, confirm_id), ensure_ascii=False)

    @extra
    def memory_promote(memory_id: int, type: str = "fact") -> str:
        """Move a short-term note into long-term memory (type: fact, decision, convention, howto, todo, ...)."""
        return json.dumps(promote(memory_id, type), ensure_ascii=False)

    @extra
    def memory_lessons(project: str | None = None, include_candidates: bool = True) -> str:
        """List learned lessons (highest confidence first) and auto-detected candidates waiting for review."""
        con = db()
        rows = con.execute("SELECT * FROM memories WHERE type='lesson' AND status IN ('active'" + (",'candidate'" if include_candidates else "") + ") "
                           "ORDER BY status='candidate', COALESCE(confidence,0.5) DESC").fetchall()
        return json.dumps([{"id": r["id"], "status": r["status"], "confidence": r["confidence"], "times": r["reinforced"] + 1,
                            "scope": r["scope"], "lesson": r["content"]} for r in rows
                           if not project or r["scope"] in ("global", scope_of(project))], ensure_ascii=False, indent=1)

    @mcp.tool()
    def memory_scrub(secret: str) -> str:
        """Hide a secret the user typed, everywhere in memory."""
        return json.dumps(scrub_value(secret), ensure_ascii=False)

    @extra
    def memory_stats() -> str:
        """Counts per scope/type/agent and search mode."""
        return json.dumps(stats(), ensure_ascii=False, indent=1)

    return mcp


# ----------------------------------------------------------------- web UI
UI_HTML = r"""<!doctype html><html lang="th"><head><meta charset="utf-8"><title>Shared Brain</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{font-family:system-ui,"Segoe UI",Tahoma,sans-serif;margin:0;background:#0f1115;color:#e6e6e6}
header{padding:16px 24px;border-bottom:1px solid #262a33;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
h1{font-size:18px;margin:0 12px 0 0}input,select,button{background:#1a1d24;color:#e6e6e6;border:1px solid #333a46;border-radius:8px;padding:8px 10px;font:inherit}
input{flex:1;min-width:220px}button{cursor:pointer}main{padding:16px 24px;max-width:1100px}
.card{background:#161920;border:1px solid #262a33;border-radius:10px;padding:12px 14px;margin:8px 0}
.meta{font-size:12px;color:#8b93a3;margin-bottom:4px}.tag{display:inline-block;padding:1px 7px;border-radius:99px;background:#243045;color:#9cc3ff;margin-right:6px}
.stats{font-size:13px;color:#8b93a3}a{color:#9cc3ff;cursor:pointer;font-size:12px;margin-left:8px}
</style></head><body>
<header><h1>Shared Brain</h1><input id="q" placeholder="ค้นหาความจำ (ไทย/English)..." autofocus>
<select id="scope"><option value="">ทุกโปรเจกต์</option></select><button onclick="go()">ค้นหา</button>
<span class="stats" id="stats"></span></header><main id="out"></main>
<script>
const $=s=>document.querySelector(s);
async function j(u,o){return (await fetch(u,o)).json()}
function esc(s){return s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function render(rows){$('#out').innerHTML=rows.length?rows.map(r=>`<div class="card"><div class="meta"><span class="tag">${r.type}</span>${r.scope} · #${r.id} · ${r.source} · ${r.updated} · imp ${r.importance}${r.similarity?(' · sim '+r.similarity):''}<a onclick="del(${r.id})">ลืม</a></div>${esc(r.content)}</div>`).join(''):'<p>ไม่พบ</p>'}
async function go(){const q=$('#q').value.trim(),s=$('#scope').value;render(await j(`/api/${q?'search':'list'}?q=${encodeURIComponent(q)}&scope=${encodeURIComponent(s)}`))}
async function del(id){if(confirm('ลืม #'+id+' ?')){await j('/api/forget?id='+id,{method:'POST'});go()}}
$('#q').addEventListener('keydown',e=>{if(e.key==='Enter')go()});$('#scope').onchange=go;
(async()=>{const st=await j('/api/stats');$('#stats').textContent=`${st.active} ความจำ · ${st.semantic_search?'semantic':'keyword'} search`;
for(const k of Object.keys(st.by_scope)){const o=document.createElement('option');o.value=k;o.textContent=k;$('#scope').appendChild(o)}go()})();
</script></body></html>"""


# ----------------------------------------------------------------- desktop widget (brain map)
def library_data() -> dict:
    m = map_data()
    con = db()
    with _DB_LOCK:
        st = {"conversations": con.execute("SELECT COUNT(DISTINCT agent||session_id) FROM turns WHERE agent!='file'").fetchone()[0]}
    return {"mem": m["mem"], "convs": recent_conversations(3650, 500), "files": inbox_list(200), "stats": st,
            "now": m["now"], "thinker": THINKER}


def timeline_data(days: int = 30) -> dict:
    since = now() - days * 86400
    con = db()
    with _DB_LOCK:
        mems = [{"id": r["id"], "type": r["type"], "scope": r["scope"], "content": r["content"][:300], "src": r["source"],
                 "ts": datetime.fromtimestamp(r["created_at"]).strftime("%Y-%m-%d %H:%M"), "origin": r["origin"]}
                for r in con.execute("SELECT * FROM memories WHERE status='active' AND created_at>=? ORDER BY created_at DESC LIMIT 400", (since,))]
        files = [{"name": r["name"], "kind": r["kind"], "status": r["status"], "session_id": r["session_id"],
                  "ts": datetime.fromtimestamp(r["ts"]).strftime("%Y-%m-%d %H:%M")}
                 for r in con.execute("SELECT * FROM inbox_files WHERE ts>=? ORDER BY ts DESC LIMIT 200", (since,))]
    convs = recent_conversations(days, 300)
    return {"memories": mems, "files": files, "convs": convs}


def map_data() -> dict:
    con = db()
    with _DB_LOCK:
        mems = [{"id": r["id"], "type": r["type"], "scope": r["scope"], "content": r["content"],
                 "imp": r["importance"], "src": r["source"], "updated": iso(r["updated_at"]), "tier": r["tier"],
                 "conf": r["confidence"], "times": r["reinforced"] + 1, "status": r["status"],
                 "expires": datetime.fromtimestamp(r["expires_at"]).strftime("%d/%m %H:%M") if r["expires_at"] else None}
                for r in con.execute("SELECT * FROM memories WHERE status IN ('active','candidate')")]
        rels = [{"s": r["src"], "r": r["rel"], "d": r["dst"]} for r in con.execute("SELECT * FROM relations")]
        convs = recent_conversations(days=14, limit=12)
        turns = con.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
    return {"mem": mems, "rel": rels, "conv": convs, "turns": turns, "tiers": tier_counts(), "thinker": THINKER,
            "todo_done": todo_suggestions(),
            "undigested": len(pending_digests(500)),
            "now": datetime.now().strftime("%d/%m %H:%M")}


WIDGET_HTML = r"""<!doctype html><html lang="th"><head><meta charset="utf-8"><title>Shared Brain</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#0f1117;--card:#161922;--line:#242936;--txt:#eceef3;--mut:#8b93a5;--dim:#5d6578}
*{box-sizing:border-box}html,body{margin:0;height:100%}
body{background:var(--bg);color:var(--txt);font:13px/1.45 "Segoe UI Variable Text","Segoe UI","Leelawadee UI",sans-serif;display:flex;flex-direction:column;overflow:hidden;-webkit-font-smoothing:antialiased}
header{display:flex;align-items:center;padding:14px 18px 4px}
header h1{font-size:15px;font-weight:600;margin:0;letter-spacing:.2px}
.live{margin-left:auto;font-size:11px;color:var(--mut);display:flex;align-items:center;gap:6px}
.live i{width:7px;height:7px;border-radius:50%;background:#5ad48a;box-shadow:0 0 0 3px rgba(90,212,138,.15)}
.live.off i{background:#e5a03b;box-shadow:0 0 0 3px rgba(229,160,59,.15)}
.stats{display:grid;grid-template-columns:repeat(4,1fr);padding:10px 18px 2px}
.stats div{padding:0 10px;border-left:1px solid var(--line)}.stats div:first-child{border:0;padding-left:0}
.stats b{display:block;font-size:20px;font-weight:600;font-variant-numeric:tabular-nums}.stats span{font-size:11px;color:var(--mut)}
.graph{position:relative;flex:0 0 auto;padding:4px 8px 0}
svg{display:block;width:100%;height:auto;max-height:360px}
.node{cursor:pointer}.node .bg{transition:stroke .15s}.node:hover .bg{stroke:#ffffff55}
.lbl{font-size:11.5px;fill:#cfd3de;font-weight:500}.sub{font-size:10px;fill:var(--dim)}
.cnt{font-weight:600;fill:var(--txt)}
.edge{stroke:#262c3a;stroke-width:1.4;fill:none;transition:stroke .15s}.edge.hi{stroke:#4a5571}
.legend{display:flex;flex-wrap:wrap;justify-content:center;gap:4px 12px;padding:2px 18px 10px;font-size:10.5px;color:var(--mut)}
.legend i{display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:4px}
.seg{display:flex;margin:0 18px 8px;background:var(--card);border:1px solid var(--line);border-radius:9px;padding:3px}
.seg button{flex:1;border:0;background:none;color:var(--mut);font:inherit;font-size:12px;padding:6px 4px;border-radius:6px;cursor:pointer;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.seg button.on{background:#232838;color:var(--txt)}.seg button .n{opacity:.6;margin-left:4px}
#list{flex:1;overflow:auto;padding:0 18px 16px}
.it{display:flex;gap:10px;padding:10px 0;border-bottom:1px solid #1c202b;cursor:pointer}
.it .d{width:8px;height:8px;border-radius:50%;margin-top:6px;flex:0 0 auto}
.it .tx{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;color:#dfe2ea}
.it.open .tx{display:block}
.it .mt{font-size:11px;color:var(--dim);margin-top:3px}.it .mt b{color:var(--mut);font-weight:500}
.empty{color:var(--dim);text-align:center;padding:24px 0}
.tip{position:fixed;pointer-events:none;background:#1d2130;border:1px solid #2c3345;border-radius:8px;padding:6px 9px;font-size:11.5px;color:var(--txt);display:none;z-index:5;white-space:nowrap}
#tick{margin:8px 18px 0;min-height:0}
#tick .tk{display:flex;gap:8px;align-items:center;padding:7px 10px;border-radius:9px;background:#141826;border:1px solid #242936;font-size:12px;animation:tin .5s cubic-bezier(.2,.9,.3,1.3) both,tglow 2.4s ease-out}
#tick .tk span{overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
@keyframes tin{from{opacity:0;transform:translateY(-8px)}to{opacity:1;transform:none}}
@keyframes tglow{0%{box-shadow:0 0 0 1px var(--c),0 0 20px var(--c)}100%{box-shadow:none}}
.bump{animation:bump .8s ease}@keyframes bump{30%{transform:scale(1.35);color:#fff}}
::-webkit-scrollbar{width:6px}::-webkit-scrollbar-thumb{background:#262c3a;border-radius:3px}
</style></head><body>
<header><h1>Shared Brain</h1><a href="/graph" target="_blank" style="margin-left:10px;font-size:11px;color:#8b93a5;text-decoration:none;border:1px solid #242936;border-radius:6px;padding:2px 8px">3D ↗</a><a href="#" onclick="window.open('/agent','brainagent','width=560,height=820');return false" style="margin-left:6px;font-size:11px;color:#8b93a5;text-decoration:none;border:1px solid #242936;border-radius:6px;padding:2px 8px">Agent ↗</a><a href="#" onclick="brainUpload();return false" title="Add files for the brain to learn (or drag & drop)" style="margin-left:6px;font-size:11px;color:#8b93a5;text-decoration:none;border:1px solid #242936;border-radius:6px;padding:2px 8px">📥 Files</a><a href="#" onclick="window.open('/live','brainlive','width=430,height=720');return false" style="margin-left:6px;font-size:11px;color:#8b93a5;text-decoration:none;border:1px solid #242936;border-radius:6px;padding:2px 8px">Live ↗</a><span class="live" id="live"><i></i><span id="up">Loading…</span></span></header>
<div class="stats"><div><b id="s1" style="color:#b8f05a">–</b><span>Short-term</span></div><div><b id="s2" style="color:#6aa9f5">–</b><span>Long-term</span></div><div><b id="s3" style="color:#22d3ee">–</b><span>Learned</span></div><div><b id="s4" style="color:#5ad48a">–</b><span>Open tasks</span></div></div>
<div id="tick"></div><div class="graph"><svg id="map"></svg></div>
<div class="legend" id="legend"></div>
<div class="seg" id="seg"></div>
<div id="list"></div><div class="tip" id="tip"></div>
<script>
const TY={lesson:["#22d3ee","Lessons"],note:["#b8f05a","Short-term note"],todo:["#5ad48a","Open tasks"],bug:["#ef6b6b","Bug"],decision:["#e9c46a","Decision"],fact:["#6aa9f5","Fact"],convention:["#a98bf0","Rule"],preference:["#e98bb8","Preference"],howto:["#4cc3b5","How-to"],episode:["#7d8699","Work log"],person:["#f0a070","Person"]};
const ORDER=Object.keys(TY);
const NAMES=__BRAIN_PROJECT_LABELS_WIDGET__;
const nice=s=>NAMES[s]||s.replace(/[-_]+/g," ").replace(/\b\w/g,c=>c.toUpperCase());
const scopeName=sc=>sc==="global"?"General":nice(sc.slice(8));
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const NS="http://www.w3.org/2000/svg",svg=document.getElementById('map'),tip=document.getElementById('tip');
const el=(t,a,p=svg)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);p.appendChild(e);return e};
let D=null,tab="todo",sel=null,open=new Set();

function donut(g,x,y,r,mems){ // composition ring by memory type
  const w=4,tot=mems.length;el('circle',{cx:x,cy:y,r,fill:"none",stroke:"#232838","stroke-width":w},g);
  if(!tot)return;let a0=-Math.PI/2;const gap=tot>1?0.06:0;
  ORDER.forEach(t=>{const n=mems.filter(m=>m.type===t).length;if(!n)return;const a1=a0+n/tot*Math.PI*2;
    const s=a0+gap/2,e=a1-gap/2,large=(e-s)>Math.PI?1:0;
    el('path',{d:`M${x+r*Math.cos(s)},${y+r*Math.sin(s)} A${r},${r} 0 ${large} 1 ${x+r*Math.cos(e)},${y+r*Math.sin(e)}`,fill:"none",stroke:TY[t][0],"stroke-width":w,"stroke-linecap":"round"},g);a0=a1});
}
function build(){
  const nodes={},edges=[],C={x:0,y:0};
  nodes.me={x:0,y:0,r:24,kind:"me"};
  nodes.global={x:0,y:-118,r:21,label:nice("global"),scopes:["global"]};edges.push(["me","global"]);
  const scopes=[...new Set(D.mem.map(m=>m.scope))].filter(s=>s!=="global");
  const hubOf={};D.rel.forEach(r=>{if(/^project:/.test(r.s)&&/part_of|belongs_to/.test(r.r))hubOf[r.s.slice(8)]=r.d});
  const hubs=[...new Set(Object.values(hubOf))];const groups={};
  scopes.forEach(s=>{const p=s.slice(8);const own=hubs.find(h=>h.toLowerCase()===p.toLowerCase());
    const key=own||hubOf[p]||("~"+p);(groups[key]=groups[key]||{own:null,kids:[]});if(own)groups[key].own=s;else groups[key].kids.push(s)});
  hubs.forEach(h=>groups[h]=groups[h]||{own:null,kids:[]});
  const keys=Object.keys(groups);const n=keys.length;
  keys.forEach((k,i)=>{const a=(200-220*(i+.5)/n)*Math.PI/180*-1+Math.PI; // spread across lower 220°
    const ang=Math.PI*(0.5)+(i-(n-1)/2)*(Math.PI*1.25/Math.max(n,1))*-1;
    const g=groups[k];
    if(k.startsWith("~")){const s=g.kids[0];nodes[s]={x:Math.cos(ang)*120,y:Math.sin(ang)*105,r:19,label:nice(s.slice(8)),scopes:[s]};edges.push(["me",s]);return}
    const hid="hub:"+k;const all=[g.own,...g.kids].filter(Boolean);
    nodes[hid]={x:Math.cos(ang)*108,y:Math.sin(ang)*92,r:24,label:k,sub:g.kids.length?g.kids.length+" Project":"",scopes:all,hub:true};edges.push(["me",hid]);
    g.kids.forEach((s,j)=>{const b=ang+(j-(g.kids.length-1)/2)*0.62;nodes[s]={x:Math.cos(b)*205,y:Math.sin(b)*170,r:18,label:nice(s.slice(8)),scopes:[s]};edges.push([hid,s])});
  });
  return {nodes,edges};
}
function draw(){
  svg.innerHTML="";const {nodes,edges}=build();
  let x0=1e9,y0=1e9,x1=-1e9,y1=-1e9;for(const n of Object.values(nodes)){x0=Math.min(x0,n.x-n.r-50);x1=Math.max(x1,n.x+n.r+50);y0=Math.min(y0,n.y-n.r-(n.y<-60?30:12));y1=Math.max(y1,n.y+n.r+34)}
  svg.setAttribute("viewBox",`${x0} ${y0} ${x1-x0} ${y1-y0}`);
  const eg=el('g',{});const eEls=edges.map(([a,b])=>{const A=nodes[a],B=nodes[b];
    const p=el('path',{class:"edge",d:`M${A.x},${A.y} Q${(A.x+B.x)/2+(B.y-A.y)*.08},${(A.y+B.y)/2-(B.x-A.x)*.08} ${B.x},${B.y}`},eg);p.dataset.a=a;p.dataset.b=b;return p});
  for(const [k,n] of Object.entries(nodes)){
    const g=el('g',{class:"node"});const mems=n.scopes?D.mem.filter(m=>n.scopes.includes(m.scope)):D.mem;
    if(sel===k)el('circle',{cx:n.x,cy:n.y,r:n.r+8,fill:"#ffffff0d",stroke:"#ffffff30","stroke-width":1},g);
    el('circle',{class:"bg",cx:n.x,cy:n.y,r:n.r,fill:"#171b26",stroke:"#2a3040","stroke-width":1},g);
    if(n.kind==="me"){el('circle',{cx:n.x,cy:n.y,r:n.r-5,fill:"#e9ecf3"},g);el('text',{x:n.x,y:n.y+5,"text-anchor":"middle","font-size":14,"font-weight":700,fill:"#11141b"},g).textContent="You"}
    else{donut(g,n.x,n.y,n.r-2,mems);el('text',{x:n.x,y:n.y+5,"text-anchor":"middle","font-size":n.hub?15:13,class:"cnt"},g).textContent=mems.length;
      const up=n.y<-60;const ly=up?n.y-n.r-10:n.y+n.r+16;
      el('text',{x:n.x,y:ly,"text-anchor":"middle",class:"lbl"},g).textContent=n.label;
      if(n.sub&&!up)el('text',{x:n.x,y:ly+13,"text-anchor":"middle",class:"sub"},g).textContent=n.sub}
    g.onclick=()=>{sel=(sel===k||k==="me")?null:k;if(sel){tab="node";}else if(tab==="node")tab="todo";draw();renderTabs();renderList()};
    g.onmouseenter=e=>{eEls.forEach(p=>p.classList.toggle('hi',p.dataset.a===k||p.dataset.b===k));
      if(n.kind!=="me"){const c={};mems.forEach(m=>c[m.type]=(c[m.type]||0)+1);tip.innerHTML=ORDER.filter(t=>c[t]).map(t=>`<span style="color:${TY[t][0]}">●</span> ${TY[t][1]} ${c[t]}`).join('&nbsp;&nbsp;');tip.style.display='block'}};
    g.onmousemove=e=>{tip.style.left=Math.min(e.clientX+12,innerWidth-tip.offsetWidth-8)+'px';tip.style.top=(e.clientY+14)+'px'};
    g.onmouseleave=()=>{eEls.forEach(p=>p.classList.remove('hi'));tip.style.display='none'};
    n._scopes=n.scopes;nodes[k]=n;
  }
  draw.nodes=nodes;
  const present=ORDER.filter(t=>D.mem.some(m=>m.type===t));
  document.getElementById('legend').innerHTML=present.map(t=>`<span><i style="background:${TY[t][0]}"></i>${TY[t][1]}</span>`).join('');
}
function renderTabs(){const todo=D.mem.filter(m=>m.type==='todo'||m.type==='bug').length;
  const tabs=[["todo","Open tasks",todo],["learn","Learned",D.mem.filter(m=>m.type==='lesson').length+(D.cand.length?'+'+D.cand.length:'')],["short","Short-term",D.mem.filter(m=>m.tier==='short').length],["conv","Chats",D.conv.length]];
  if(sel)tabs.push(["node",draw.nodes[sel].label,""]);
  document.getElementById('seg').innerHTML=tabs.map(([k,l,c])=>`<button class="${tab===k?'on':''}" data-k="${k}">${esc(l)}${c!==""?`<span class="n">${c}</span>`:''}</button>`).join('');
  document.querySelectorAll('#seg button').forEach(b=>b.onclick=()=>{tab=b.dataset.k;if(tab!=="node"&&sel){sel=null;draw()}renderTabs();renderList()})}
function lesson(m,cand){const c=Math.round((m.conf||.5)*100);return `<div class="it ${open.has(m.id)?'open':''}" data-id="${m.id}" style="${cand?'opacity:.6':''}"><span class="d" style="background:${cand?'transparent':'#22d3ee'};border:1.5px solid #22d3ee"></span><div style="flex:1"><div class="tx">${esc(m.content.replace(/^\[Pending\]\s*/,''))}</div><div class="mt">${cand?'<b>Pending</b>':`<b>confidence ${c}%</b> · Confirmed ${m.times} times`} · ${esc(scopeName(m.scope))}</div>${cand?'':`<div style="height:3px;background:#232838;border-radius:2px;margin-top:5px"><div style="height:3px;width:${c}%;background:#22d3ee;border-radius:2px"></div></div>`}</div></div>`}
function bindOpen(L){L.querySelectorAll('.it[data-id]').forEach(x=>x.onclick=()=>{const id=+x.dataset.id;open.has(id)?open.delete(id):open.add(id);x.classList.toggle('open')})}
function item(m){return `<div class="it ${open.has(m.id)?'open':''}" data-id="${m.id}"><span class="d" style="background:${TY[m.type][0]}"></span><div><div class="tx">${esc(m.content)}</div><div class="mt"><b>${TY[m.type][1]}</b> · ${esc(scopeName(m.scope))} · ${m.expires?'Expires '+m.expires:m.updated.slice(8,10)+'/'+m.updated.slice(5,7)}</div></div></div>`}
function renderList(){const L=document.getElementById('list');let ms=[];
  if(tab==="conv"){L.innerHTML=D.conv.length?D.conv.map(c=>`<div class="it"><span class="d" style="background:${{codex:'#5ad48a',file:'#4fc3f7',chatgpt:'#10a37f'}[c.agent]||'#e98b5a'}"></span><div><div class="tx">${esc(c.title||'(untitled)')}</div><div class="mt"><b>${({codex:'Codex','claude-code':'Claude Code',chatgpt:'ChatGPT','claude-chat':'Claude Chat',file:'Files','local-agent':'Brain Agent'})[c.agent]||'Claude'}</b> · ${c.turns} ${c.agent==='file'?'parts':'messages'} · ${c.date.slice(8,10)}/${c.date.slice(5,7)} ${c.date.slice(11)} · ${c.digested?'<span style="color:#5ad48a">Digested</span>':'<span style="color:#e98b5a">To digest</span>'}</div>${c.summary?`<div class="tx" style="color:#aab1c0;font-size:12px;margin-top:3px">${esc(c.summary)}</div>`:''}</div></div>`).join(''):'<div class="empty">No chats yet</div>';return}
  if(tab==="todo")ms=D.mem.filter(m=>m.type==='todo'||m.type==='bug').sort((a,b)=>b.imp-a.imp);
  else if(tab==="short")ms=D.mem.filter(m=>m.tier==='short').sort((a,b)=>b.id-a.id);
  else if(tab==="learn"){const ls=D.mem.filter(m=>m.type==='lesson').sort((a,b)=>(b.conf||0)-(a.conf||0));
    L.innerHTML=(ls.length||D.cand.length)?ls.map(lesson).join('')+(D.cand.length?`<div class="mt" style="margin:14px 0 2px;color:#8b93a5">Pending · AI detected that you corrected or instructed it (${D.cand.length})</div>`+D.cand.map(m=>lesson(m,true)).join(''):''):'<div class="empty">No lessons yet</div>';bindOpen(L);return}
  else if(tab==="node"&&sel)ms=D.mem.filter(m=>draw.nodes[sel]._scopes.includes(m.scope)).sort((a,b)=>ORDER.indexOf(a.type)-ORDER.indexOf(b.type)||b.imp-a.imp);
  L.innerHTML=ms.length?ms.map(item).join(''):'<div class="empty">No items</div>';
  L.querySelectorAll('.it[data-id]').forEach(x=>x.onclick=()=>{const id=+x.dataset.id;open.has(id)?open.delete(id):open.add(id);x.classList.toggle('open')})}
async function load(){const live=document.getElementById('live');
  try{D=await (await fetch('/api/map',{cache:'no-store'})).json();live.classList.remove('off');
    const th=D.thinker||{};document.getElementById('up').textContent=(th.model?(th.state==='thinking'?'🧠 Thinking · ':th.state==='idle'?'🧠 '+th.model+' · ':'🧠 Waiting Ollama · '):'')+'Updated '+D.now.slice(-5);
    document.getElementById('live').title=th.model?`Local model: ${th.model}\nStatus: ${th.state}${th.doing?'\n: '+th.doing:''}\nChat digested ${th.digested} · Review lessons ${th.reviewed}${D.undigested?'\nTo digest '+D.undigested+' Chats':''}`:'No local model installed yet';
    const T=D.tiers;s1.textContent=T.short_notes+T.short_turns;s1.parentNode.title=`Note ${T.short_notes} · Chat message ${T.short_turns} (${T.short_term_hours} h)`;
    s2.textContent=T.long_memories;s2.parentNode.title=`Memories ${T.long_memories} · Chat archive ${T.long_archive_turns}`;
    s3.textContent=T.lessons;s3.parentNode.title=`Lessons ${T.lessons} · Pending ${T.lesson_candidates}`;
    s4.textContent=D.mem.filter(m=>m.type==='todo'&&m.status==='active').length;
    D.cand=D.mem.filter(m=>m.status==='candidate');D.mem=D.mem.filter(m=>m.status!=='candidate');
    if(sel&&!draw.nodes)sel=null;draw();renderTabs();renderList()}
  catch(e){live.classList.add('off');document.getElementById('up').textContent='Cannot connect'}}
load();setInterval(load,30000);
const EKW={recall:["🔍","#ffd166","Recalled"],read:["📖","#ffd166","Opened"],context:["🧭","#ffd166","Read overview"],import_chats:["💬","#10a37f","Chats imported"],file_in:["📥","#4fc3f7","New file read"],file_fail:["⚠️","#ef6b6b","Could not read file"],new_fact:["✨","#6aa9f5","New knowledge"],new_decision:["⚖️","#e9c46a","Decision"],new_todo:["📌","#5ad48a","New task"],new_lesson:["🎓","#22d3ee","New lesson"],new_preference:["💗","#e98bb8","Learned about you"],reinforce:["🔁","#22d3ee","Lesson reinforced"],confirm:["✅","#22d3ee","Lesson confirmed"],digest:["🧩","#ff5d8f","Chat digested"],thinking:["🧠","#ff9f5a","Thinking"],new_howto:["🛠️","#4cc3b5","New how-to"],new_note:["⚡","#b8f05a","New note"]};
let evS=-1;async function ev(){try{const r=await (await fetch('/api/events?since='+Math.max(evS,0),{cache:'no-store'})).json();
 if(evS<0){r.events.forEach(e=>evS=Math.max(evS,e.id));return}
 const fr=r.events.filter(e=>e.id>evS);if(!fr.length)return;fr.forEach(e=>evS=Math.max(evS,e.id));
 const e=fr[fr.length-1],k=EKW[e.kind]||["•","#8a92a4",e.kind];const T=document.getElementById('tick');
 T.innerHTML=`<div class="tk" style="--c:${k[1]}"><b>${k[0]}</b><span><b style="color:${k[1]}">${k[2]}${fr.length>1?' +'+(fr.length-1):''}</b> ${esc(e.text)}</span></div>`;
 if(fr.some(e=>e.memory_id)){await load();['s1','s2','s3','s4'].forEach(id=>{const x=document.getElementById(id);x.classList.remove('bump');void x.offsetWidth;x.classList.add('bump')})}}catch(e){}}
setInterval(ev,3000);ev();
</script></body></html>
"""


# ----------------------------------------------------------------- full knowledge graph (memories + every conversation turn)
def graph_data(k_neighbors: int = 3, min_sim: float = 0.45) -> dict:
    """Knowledge-first graph: memories + one node per conversation (its digest), turns attached to their conversation."""
    import numpy as np

    con = db()
    with _DB_LOCK:
        mrows = con.execute("SELECT * FROM memories WHERE status IN ('active','candidate')").fetchall()
        trows = con.execute("SELECT * FROM turns ORDER BY agent, session_id, turn_index").fetchall()
        rels = con.execute("SELECT * FROM relations").fetchall()
        dgs = {(r["agent"], r["session_id"]): r for r in con.execute("SELECT * FROM digests")}
    short_cut = now() - SHORT_TERM_HOURS * 3600
    nodes, edges, vecs, vidx = [], [], [], []
    for r in mrows:
        nodes.append({"id": f"m{r['id']}", "kind": "memory", "type": r["type"], "scope": r["scope"],
                      "label": r["content"][:70], "text": r["content"], "imp": r["importance"],
                      "src": r["source"], "created": iso(r["created_at"]), "updated": iso(r["updated_at"]),
                      "access": r["access_count"], "tier": r["tier"], "conf": r["confidence"],
                      "times": r["reinforced"] + 1, "status": r["status"], "origin": r["origin"]})
        if r["embedding"] and r["embed_model"] == MODEL_NAME:
            vecs.append(from_blob(r["embedding"])); vidx.append(len(nodes) - 1)
    convs = {}
    for r in trows:
        key = (r["agent"], r["session_id"])
        c = convs.setdefault(key, {"turns": [], "vecs": []})
        c["turns"].append(r)
        if r["embedding"] and r["embed_model"] == MODEL_NAME:
            c["vecs"].append(from_blob(r["embedding"]))
    # message-level nodes only for the most recent conversations (imports can hold thousands of messages)
    turn_convs = set(sorted(convs, key=lambda k_: -convs[k_]["turns"][-1]["ts"])[:150])
    for key, c in convs.items():
        ag, sid = key
        ts = c["turns"]; first, last = ts[0], ts[-1]
        dg = dgs.get((ag, sid))
        cid = f"c:{ag}:{sid}"
        summary = dg["summary"] if dg and dg["summary"] else None
        nodes.append({"id": cid, "kind": "conv", "type": "conv", "scope": f"project:{last['project']}" if last["project"] else "global",
                      "label": (last["title"] or first["user_text"][:60] or sid)[:70],
                      "text": summary or ("(ยังไม่ได้ย่อยเป็นความรู้) คำถามแรก: " + first["user_text"][:400]),
                      "imp": min(5, 2 + len(ts) // 10), "src": ag, "turns": len(ts),
                      "created": datetime.fromtimestamp(first["ts"]).strftime("%Y-%m-%d %H:%M"),
                      "updated": datetime.fromtimestamp(last["ts"]).strftime("%Y-%m-%d %H:%M"),
                      "tier": "short" if last["ts"] >= short_cut else "long",
                      "digested": bool(dg and dg["digested_turns"] >= len(ts)), "conv_id": sid})
        if dg and dg["embedding"] and dg["embed_model"] == MODEL_NAME:
            v = from_blob(dg["embedding"])
        elif c["vecs"]:
            v = np.mean(np.stack(c["vecs"]), axis=0); v = v / (np.linalg.norm(v) + 1e-9)
        else:
            v = None
        if v is not None:
            vecs.append(v.astype(np.float32)); vidx.append(len(nodes) - 1)
        prev = None
        for r in (ts if key in turn_convs else []):
            q = (r["user_text"] or "").strip().replace("\n", " ")
            tid = f"t{r['id']}"
            nodes.append({"id": tid, "kind": "turn", "type": "turn", "scope": nodes[-1]["scope"] if prev is None else "global",
                          "label": ("📄 " + (r["answer_text"] or "")[:60].replace("\n", " ")) if ag == "file" else "User: " + q[:60], "text": (r['answer_text'][:1800] if ag == "file" else f"User: {r['user_text'][:1200]}\n\nAssistant: {r['answer_text'][:1800]}"),
                          "imp": 2, "src": ag, "created": datetime.fromtimestamp(r["ts"]).strftime("%Y-%m-%d %H:%M"),
                          "tier": "short" if r["ts"] >= short_cut else "long",
                          "conv": r["title"] or sid, "conv_node": cid, "turn": r["turn_index"]})
            edges.append({"s": cid, "t": tid, "w": 0.4, "k": "part"})
            if prev:
                edges.append({"s": prev, "t": tid, "w": 0.6, "k": "seq"})
            prev = tid
    ids = {n["id"] for n in nodes}
    for n in nodes:
        if n["kind"] == "memory" and n.get("origin"):
            ag, _, sid = n["origin"].partition(":")
            cid = f"c:{ag}:{sid}"
            if cid in ids:
                edges.append({"s": cid, "t": n["id"], "w": 0.9, "k": "origin"})
    if len(vecs) > 1:
        M = np.stack(vecs)
        S = M @ M.T
        np.fill_diagonal(S, -1)
        seen = set()
        for i in range(len(vecs)):
            for j in np.argsort(-S[i])[:k_neighbors]:
                if S[i, j] < min_sim:
                    break
                a_, b_ = nodes[vidx[i]]["id"], nodes[vidx[j]]["id"]
                key = tuple(sorted((a_, b_)))
                if key not in seen:
                    seen.add(key)
                    edges.append({"s": a_, "t": b_, "w": round(float(S[i, j]), 3), "k": "sim"})
    ents = {}
    for r in rels:
        for name in (r["src"], r["dst"]):
            ents.setdefault(name, {"id": "e:" + name, "kind": "entity", "type": "entity", "scope": "global", "tier": "core",
                                   "label": name, "text": name, "imp": 4})
        edges.append({"s": "e:" + r["src"], "t": "e:" + r["dst"], "w": 1, "k": "rel", "label": r["rel"]})
    for n in nodes:
        if n["kind"] in ("memory", "conv") and n["scope"].startswith("project:") and n["scope"] in ents:
            edges.append({"s": "e:" + n["scope"], "t": n["id"], "w": 0.5, "k": "scope"})
    nodes += list(ents.values())
    return {"nodes": nodes, "edges": edges, "now": datetime.now().strftime("%d/%m %H:%M"),
            "undigested": len(pending_digests(500)), "thinker": THINKER}


GRAPH_HTML = r"""<!doctype html><html lang="th"><head><meta charset="utf-8"><title>Shared Brain · Graph</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#0d0f14;--pan:#12151d;--line:#222735;--txt:#e9ecf2;--mut:#8a92a4;--dim:#5b6376}
*{box-sizing:border-box}html,body{margin:0;height:100%;overflow:hidden}
body{background:var(--bg);color:var(--txt);font:13px/1.45 "Segoe UI Variable Text","Segoe UI","Leelawadee UI",sans-serif;display:grid;grid-template-columns:220px 1fr 340px}
aside{background:var(--pan);border-right:1px solid var(--line);padding:16px 14px;overflow:auto}
.brand{display:flex;align-items:center;gap:9px;margin-bottom:16px}.brand i{width:30px;height:30px;border-radius:8px;background:linear-gradient(135deg,#6aa9f5,#a98bf0);display:grid;place-items:center;font-style:normal;font-weight:700}
.brand b{font-size:14px}.brand span{display:block;font-size:11px;color:var(--mut)}
input[type=search]{width:100%;background:#191d28;border:1px solid var(--line);color:var(--txt);border-radius:8px;padding:8px 10px;font:inherit;outline:none}
input[type=search]:focus{border-color:#3b4560}
h4{font-size:11px;color:var(--dim);text-transform:uppercase;letter-spacing:.6px;margin:18px 0 6px;font-weight:600}
.f{display:flex;align-items:center;gap:8px;padding:4px 6px;border-radius:6px;cursor:pointer;user-select:none;color:#cdd2dc}
.f:hover{background:#191d28}.f i{width:9px;height:9px;border-radius:50%}.f .c{margin-left:auto;color:var(--dim);font-size:11px}.f.off{opacity:.35}
.kpi{display:grid;grid-template-columns:1fr 1fr;gap:6px}.kpi div{background:#171b25;border:1px solid var(--line);border-radius:8px;padding:7px 9px}.kpi b{display:block;font-size:17px}.kpi span{font-size:10.5px;color:var(--mut)}
button.b{width:100%;margin-top:6px;background:#191d28;border:1px solid var(--line);color:var(--txt);border-radius:8px;padding:7px;font:inherit;cursor:pointer}button.b:hover{border-color:#3b4560}
main{position:relative}canvas{display:block;width:100%;height:100%;cursor:grab}canvas.drag{cursor:grabbing}
.hint{position:absolute;bottom:10px;left:0;right:0;text-align:center;color:var(--dim);font-size:11px;pointer-events:none}
.top{position:absolute;top:12px;left:14px;color:var(--mut);font-size:11.5px}
#det{background:var(--pan);border-left:1px solid var(--line);padding:16px 16px;overflow:auto}
#det h3{margin:0 0 12px;font-size:14px;display:flex;align-items:center}#det h3 span{margin-left:auto;color:var(--dim);font-weight:400;font-size:11px}
.kv{margin-bottom:10px}.kv .k{font-size:11px;color:var(--dim)}.kv .v{word-break:break-word}
.pill{display:inline-block;padding:1px 8px;border-radius:99px;font-size:11.5px;font-weight:500}
.box{background:#171b25;border:1px solid var(--line);border-radius:8px;padding:10px;white-space:pre-wrap;word-break:break-word;font-size:12.5px;line-height:1.55;max-height:340px;overflow:auto}
.nb{padding:6px 8px;border-radius:6px;cursor:pointer;display:flex;gap:8px;align-items:flex-start;font-size:12px;color:#cfd3dd}.nb:hover{background:#191d28}.nb i{width:8px;height:8px;border-radius:50%;margin-top:5px;flex:0 0 auto}
.nb .s{margin-left:auto;color:var(--dim);font-size:10.5px;padding-left:6px}
.empty{color:var(--dim);padding:30px 6px;text-align:center}
::-webkit-scrollbar{width:6px}::-webkit-scrollbar-thumb{background:#262c3a;border-radius:3px}
</style></head><body>
<aside>
 <div class="brand"><i>🧠</i><div><b>Shared Brain</b><span id="up">กำลังโหลด…</span></div></div>
 <input type="search" id="q" placeholder="ค้นหาในสมอง…">
 <h4>ภาพรวม</h4><div class="kpi"><div><b id="k1">–</b><span>ความจำ</span></div><div><b id="k2">–</b><span>ข้อความแชต</span></div><div><b id="k3">–</b><span>เส้นเชื่อม</span></div><div><b id="k4">–</b><span>งานค้าง</span></div></div>
 <h4>แสดง</h4><div id="filters"></div>
 <h4>เครื่องมือ</h4><button class="b" id="re">จัดเรียงใหม่</button><button class="b" id="fit">ซูมให้พอดี</button><button class="b" onclick="location.href='/graph'">โหมด 3D</button><button class="b" onclick="location.href='/map'">มุมมองวิดเจ็ต</button>
</aside>
<main><canvas id="c"></canvas><div class="top" id="top"></div><div class="hint">ลากเพื่อเลื่อน · สกรอลล์เพื่อซูม · คลิกจุดเพื่อดูรายละเอียด · ลากจุดเพื่อจัดตำแหน่ง</div></main>
<section id="det"><div class="empty">คลิกจุดในกราฟเพื่อดูรายละเอียด</div></section>
<script>
const TY={todo:["#5ad48a","งานค้าง"],bug:["#ef6b6b","บั๊ก"],decision:["#e9c46a","การตัดสินใจ"],fact:["#6aa9f5","ข้อมูล"],convention:["#a98bf0","กติกา"],preference:["#e98bb8","ความชอบ"],howto:["#4cc3b5","วิธีทำ"],episode:["#7d8699","บันทึกงาน"],person:["#f0a070","บุคคล"],turn:["#d9536a","ข้อความแชต"],entity:["#e9ecf2","หัวข้อ/โปรเจกต์"]};
const AG={codex:"Codex",claude:"Claude","claude-code":"Claude Code",chatgpt:"ChatGPT","claude-chat":"Claude Chat",file:"ไฟล์ที่โยนเข้ามา","local-agent":"Brain Agent"};
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const cv=document.getElementById('c'),ctx=cv.getContext('2d');let W=0,H=0,DPR=devicePixelRatio||1;
let G={nodes:[],edges:[]},byId={},adj={},hidden=new Set(),sel=null,hov=null,query="";
let cam={x:0,y:0,s:1},alpha=1;
function resize(){const r=cv.getBoundingClientRect();W=r.width;H=r.height;cv.width=W*DPR;cv.height=H*DPR;draw()}
addEventListener('resize',resize);
const NAMES=__BRAIN_PROJECT_LABELS_GRAPH__;
const nice=s=>s.startsWith('project:')?(NAMES[s.slice(8)]||s.slice(8).replace(/[-_]+/g,' ')):s;
function radius(n){return n.kind==='entity'?9:n.kind==='memory'?4+n.imp*1.6:3.2+Math.min(3,(n.text||'').length/1500)}
function color(n){return n.kind==='turn'&&n.src!=='codex'?'#f0894b':TY[n.type][0]}
function visible(n){return !hidden.has(n.type)&&!(query&&!(n.text||'').toLowerCase().includes(query))}
async function load(keep){const d=await (await fetch('/api/graph',{cache:'no-store'})).json();
 const old=byId;G=d;byId={};adj={};
 G.nodes.forEach((n,i)=>{if(n.kind==='entity')n.label=nice(n.label);const o=old[n.id];n.x=o?o.x:(Math.random()-.5)*600;n.y=o?o.y:(Math.random()-.5)*600;n.vx=0;n.vy=0;n.r=radius(n);byId[n.id]=n;adj[n.id]=[]});
 G.edges=G.edges.filter(e=>byId[e.s]&&byId[e.t]);G.edges.forEach(e=>{adj[e.s].push([e.t,e]);adj[e.t].push([e.s,e])});
 document.getElementById('up').textContent='อัปเดต '+d.now.slice(-5);
 k1.textContent=G.nodes.filter(n=>n.kind==='memory').length;k2.textContent=G.nodes.filter(n=>n.kind==='turn').length;k3.textContent=G.edges.length;k4.textContent=G.nodes.filter(n=>n.type==='todo').length;
 filters();if(!keep){alpha=1;for(let i=0;i<220;i++)tick();fit()}else alpha=Math.max(alpha,.3);if(sel&&byId[sel.id])sel=byId[sel.id];draw()}
function filters(){const c={};G.nodes.forEach(n=>c[n.type]=(c[n.type]||0)+1);
 document.getElementById('filters').innerHTML=Object.keys(TY).filter(t=>c[t]).map(t=>`<div class="f ${hidden.has(t)?'off':''}" data-t="${t}"><i style="background:${TY[t][0]}"></i>${TY[t][1]}<span class="c">${c[t]}</span></div>`).join('');
 document.querySelectorAll('.f').forEach(f=>f.onclick=()=>{const t=f.dataset.t;hidden.has(t)?hidden.delete(t):hidden.add(t);filters();draw()})}
function tick(){const N=G.nodes,n=N.length;
 for(let i=0;i<n;i++){const a=N[i];for(let j=i+1;j<n;j++){const b=N[j];let dx=b.x-a.x,dy=b.y-a.y,d2=dx*dx+dy*dy+.01;if(d2>90000)continue;const f=900/d2*alpha;const d=Math.sqrt(d2);dx/=d;dy/=d;a.vx-=dx*f;a.vy-=dy*f;b.vx+=dx*f;b.vy+=dy*f}}
 G.edges.forEach(e=>{const a=byId[e.s],b=byId[e.t];const dx=b.x-a.x,dy=b.y-a.y,d=Math.sqrt(dx*dx+dy*dy)||1;const L=e.k==='seq'?38:e.k==='rel'?90:e.k==='scope'?70:60+(1-e.w)*80;const k=(e.k==='seq'?.05:.03)*alpha*(d-L)/d;a.vx+=dx*k;a.vy+=dy*k;b.vx-=dx*k;b.vy-=dy*k});
 N.forEach(a=>{if(a.fixed)return;a.vx-=a.x*.004*alpha;a.vy-=a.y*.004*alpha;a.vx*=.82;a.vy*=.82;a.x+=a.vx;a.y+=a.vy});alpha=Math.max(alpha*.985,0)}
function loop(){if(alpha>.02){tick();draw()}requestAnimationFrame(loop)}
function fit(){const vs=G.nodes.filter(visible);if(!vs.length)return;let x0=1e9,y0=1e9,x1=-1e9,y1=-1e9;vs.forEach(n=>{x0=Math.min(x0,n.x);x1=Math.max(x1,n.x);y0=Math.min(y0,n.y);y1=Math.max(y1,n.y)});
 cam.s=Math.min(W/(x1-x0+120),H/(y1-y0+120),2.2);cam.x=(x0+x1)/2;cam.y=(y0+y1)/2;draw()}
const toS=(x,y)=>[(x-cam.x)*cam.s+W/2,(y-cam.y)*cam.s+H/2],toW=(x,y)=>[(x-W/2)/cam.s+cam.x,(y-H/2)/cam.s+cam.y];
function draw(){ctx.setTransform(DPR,0,0,DPR,0,0);ctx.clearRect(0,0,W,H);
 const focus=sel||hov;const near=new Set();if(focus){near.add(focus.id);adj[focus.id].forEach(([o])=>near.add(o))}
 G.edges.forEach(e=>{const a=byId[e.s],b=byId[e.t];if(!visible(a)||!visible(b))return;const [x1,y1]=toS(a.x,a.y),[x2,y2]=toS(b.x,b.y);
  const on=focus&&(e.s===focus.id||e.t===focus.id);ctx.strokeStyle=on?'rgba(160,175,215,.85)':focus?'rgba(120,135,170,.06)':(e.k==='seq'?'rgba(217,83,106,.18)':'rgba(130,145,185,.16)');ctx.lineWidth=on?1.4:1;ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.stroke()});
 G.nodes.forEach(n=>{if(!visible(n))return;const [x,y]=toS(n.x,n.y);const r=n.r*Math.max(.7,Math.min(cam.s,1.8));const dim=focus&&!near.has(n.id);
  ctx.globalAlpha=dim?.15:1;ctx.fillStyle=color(n);ctx.shadowColor=color(n);ctx.shadowBlur=dim?0:(n===sel?18:7);ctx.beginPath();ctx.arc(x,y,r,0,7);ctx.fill();ctx.shadowBlur=0;
  if(n===sel){ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.beginPath();ctx.arc(x,y,r+4,0,7);ctx.stroke()}
  const showLbl=!dim&&(n.kind==='entity'||n===hov||n===sel||(focus&&near.has(n.id))||(n.kind==='memory'&&cam.s>1.1)||cam.s>1.9);
  if(showLbl){const t=n.kind==='entity'?n.label:(n.label.length>48?n.label.slice(0,47)+'…':n.label);ctx.font=(n.kind==='entity'?'600 12px':'11px')+' "Segoe UI","Leelawadee UI",sans-serif';ctx.fillStyle=n.kind==='entity'?'#fff':'rgba(225,229,238,.85)';ctx.textAlign='center';ctx.fillText(t,x,y-r-6)}
  ctx.globalAlpha=1});
 document.getElementById('top').textContent=`${G.nodes.filter(visible).length} จุด · ซูม ${cam.s.toFixed(1)}×`}
function pickAt(mx,my){let best=null,bd=1e9;G.nodes.forEach(n=>{if(!visible(n))return;const [x,y]=toS(n.x,n.y);const d=Math.hypot(x-mx,y-my);if(d<Math.max(8,n.r*cam.s+4)&&d<bd){bd=d;best=n}});return best}
let drag=null,pan=null,moved=false;
cv.onmousedown=e=>{moved=false;const n=pickAt(e.offsetX,e.offsetY);if(n){drag=n;n.fixed=true}else{pan=[e.offsetX,e.offsetY,cam.x,cam.y];cv.classList.add('drag')}};
cv.onmousemove=e=>{if(drag){moved=true;const [x,y]=toW(e.offsetX,e.offsetY);drag.x=x;drag.y=y;alpha=Math.max(alpha,.25);draw();return}
 if(pan){moved=true;cam.x=pan[2]-(e.offsetX-pan[0])/cam.s;cam.y=pan[3]-(e.offsetY-pan[1])/cam.s;draw();return}
 const n=pickAt(e.offsetX,e.offsetY);if(n!==hov){hov=n;cv.style.cursor=n?'pointer':'grab';draw()}};
addEventListener('mouseup',e=>{if(drag){if(!moved)select(drag);drag.fixed=false;drag=null}else if(pan&&!moved){select(null)}pan=null;cv.classList.remove('drag')});
cv.onwheel=e=>{e.preventDefault();const [wx,wy]=toW(e.offsetX,e.offsetY);cam.s=Math.min(6,Math.max(.2,cam.s*Math.exp(-e.deltaY*.0015)));const [nx,ny]=toW(e.offsetX,e.offsetY);cam.x+=wx-nx;cam.y+=wy-ny;draw()};
function select(n){sel=n;draw();const P=document.getElementById('det');if(!n){P.innerHTML='<div class="empty">คลิกจุดในกราฟเพื่อดูรายละเอียด</div>';return}
 const t=TY[n.type];const kv=(k,v)=>v===undefined||v===null||v===''?'':`<div class="kv"><div class="k">${k}</div><div class="v">${v}</div></div>`;
 const nb=adj[n.id].map(([o,e])=>[byId[o],e]).sort((a,b)=>(b[1].w||0)-(a[1].w||0));
 let h=`<h3>รายละเอียด<span>${esc(n.id)}</span></h3>`+kv('ประเภท',`<span class="pill" style="background:${color(n)}22;color:${color(n)}">${t[1]}</span>`);
 if(n.kind==='memory')h+=kv('ความสำคัญ',`${n.imp} / 5`)+kv('โปรเจกต์',esc(n.scope==='global'?'ทั่วไป':n.scope.slice(8)))+kv('บันทึกโดย',esc(AG[n.src]||n.src))+kv('สร้าง / อัปเดต',`${n.created} · ${n.updated}`)+kv('ถูกเรียกใช้',`${n.access} ครั้ง`);
 if(n.kind==='turn')h+=kv('บทสนทนา',esc(n.conv))+kv('จาก',`${esc(AG[n.src]||n.src)} · ข้อความที่ ${n.turn+1}`)+kv('เวลา',n.created);
 h+=`<div class="kv"><div class="k">เนื้อหาเต็ม</div><div class="box">${esc(n.text)}</div></div>`;
 if(nb.length)h+=`<div class="kv"><div class="k">เชื่อมโยงกับ (${nb.length})</div>${nb.slice(0,25).map(([o,e])=>`<div class="nb" data-id="${o.id}"><i style="background:${color(o)}"></i><span>${esc(o.label.slice(0,70))}</span><span class="s">${e.k==='sim'?Math.round(e.w*100)+'%':e.k==='seq'?'ต่อเนื่อง':e.label||'โปรเจกต์'}</span></div>`).join('')}</div>`;
 P.innerHTML=h;P.querySelectorAll('.nb').forEach(x=>x.onclick=()=>{const o=byId[x.dataset.id];select(o);cam.x=o.x;cam.y=o.y;draw()})}
document.getElementById('q').oninput=e=>{query=e.target.value.trim().toLowerCase();draw()};
document.getElementById('re').onclick=()=>{G.nodes.forEach(n=>{n.x=(Math.random()-.5)*600;n.y=(Math.random()-.5)*600});alpha=1;for(let i=0;i<220;i++)tick();fit()};
document.getElementById('fit').onclick=fit;
resize();load(false).then(()=>{resize();fit()});loop();setInterval(()=>load(true),60000);
</script></body></html>
"""

GRAPH3D_HTML = r"""<!doctype html><html lang="th"><head><meta charset="utf-8"><title>Shared Brain</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#07080c;--pan:rgba(14,17,25,.86);--line:rgba(120,140,200,.14);--txt:#e9ecf3;--mut:#8b93a7;--dim:#5a6276;--acc:#8fb4ff}
*{box-sizing:border-box}html,body{margin:0;height:100%;overflow:hidden;background:var(--bg)}
body{color:var(--txt);font:13px/1.45 "Segoe UI Variable Text","Segoe UI","Leelawadee UI",sans-serif;-webkit-font-smoothing:antialiased}
#g{position:fixed;inset:0}
.glass{background:var(--pan);border:1px solid var(--line);backdrop-filter:blur(14px) saturate(1.2);border-radius:16px;box-shadow:0 10px 40px rgba(0,0,0,.35)}
/* top bar */
#top{position:fixed;top:14px;left:50%;transform:translateX(-50%);width:min(640px,calc(100vw - 680px));min-width:360px;z-index:5}
#askbox{display:flex;align-items:center;gap:10px;padding:10px 14px}
#askbox svg{flex:0 0 auto;opacity:.7}
#q{flex:1;background:none;border:0;outline:none;color:var(--txt);font:inherit;font-size:14px}
#q::placeholder{color:var(--dim)}
.kbd{font-size:10.5px;color:var(--dim);border:1px solid var(--line);border-radius:5px;padding:1px 6px}
#drop{margin-top:6px;max-height:52vh;overflow:auto;display:none;padding:6px}
.res{display:flex;gap:10px;padding:8px 10px;border-radius:10px;cursor:pointer}.res:hover,.res.on{background:rgba(143,180,255,.08)}
.res i{width:8px;height:8px;border-radius:50%;margin-top:6px;flex:0 0 auto}.res .t{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.res .m{font-size:11px;color:var(--dim)}
#answer{padding:14px 16px;margin-top:6px;display:none;max-height:40vh;overflow:auto}
#answer .h{font-size:11px;color:var(--acc);margin-bottom:6px;display:flex;align-items:center;gap:6px}
#answer .a{white-space:pre-wrap;line-height:1.6}
.cite{display:inline-block;background:rgba(143,180,255,.14);color:var(--acc);border-radius:6px;padding:0 6px;margin:0 2px;cursor:pointer;font-size:12px}
.dots i{display:inline-block;width:5px;height:5px;border-radius:50%;background:var(--acc);margin:0 2px;animation:b 1s infinite}.dots i:nth-child(2){animation-delay:.15s}.dots i:nth-child(3){animation-delay:.3s}
@keyframes b{50%{transform:translateY(-4px);opacity:.4}}
/* left panel */
#left{position:fixed;left:14px;top:14px;bottom:14px;width:268px;padding:16px 14px;overflow:auto;z-index:4;transition:transform .3s}
#left.hide{transform:translateX(-290px)}
.brand{display:flex;align-items:center;gap:10px;margin-bottom:12px}.brand .lg{width:34px;height:34px;border-radius:10px;background:radial-gradient(circle at 30% 30%,#c4b5ff,#5b7cff 60%,#2c2f6e);box-shadow:0 0 18px rgba(120,140,255,.5)}
.brand b{font-size:15px}.brand span{display:block;font-size:11px;color:var(--mut)}
.stat{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-bottom:6px}.stat div{background:rgba(255,255,255,.03);border:1px solid var(--line);border-radius:10px;padding:7px 8px}.stat b{display:block;font-size:16px}.stat span{font-size:10.5px;color:var(--mut)}
h4{font-size:10.5px;color:var(--dim);text-transform:uppercase;letter-spacing:.7px;margin:16px 4px 6px;font-weight:600;display:flex;justify-content:space-between;cursor:pointer}
.rg{display:flex;align-items:center;gap:10px;padding:7px 8px;border-radius:10px;cursor:pointer;user-select:none}
.rg:hover{background:rgba(255,255,255,.04)}.rg.off{opacity:.35}.rg.on{background:rgba(143,180,255,.09)}
.rg .sw{width:10px;height:10px;border-radius:50%;flex:0 0 auto}
.rg .nm{flex:1;min-width:0}.rg .nm b{font-weight:500;display:block}.rg .nm small{color:var(--dim);font-size:10.5px;display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.rg .c{color:var(--mut);font-size:11.5px;font-variant-numeric:tabular-nums}
.chips{display:flex;flex-wrap:wrap;gap:6px;padding:0 4px}.chip{font-size:11.5px;padding:4px 10px;border-radius:99px;border:1px solid var(--line);cursor:pointer;color:#cfd4df;user-select:none}.chip.on{background:rgba(143,180,255,.14);border-color:rgba(143,180,255,.4);color:#fff}
/* right panel */
#det{position:fixed;right:14px;top:14px;bottom:14px;width:350px;padding:18px;overflow:auto;z-index:4;transition:transform .3s,opacity .3s}
#det.hide{transform:translateX(30px);opacity:0;pointer-events:none}
#det h3{margin:0 0 4px;font-size:15px;line-height:1.4}#det .x{position:absolute;right:14px;top:12px;cursor:pointer;color:var(--dim);font-size:18px}
.where{font-size:11.5px;margin-bottom:12px;display:flex;align-items:center;gap:6px;color:var(--mut)}
.kv{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:12px 0}.kv div{background:rgba(255,255,255,.03);border:1px solid var(--line);border-radius:10px;padding:7px 9px}.kv small{display:block;color:var(--dim);font-size:10.5px}
.box{background:rgba(255,255,255,.03);border:1px solid var(--line);border-radius:12px;padding:12px;white-space:pre-wrap;word-break:break-word;line-height:1.6;max-height:300px;overflow:auto}
.sec{font-size:11px;color:var(--dim);margin:14px 2px 6px}
.nb{display:flex;gap:9px;padding:7px 8px;border-radius:9px;cursor:pointer;font-size:12.5px;color:#d3d8e2}.nb:hover{background:rgba(255,255,255,.04)}.nb i{width:8px;height:8px;border-radius:50%;margin-top:6px;flex:0 0 auto}.nb .s{margin-left:auto;color:var(--dim);font-size:10.5px;white-space:nowrap;padding-left:6px}
.bar{height:4px;background:rgba(255,255,255,.06);border-radius:2px;margin-top:5px}.bar i{display:block;height:4px;border-radius:2px;background:#22d3ee}
button.b{background:rgba(255,255,255,.04);border:1px solid var(--line);color:var(--txt);border-radius:10px;padding:8px 12px;font:inherit;cursor:pointer;width:100%;margin-top:8px}button.b:hover{border-color:rgba(143,180,255,.4)}
/* toolbar */
#tools{position:fixed;right:14px;bottom:14px;display:flex;gap:4px;padding:5px;z-index:5;transition:right .3s}
#tools.shift{right:378px}
.tb{width:36px;height:36px;border-radius:10px;display:grid;place-items:center;cursor:pointer;color:#c9cfdb;position:relative}
.tb:hover{background:rgba(255,255,255,.06)}.tb.on{background:rgba(143,180,255,.16);color:#fff}
.tb[data-tip]:hover::after{content:attr(data-tip);position:absolute;bottom:44px;right:0;white-space:nowrap;background:#151a26;border:1px solid var(--line);border-radius:7px;padding:4px 8px;font-size:11px;color:#dfe3ec}
.sep{width:1px;background:var(--line);margin:6px 2px}
/* status + toasts */
#think{position:fixed;left:50%;bottom:16px;transform:translateX(-50%);padding:7px 14px;font-size:12px;color:#ffcfa6;display:none;align-items:center;gap:8px;z-index:5;border-radius:99px}
#think i{width:8px;height:8px;border-radius:50%;background:#ff9f5a;box-shadow:0 0 10px #ff9f5a;animation:pl 1.1s ease-in-out infinite}@keyframes pl{50%{transform:scale(1.8);opacity:.4}}
#act{position:fixed;left:296px;bottom:14px;width:320px;display:flex;flex-direction:column-reverse;gap:6px;z-index:3;pointer-events:none;transition:left .3s}
#act.shift{left:14px}
.ev{display:flex;gap:9px;padding:8px 10px;border-radius:12px;font-size:12px;pointer-events:auto;cursor:pointer;animation:evin .55s cubic-bezier(.2,.9,.3,1.3) both,evglow 2.4s ease-out}
.ev .ic{width:24px;height:24px;border-radius:7px;display:grid;place-items:center;flex:0 0 auto}.ev .t{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;color:#dfe3ec}.ev .m{font-size:10.5px;color:var(--dim)}
.ev.out{animation:evout .45s ease forwards}
@keyframes evin{from{opacity:0;transform:translateY(12px) scale(.96)}to{opacity:1;transform:none}}@keyframes evout{to{opacity:0;transform:translateX(-16px)}}
@keyframes evglow{0%{box-shadow:0 0 0 1px var(--c),0 0 24px var(--c)}100%{box-shadow:0 10px 40px rgba(0,0,0,.35)}}
.tt{background:#121725;border:1px solid rgba(120,140,200,.25);border-radius:10px;padding:8px 10px;font:12px "Segoe UI","Leelawadee UI",sans-serif;color:#e9ecf2;max-width:320px;white-space:normal;line-height:1.5}
::-webkit-scrollbar{width:6px}::-webkit-scrollbar-thumb{background:#262c3a;border-radius:3px}
</style></head><body>
<div id="g"></div>
<div id="top"><div class="glass" id="askbox"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>
<input id="q" placeholder="Search the brain or ask a question, then press Enter…" autocomplete="off"><span class="kbd">/</span></div>
<div class="glass" id="drop"></div><div class="glass" id="answer"></div></div>
<aside id="left" class="glass">
 <div class="brand"><div class="lg"></div><div><b>Shared Brain</b><span id="up">Loading…</span></div></div>
 <div class="stat"><div><b id="k1">–</b><span>Memories</span></div><div><b id="k2">–</b><span>Lessons</span></div><div><b id="k4" style="color:#ffb27a">–</b><span>To digest</span></div></div>
 <h4>Brain regions<span id="rgall" style="text-transform:none;letter-spacing:0;color:var(--acc)">All</span></h4><div id="regions"></div>
 <h4>Memory tiers</h4><div class="chips" id="tiers"></div>
 <h4>Show</h4><div class="chips" id="shows"></div>
</aside>
<section id="det" class="glass hide"></section>
<div id="tools" class="glass">
 <div class="tb" id="tPanel" data-tip="Left panel"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16"/></svg></div>
 <div class="sep"></div>
 <div class="tb on" id="tRot" data-tip="Auto-rotate (R)"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12a9 9 0 1 1-3-6.7"/><path d="M21 4v5h-5"/></svg></div>
 <div class="tb on" id="tShell" data-tip="Brain shell (B)"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 4a3 3 0 0 0-3 3 3 3 0 0 0-2 5 3 3 0 0 0 2 5 3 3 0 0 0 6 1V5a2 2 0 0 0-3-1zM15 4a3 3 0 0 1 3 3 3 3 0 0 1 2 5 3 3 0 0 1-2 5 3 3 0 0 1-6 1"/></svg></div>
 <div class="tb" id="tLbl" data-tip="All labels (L)"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 7V5h16v2M9 19h6M12 5v14"/></svg></div>
 <div class="tb on" id="tColor" data-tip="Color by region / type (C)"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M12 3a9 9 0 0 0 0 18"/></svg></div>
 <div class="sep"></div>
 <div class="tb" id="tIn" data-tip="Zoom in"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 5v14M5 12h14"/></svg></div>
 <div class="tb" id="tOut" data-tip="Zoom out"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M5 12h14"/></svg></div>
 <div class="tb" id="tFit" data-tip="Fit whole view (F)"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/></svg></div>
 <div class="tb" id="tUp" data-tip="Add files for the brain to learn (or just drag & drop)" onclick="brainUpload()"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 15V3M7 8l5-5 5 5"/><path d="M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/></svg></div>
 <div class="tb" id="tAgent" data-tip="Chat with the brain (Agent)" onclick="window.open('/agent','brainagent','width=560,height=820')"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/></svg></div>
 <div class="tb" id="tLive" data-tip="Live thinking view (Live)"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 12h4l3-8 4 16 3-8h4"/></svg></div>
</div>
<div id="think" class="glass"><i></i><span id="thinktx"></span></div>
<div id="act"></div>
<script src="/static/three.min.js"></script><script src="/static/three-spritetext.min.js"></script><script src="/static/3d-force-graph.min.js"></script>
<script>
/* ---------- knowledge -> brain anatomy ---------- */
let NET=(()=>{const m=new URLSearchParams(location.search).get('mode');if(m)return m==='network';try{return localStorage.getItem('sbMode')==='network'}catch(e){return false}})();
const EMBED=new URLSearchParams(location.search).get('embed')==='1';
if(EMBED){const st=document.createElement('style');st.textContent='#left,#top,#tools,#det,#act,#think,#drop{display:none!important}';document.head.appendChild(st)}
/* inside the app shell: the shell already has the logo, stats, Agent, upload and thinking status */
const INAPP=new URLSearchParams(location.search).get('inapp')==='1';
if(INAPP){const st=document.createElement('style');st.textContent='#left .brand,#left .stat,#tAgent,#tUp,#tLive,#think{display:none!important}#left h4:first-of-type{margin-top:2px}#left{bottom:auto!important;height:auto!important;max-height:calc(100% - 28px)}';document.head.appendChild(st)}
const BRAIN_REG={
 prefrontal:{n:"Prefrontal cortex",f:"Planning · decisions · rules",c:"#f6c453",a:[0,35,95],r:38,lat:false},
 temporal:{n:"Temporal lobe",f:"Knowledge · facts · people",c:"#6aa9f5",a:[86,-20,22],r:30,lat:true},
 hippocampus:{n:"Hippocampus",f:"Short-term memory · recent chats",c:"#b8f05a",a:[38,-16,-6],r:18,lat:true},
 parietal:{n:"Parietal lobe",f:"Episodic memory · older chats",c:"#ff7aa8",a:[0,72,-35],r:38,lat:false},
 cerebellum:{n:"Cerebellum",f:"Skills · how-to",c:"#4cc3b5",a:[0,-62,-100],r:32,lat:false},
 basal:{n:"Basal ganglia",f:"Lessons · learned habits",c:"#22d3ee",a:[22,12,16],r:15,lat:true},
 amygdala:{n:"Amygdala",f:"Preferences · warnings (bugs)",c:"#ef6b8a",a:[40,-30,34],r:12,lat:true},
 thalamus:{n:"Thalamus",f:"Hub of topics / projects",c:"#e9ecf3",a:[0,6,-6],r:32,lat:false},
 occipital:{n:"Occipital lobe",f:"Incoming data · files / documents",c:"#4fc3f7",a:[0,22,-108],r:26,lat:false}};
/* network view: same groups, plain names, laid out on a ring around the topic hub */
const NET_REG=(()=>{const g=[["prefrontal","Plans · decisions","Tasks · rules","#f6c453"],["temporal","Knowledge","Facts · people","#6aa9f5"],["cerebellum","How-to","Steps · how-to","#4cc3b5"],
 ["basal","Lessons","Things AI Learned","#22d3ee"],["amygdala","Preferences · bugs","Things to watch out for","#ef6b8a"],["occipital","Files","Documents you added","#4fc3f7"],
 ["parietal","Older chats","Digested conversations","#ff7aa8"],["hippocampus","Recent","Notes · chats from the last 3 days","#b8f05a"]];const R={};
 g.forEach(([k,n,f,c],i)=>{const a=i/g.length*6.283-1.2;R[k]={n,f,c,a:[Math.cos(a)*125,Math.sin(a)*95,(i%2?-18:18)],r:30,lat:false}});
 R.thalamus={n:"Topics / projects",f:"The hub that links everything",c:"#e9ecf3",a:[0,0,0],r:30,lat:false};return R})();
let REG=NET?NET_REG:BRAIN_REG;
const TY={lesson:["#22d3ee","Lessons"],note:["#b8f05a","Short-term note"],todo:["#5ad48a","Open tasks"],bug:["#ef6b6b","Bug"],decision:["#e9c46a","Decision"],fact:["#6aa9f5","Fact"],convention:["#a98bf0","Rule"],preference:["#e98bb8","Preference"],howto:["#4cc3b5","How-to"],episode:["#8d96a9","Work log"],person:["#f0a070","Person"],conv:["#ff5d8f","Conversation"],turn:["#8b3a4a","Chat message"],entity:["#ffffff","Topic / project"]};
const TIERS={short:["#b8f05a","Short-term"],long:["#6aa9f5","Long-term"],learned:["#22d3ee","Learned"]};
const AG={codex:"Codex",claude:"Claude","claude-code":"Claude Code",chatgpt:"ChatGPT","claude-chat":"Claude Chat",file:"Added files","local-agent":"Brain Agent"};
const NAMES=__BRAIN_PROJECT_LABELS_GRAPH3D__;
const nice=s=>s&&s.startsWith('project:')?(NAMES[s.slice(8)]||s.slice(8).replace(/[-_]+/g,' ')):s;
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function regionOf(n){if(n.kind==='entity')return'thalamus';if(n.src==='file'&&(n.kind==='conv'||n.kind==='turn'))return'occipital';if(n.kind==='conv'||n.kind==='turn'||n.type==='episode')return n.tier==='short'?'hippocampus':'parietal';
 return {note:'hippocampus',decision:'prefrontal',todo:'prefrontal',convention:'prefrontal',fact:'temporal',person:'temporal',howto:'cerebellum',lesson:'basal',preference:'amygdala',bug:'amygdala'}[n.type]||'occipital'}
function hsh(s){let h=2166136261;for(let i=0;i<s.length;i++){h^=s.charCodeAt(i);h=Math.imul(h,16777619)}return (h>>>0)/4294967296}
let SIDE={};function sideOf(n){const sc=n.scope||'';if(SIDE[sc]!==undefined)return SIDE[sc];return hsh(n.id)<.5?-1:1}
function target(n){const R=REG[n.region];const s=R.lat?sideOf(n):(SIDE[n.scope]||0)*.45;const u=hsh(n.id+'a')*6.283,v=Math.acos(2*hsh(n.id+'b')-1),rr=R.r*Math.cbrt(hsh(n.id+'c'));
 return [R.a[0]*(R.lat?s:1)+(R.lat?0:s*40)+rr*Math.sin(v)*Math.cos(u),R.a[1]+rr*Math.cos(v)*.8,R.a[2]+rr*Math.sin(v)*Math.sin(u)]}
/* ---------- state ---------- */
let ALL={nodes:[],links:[]},byId={},adj={},sel=null,hov=null,allLabels=false,byRegionColor=true,showShell=!NET;
let hidRegion=new Set(),hidTier=new Set(),showTurns=false,showCand=true,focusRegion=null,hits=new Set();
const hiN=new Set(),hiL=new Set();
const typeColor=n=>n.kind==='conv'?({codex:'#ff5d8f',file:'#4fc3f7',chatgpt:'#10a37f'}[n.src]||'#ff9f5a'):n.kind==='turn'?'#8b3a4a':TY[n.type][0];
const color=n=>byRegionColor&&n.kind!=='entity'?REG[n.region].c:typeColor(n);
let TOPENT=new Set();
const size=n=>n.kind==='conv'?2.2+Math.sqrt(n.turns||1)*1.1:n.kind==='entity'?1.6+Math.min(5,(adj[n.id]||[]).length*.45):n.type==='lesson'?2.5+n.imp*1.2*(.6+(n.conf||.5)):n.kind==='memory'?1.6+n.imp*1.1:.8;
const dimmed=n=>(hits.size&&!hits.has(n.id))||(focusRegion&&n.region!==focusRegion)||((sel||hov)&&!hiN.has(n.id));
/* ---------- graph ---------- */
const Graph=ForceGraph3D({controlType:'orbit'})(document.getElementById('g')).backgroundColor('#07080c').showNavInfo(false)
 .nodeId('id').nodeVal(size).nodeResolution(10).nodeOpacity(.95).nodeRelSize(2.4).cooldownTime(7000)
 .nodeColor(n=>{const c=color(n);if(n.status==='candidate')return'rgba(34,211,238,.35)';return dimmed(n)?'rgba(90,100,125,.22)':c})
 .nodeLabel(n=>`<div class="tt"><b style="color:${color(n)}">${REG[n.region].n}</b> · ${TY[n.type][1]}<br>${esc((n.kind==='entity'?nice(n.label):n.text||'').slice(0,220))}</div>`)
 .nodeThreeObjectExtend(true)
 .nodeThreeObject(n=>{const glow=born[n.id]||n.id===thinkingConv||hits.has(n.id);const lbl=(n.kind==='entity'&&(TOPENT.has(n.id)||n===hov))||allLabels||n===sel||n===hov||born[n.id]||(hits.has(n.id)&&hits.size<12)||(n.kind==='conv'&&focusRegion===n.region&&!dimmed(n));
   if(!glow&&!lbl)return null;const grp=new THREE.Group();
   if(glow){const r=Math.cbrt(size(n))*3.2;const m=new THREE.Mesh(new THREE.SphereGeometry(r*1.7,24,16),new THREE.MeshBasicMaterial({color:color(n),transparent:true,opacity:hits.has(n.id)?.28:.5,depthWrite:false}));n.__glow=m;grp.add(m)}else n.__glow=null;
   if(lbl){const t=n.kind==='entity'?nice(n.label):(n.label.length>30?n.label.slice(0,29)+'…':n.label);const s=new SpriteText(t);
    s.color=n.kind==='entity'?'#ffffff':'rgba(232,236,244,.92)';s.textHeight=n.kind==='entity'?4.2:2.6;s.fontFace='Segoe UI, Leelawadee UI, sans-serif';s.fontWeight=n.kind==='entity'?'600':'400';
    s.backgroundColor=n.kind==='entity'?false:'rgba(10,12,20,.55)';s.padding=1;s.borderRadius=2;s.center.set(.5,-1.2);grp.add(s)}
   return grp})
 .linkColor(l=>hiL.has(l)?'#c9d6ff':l.k==='origin'?'rgba(34,211,238,.5)':(l.k==='seq'||l.k==='part')?'rgba(217,83,106,.25)':'rgba(140,160,215,.28)')
 .linkOpacity(.3).linkWidth(l=>hiL.has(l)?.6:0).linkVisibility(l=>!(focusRegion&&(l.source.region!==focusRegion&&l.target.region!==focusRegion)))
 .linkDirectionalParticles(l=>hiL.has(l)?3:0).linkDirectionalParticleWidth(1.4).linkDirectionalParticleSpeed(.007).linkDirectionalParticleColor(()=> '#cfe0ff')
 .d3VelocityDecay(.35)
 .onNodeHover(n=>{hov=n;document.getElementById('g').style.cursor=n?'pointer':null;highlight()})
 .onNodeClick(n=>{if(EMBED){try{parent.postMessage({sbFocus:n.id,kind:n.kind},'*')}catch(e){}return}select(n);fly(n)}).onNodeDragEnd(n=>{n.fx=n.x;n.fy=n.y;n.fz=n.z}).onBackgroundClick(()=>{select(null);clearHits()});
Graph.d3Force('charge').strength(-5);Graph.d3Force('center',null);
Graph.d3Force('link').strength(l=>l.k==='part'||l.k==='seq'?.08:.015).distance(18);
function regionForce(){let ns=[];const f=a=>{ns.forEach(n=>{if(n.fx!==undefined)return;const t=n.__t||(n.__t=target(n));const k=.09*a;n.vx+=(t[0]-n.x)*k;n.vy+=(t[1]-n.y)*k;n.vz+=(t[2]-n.z)*k})};f.initialize=x=>ns=x;return f}
Graph.d3Force('region',regionForce());
try{Graph.renderer().setPixelRatio(Math.min(window.devicePixelRatio||1,1.5))}catch(e){}
/* the app shell pauses this view while another tab is shown */
addEventListener('message',e=>{const d=e.data||{};if(d.sbPause===true)Graph.pauseAnimation();else if(d.sbPause===false)Graph.resumeAnimation()});
const ctr=Graph.controls();ctr.autoRotate=true;ctr.autoRotateSpeed=.45;ctr.enableDamping=true;
document.getElementById('g').addEventListener('pointerdown',()=>{if(ctr.autoRotate)toggleRot(false)});
/* ---------- brain shell ---------- */
let shell=null,regionLabels=[];
function buildShell(){const P=[],C=[];const col=new THREE.Color();
 const push=(x,y,z,c)=>{P.push(x,y,z);col.set(c);C.push(col.r,col.g,col.b)};
 for(const s of[-1,1])for(let i=0;i<3400;i++){const u=Math.random()*6.283,v=Math.acos(2*Math.random()-1);let dx=Math.sin(v)*Math.cos(u),dy=Math.cos(v),dz=Math.sin(v)*Math.sin(u);
   if(dx*s<0)dx*=.32; let r=1+.055*Math.sin(9*u+3*v)*Math.sin(13*v)+.03*Math.sin(27*u);
   let x=s*50+dx*68*r,y=18+dy*76*r,z=dz*122*r; if(dy<-.35&&dz>-.3&&Math.abs(dx)>.2){y-=10;x+=s*6}
   if(y<-38&&z<-40)continue; push(x,y,z,'#6f84cf')}
 for(let i=0;i<1300;i++){const u=Math.random()*6.283,v=Math.acos(2*Math.random()-1);const r=1+.06*Math.sin(46*v);push(Math.sin(v)*Math.cos(u)*76*r,-60+Math.cos(v)*30*r,-100+Math.sin(v)*Math.sin(u)*44*r,'#55b9ad')}
 for(let i=0;i<320;i++){const a=Math.random()*6.283,t=Math.random();push(Math.cos(a)*13,-30-t*80,-52-t*16+Math.sin(a)*13,'#6f84cf')}
 const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(P,3));g.setAttribute('color',new THREE.Float32BufferAttribute(C,3));
 shell=new THREE.Points(g,new THREE.PointsMaterial({size:1.35,vertexColors:true,transparent:true,opacity:.3,depthWrite:false,sizeAttenuation:true}));shell.visible=showShell;Graph.scene().add(shell);buildLabels()}
function buildLabels(){regionLabels.forEach(t=>Graph.scene().remove(t));regionLabels=[];
 for(const [k,R] of Object.entries(REG)){for(const s of (R.lat?[-1,1]:[0])){const t=new SpriteText(R.n);t.color=R.c;t.textHeight=4;t.fontFace='Segoe UI, Leelawadee UI, sans-serif';t.material.opacity=.55;t.material.transparent=true;t.position.set(R.a[0]*(R.lat?s:1),R.a[1]+R.r*.9+8,R.a[2]);t.visible=!focusRegion||focusRegion===k;Graph.scene().add(t);t.userData.k=k;regionLabels.push(t)}}}
buildShell();
/* ---------- data ---------- */
async function load(first){const d=await (await fetch('/api/graph',{cache:'no-store'})).json();const old=byId;byId={};adj={};
 const hubOf={};d.edges.forEach(e=>{if(e.k==='rel'&&/^e:project:/.test(e.s))hubOf[e.s.slice(2)]=e.t.slice(2)});
 const hubs=[...new Set(Object.values(hubOf))];SIDE={global:0};Object.entries(hubOf).forEach(([sc,h])=>SIDE[sc]=hubs.indexOf(h)%2?1:-1);
 d.nodes.forEach(n=>{n.region=regionOf(n);if(n.kind==='entity'){if(SIDE[n.label]!==undefined)SIDE['e:'+n.label]=SIDE[n.label]}
  const o=old[n.id];if(o){['x','y','z','vx','vy','vz','fx','fy','fz'].forEach(k=>n[k]=o[k])}
  else{const src=old['c:'+(n.origin||'')];const t=target(n);if(!first&&src&&src.x!==undefined){n.x=src.x;n.y=src.y;n.z=src.z}else{n.x=t[0]+(Math.random()-.5)*4;n.y=t[1]+(Math.random()-.5)*4;n.z=t[2]+(Math.random()-.5)*4}}
  byId[n.id]=n;adj[n.id]=[]});
 const links=d.edges.filter(e=>byId[e.s]&&byId[e.t]).map(e=>({source:e.s,target:e.t,_s:e.s,_t:e.t,k:e.k,w:e.w,label:e.label}));
 links.forEach(l=>{adj[l._s].push([l._t,l]);adj[l._t].push([l._s,l])});
 TOPENT=new Set(d.nodes.filter(n=>n.kind==='entity').sort((a,b)=>adj[b.id].length-adj[a.id].length).slice(0,10).map(n=>n.id));
 const changed=first||d.nodes.length!==ALL.nodes.length||links.length!==ALL.links.length;ALL={nodes:d.nodes,links};
 const th=d.thinker||{};document.getElementById('up').textContent=(th.model?'🧠 '+th.model+' · ':'')+'Updated '+d.now.slice(-5);
 k1.textContent=d.nodes.filter(n=>n.kind==='memory'&&n.status!=='candidate').length;k2.textContent=d.nodes.filter(n=>n.type==='lesson'&&n.status==='active').length;k4.textContent=d.undigested;
 panels();if(changed)apply();if(sel)sel=byId[sel.id]||null}
function visible(n){return !hidRegion.has(n.region)&&!hidTier.has(n.tier)&&(showTurns||n.kind!=='turn')&&(showCand||n.status!=='candidate')}
function apply(){const vis=ALL.nodes.filter(visible);const ids=new Set(vis.map(n=>n.id));Graph.graphData({nodes:vis,links:ALL.links.filter(l=>ids.has(l._s)&&ids.has(l._t))})}
/* perf: only rebuild the per-node 3D objects (glows, labels) when the set that needs them changes */
let _objKey='';
function needObj(n){const g=born[n.id]||n.id===thinkingConv||hits.has(n.id);
 const l=(n.kind==='entity'&&(TOPENT.has(n.id)||n===hov))||allLabels||n===sel||n===hov||born[n.id]||(hits.has(n.id)&&hits.size<12)||(n.kind==='conv'&&focusRegion===n.region&&!dimmed(n));return g?(l?3:1):(l?2:0)}
function objKey(){let k=(allLabels?'A':'')+(byRegionColor?'C':'')+(NET?'N':'');for(const n of Graph.graphData().nodes){const v=needObj(n);if(v)k+=n.id+v+'|'}return k}
function refresh(){Graph.nodeColor(Graph.nodeColor()).linkColor(Graph.linkColor()).linkWidth(Graph.linkWidth()).linkDirectionalParticles(Graph.linkDirectionalParticles()).linkVisibility(Graph.linkVisibility());
 const k=objKey();if(k!==_objKey){_objKey=k;Graph.nodeThreeObject(Graph.nodeThreeObject())}}
function panels(){const cnt={};ALL.nodes.forEach(n=>{if(n.kind!=='turn')cnt[n.region]=(cnt[n.region]||0)+1});
 document.getElementById('regions').innerHTML=Object.entries(REG).filter(([k])=>cnt[k]).map(([k,R])=>`<div class="rg ${hidRegion.has(k)?'off':''} ${focusRegion===k?'on':''}" data-r="${k}"><span class="sw" style="background:${R.c};box-shadow:0 0 10px ${R.c}"></span><span class="nm"><b>${R.n}</b><small>${R.f}</small></span><span class="c">${cnt[k]}</span></div>`).join('');
 document.querySelectorAll('.rg').forEach(e=>{e.onclick=ev=>{const k=e.dataset.r;if(ev.altKey||ev.ctrlKey){hidRegion.has(k)?hidRegion.delete(k):hidRegion.add(k);panels();apply();return}focusOn(focusRegion===k?null:k)}});
 const tc={};ALL.nodes.forEach(n=>tc[n.tier]=(tc[n.tier]||0)+1);
 document.getElementById('tiers').innerHTML=Object.entries(TIERS).map(([k,[c,l]])=>`<span class="chip ${hidTier.has(k)?'':'on'}" data-t="${k}"><span style="color:${c}">●</span> ${l} ${tc[k]||0}</span>`).join('');
 document.querySelectorAll('[data-t]').forEach(e=>e.onclick=()=>{const k=e.dataset.t;hidTier.has(k)?hidTier.delete(k):hidTier.add(k);panels();apply()});
 document.getElementById('shows').innerHTML=`<span class="chip ${showTurns?'on':''}" id="cTurns">Chat messages</span><span class="chip ${showCand?'on':''}" id="cCand">Pending lessons</span>`;
 cTurns.onclick=()=>{showTurns=!showTurns;panels();apply()};cCand.onclick=()=>{showCand=!showCand;panels();apply()}}
rgall.onclick=()=>{hidRegion.clear();focusOn(null)};
function focusOn(k){focusRegion=k;panels();refresh();regionLabels.forEach(t=>t.visible=(!k||t.userData.k===k));
 if(!k){Graph.zoomToFit(900,40);return}const R=REG[k];const p=[R.a[0]*(R.lat?.0:1),R.a[1],R.a[2]];const d=R.r*3.2+90;const len=Math.hypot(...p)||1;
 Graph.cameraPosition({x:p[0]+p[0]/len*d,y:p[1]+p[1]/len*d+30,z:p[2]+p[2]/len*d+40},{x:p[0],y:p[1],z:p[2]},1100)}
/* ---------- selection ---------- */
function highlight(){hiN.clear();hiL.clear();const f=hov||sel;if(f){hiN.add(f.id);(adj[f.id]||[]).forEach(([o,l])=>{hiN.add(o);hiL.add(l)})}refresh()}
function fly(n){const d=n.kind==='entity'?170:n.kind==='conv'?150:125,r=1+d/Math.hypot(n.x||1,n.y||1,n.z||1);Graph.cameraPosition({x:n.x*r,y:n.y*r,z:n.z*r},n,1000)}
function select(n){sel=n;highlight();const P=document.getElementById('det');document.getElementById('tools').classList.toggle('shift',!!n);if(!n){P.classList.add('hide');return}P.classList.remove('hide');
 const R=REG[n.region];const nb=(adj[n.id]||[]).map(([o,l])=>[byId[o],l]).filter(x=>x[0]).sort((a,b)=>(b[1].w||0)-(a[1].w||0));
 let h=`<span class="x" onclick="select(null)">✕</span><h3>${esc(n.kind==='entity'?nice(n.label):n.kind==='conv'?n.label:(TY[n.type][1]))}</h3>
 <div class="where"><span class="sw" style="width:8px;height:8px;border-radius:50%;background:${R.c};display:inline-block;box-shadow:0 0 8px ${R.c}"></span>${R.n} · <span>${R.f}</span></div>`;
 const kv=[];if(n.kind==='memory'){kv.push(['Project',esc(n.scope==='global'?'General':nice(n.scope))],['Importance',n.imp+' / 5'],['Saved by',esc((AG[n.src]||n.src||'').replace('digest:','').replace('local:','Local model '))],['Updated',n.updated])}
 if(n.kind==='conv')kv.push(['from',AG[n.src]||n.src],['messages',n.turns],['Started',n.created],['Recent',n.updated]);
 if(kv.length)h+=`<div class="kv">${kv.map(([a,b])=>`<div><small>${a}</small>${b}</div>`).join('')}</div>`;
 if(n.type==='lesson')h+=n.status==='candidate'?`<div class="sec">Pending · the brain noticed you corrected or instructed AI</div>`:`<div class="sec">Confidence ${Math.round((n.conf||.5)*100)}% · Confirmed ${n.times} times</div><div class="bar"><i style="width:${Math.round((n.conf||.5)*100)}%"></i></div>`;
 if(n.kind!=='entity')h+=`<div class="sec">${n.kind==='conv'?(n.digested?'Digest summary':'Not digested yet'):'Content'}</div><div class="box">${esc(n.text)}</div>`;
 if(n.kind==='conv'){const kids=nb.filter(([o,l])=>l.k==='origin');if(kids.length)h+=`<div class="sec">Knowledge from this chat (${kids.length})</div>`+kids.map(([o])=>`<div class="nb" data-id="${o.id}"><i style="background:${color(o)}"></i><span>${esc(o.label)}</span><span class="s">${REG[o.region].n}</span></div>`).join('')}
 const rest=nb.filter(([o,l])=>l.k!=='origin'&&l.k!=='part'&&l.k!=='seq').slice(0,30);
 if(rest.length)h+=`<div class="sec">Linked to (${rest.length})</div>`+rest.map(([o,l])=>`<div class="nb" data-id="${o.id}"><i style="background:${color(o)}"></i><span>${esc((o.kind==='entity'?nice(o.label):o.label).slice(0,70))}</span><span class="s">${l.k==='sim'?Math.round(l.w*100)+'%':l.k==='rel'?(l.label||'related'):REG[o.region].n}</span></div>`).join('');
 if(n.kind==='conv')h+=`<button class="b" id="bt">${showTurns?'Hide':'Show'}Chat messages</button>`;
 P.innerHTML=h;P.querySelectorAll('.nb').forEach(x=>x.onclick=()=>{const o=byId[x.dataset.id];if(!visible(o)){if(o.kind==='turn')showTurns=true;hidRegion.delete(o.region);hidTier.delete(o.tier);panels();apply()}setTimeout(()=>{select(o);fly(o)},150)});
 const bt=document.getElementById('bt');if(bt)bt.onclick=()=>{showTurns=!showTurns;panels();apply();select(n)}}
/* ---------- search & ask ---------- */
const qi=document.getElementById('q'),drop=document.getElementById('drop'),ans=document.getElementById('answer');let st=null,resIdx=-1,lastRes=[];
function clearHits(){if(hits.size){hits.clear();refresh()}}
function setHits(ids){hits=new Set(ids.filter(i=>byId[i]));refresh()}
qi.oninput=()=>{clearTimeout(st);const v=qi.value.trim();if(!v){drop.style.display='none';ans.style.display='none';clearHits();return}
 st=setTimeout(async()=>{const loc=ALL.nodes.filter(n=>n.kind!=='turn'&&(n.text||n.label||'').toLowerCase().includes(v.toLowerCase())).slice(0,4);
  let sem=[];try{sem=(await (await fetch('/api/search?q='+encodeURIComponent(v))).json()).slice(0,8).map(m=>byId['m'+m.id]).filter(Boolean)}catch(e){}
  lastRes=[...new Map([...sem,...loc].map(n=>[n.id,n])).values()].slice(0,8);resIdx=-1;
  drop.innerHTML=lastRes.length?lastRes.map((n,i)=>`<div class="res" data-i="${i}"><i style="background:${color(n)}"></i><div><div class="t">${esc(n.kind==='entity'?nice(n.label):n.text||n.label)}</div><div class="m">${REG[n.region].n} · ${TY[n.type][1]}</div></div></div>`).join('')+`<div class="res" style="color:var(--acc)" data-ask="1">💬 Ask the brain: “${esc(v)}” (press Enter)</div>`:`<div class="res" style="color:var(--acc)" data-ask="1">💬 Ask the brain: “${esc(v)}” (press Enter)</div>`;
  drop.style.display='block';setHits(lastRes.map(n=>n.id));
  drop.querySelectorAll('.res').forEach(r=>r.onclick=()=>{if(r.dataset.ask)ask();else{const n=lastRes[+r.dataset.i];drop.style.display='none';select(n);fly(n)}})},220)};
qi.onkeydown=e=>{if(e.key==='Enter'){if(resIdx>=0&&lastRes[resIdx]){const n=lastRes[resIdx];drop.style.display='none';select(n);fly(n)}else ask()}
 else if(e.key==='ArrowDown'||e.key==='ArrowUp'){e.preventDefault();resIdx=Math.max(-1,Math.min(lastRes.length-1,resIdx+(e.key==='ArrowDown'?1:-1)));drop.querySelectorAll('.res').forEach((r,i)=>r.classList.toggle('on',i===resIdx))}
 else if(e.key==='Escape'){qi.value='';qi.oninput();qi.blur()}};
async function ask(){const v=qi.value.trim();if(!v)return;drop.style.display='none';ans.style.display='block';ans.innerHTML=`<div class="h">🧠 The brain is thinking…</div><div class="dots"><i></i><i></i><i></i></div>`;
 try{const r=await (await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({q:v})})).json();setHits(r.hits||[]);
  const txt=r.answer?esc(r.answer).replace(/\[?#(\d+)\]?/g,(m,id)=>`<span class="cite" data-id="m${id}">#${id}</span>`):'No local model can answer yet — showing the closest memories instead';
  ans.innerHTML=`<div class="h">🧠 Answer from the brain (local model, no credits)</div><div class="a">${txt}</div>`;
  ans.querySelectorAll('.cite').forEach(c=>c.onclick=()=>{const n=byId[c.dataset.id];if(n){select(n);fly(n)}});
  const tour=(r.cited&&r.cited.length?r.cited:r.hits||[]).map(i=>byId[i]).filter(Boolean).slice(0,4);tour.forEach((n,i)=>setTimeout(()=>{fly(n)},i*1600))}
 catch(e){ans.innerHTML='Cannot answer right now'}}
addEventListener('keydown',e=>{if(e.target===qi)return;const k=e.key.toLowerCase();if(k==='/'){e.preventDefault();qi.focus()}else if(k==='escape'){select(null);clearHits();ans.style.display='none';focusOn(null)}
 else if(k==='r')toggleRot();else if(k==='f')focusOn(null);else if(k==='l')tLbl.onclick();else if(k==='b')tShell.onclick();else if(k==='c')tColor.onclick()});
/* ---------- toolbar ---------- */
function toggleRot(v){ctr.autoRotate=v===undefined?!ctr.autoRotate:v;tRot.classList.toggle('on',ctr.autoRotate)}
tRot.onclick=()=>toggleRot();tFit.onclick=()=>focusOn(null);
/* one view, two layouts: brain anatomy <-> knowledge network (button B) */
function setMode(net,first){NET=net;REG=NET?NET_REG:BRAIN_REG;showShell=!NET;if(shell)shell.visible=showShell;focusRegion=null;
 try{localStorage.setItem('sbMode',NET?'network':'brain')}catch(e){}
 tShell.classList.toggle('on',!NET);tShell.dataset.tip=NET?'Switch to brain layout (B)':'Switch to knowledge network (B)';
 document.title=NET?'Shared Brain · Knowledge network':'Shared Brain';const h=document.querySelector('#rgall').parentNode;h.firstChild.textContent=NET?'Knowledge groups':'Brain regions';
 buildLabels();if(first)return;ALL.nodes.forEach(n=>{n.__t=null;if(n.fx!==undefined){n.fx=n.fy=n.fz=undefined}});panels();refresh();Graph.d3ReheatSimulation();
 Graph.cameraPosition({x:-260,y:120,z:260},{x:0,y:0,z:-10},1200)}
setMode(NET,true);
tShell.onclick=()=>setMode(!NET);
tLbl.onclick=()=>{allLabels=!allLabels;tLbl.classList.toggle('on',allLabels);refresh()};
tColor.onclick=()=>{byRegionColor=!byRegionColor;tColor.classList.toggle('on',byRegionColor);refresh()};
tPanel.onclick=()=>{left.classList.toggle('hide');act.classList.toggle('shift',left.classList.contains('hide'))};
tIn.onclick=()=>{const c=Graph.camera().position;Graph.cameraPosition({x:c.x*.75,y:c.y*.75,z:c.z*.75},null,400)};
tOut.onclick=()=>{const c=Graph.camera().position;Graph.cameraPosition({x:c.x*1.33,y:c.y*1.33,z:c.z*1.33},null,400)};
tLive.onclick=()=>window.open('/live','brainlive','width=430,height=720');
/* ---------- live events / animation ---------- */
const born={};let thinkingConv=null,evSince=-1;
const EK={recall:["🔍","#ffd166","Recalled"],read:["📖","#ffd166","Opened"],context:["🧭","#ffd166","Read overview"],import_chats:["💬","#10a37f","Chats imported"],file_in:["📥","#4fc3f7","New file read"],file_fail:["⚠️","#ef6b6b","Could not read file"],new_fact:["✨","#6aa9f5","New knowledge"],new_decision:["⚖️","#e9c46a","New decision"],new_todo:["📌","#5ad48a","New task"],new_lesson:["🎓","#22d3ee","New lesson"],new_preference:["💗","#e98bb8","Learned about you"],new_convention:["📏","#a98bf0","New rule"],new_howto:["🛠️","#4cc3b5","New how-to"],new_bug:["🐞","#ef6b6b","Bug"],new_note:["⚡","#b8f05a","Short-term note"],reinforce:["🔁","#22d3ee","Lesson reinforced"],confirm:["✅","#22d3ee","Lesson confirmed"],digest:["🧩","#ff5d8f","Chat digested"]};
function toast(e){const k=EK[e.kind];if(!k)return;const A=document.getElementById('act');const d=document.createElement('div');d.className='ev glass';d.style.setProperty('--c',k[1]);
 const R=RETR.has(e.kind),ids=R?(e.conv||'').split(',').filter(x=>byId[x]):[];
 const n=e.memory_id?byId['m'+e.memory_id]:ids.length?byId[ids[0]]:null;const where=n?' · '+REG[n.region].n:'';
 const who=R?`<b style="color:${agentCol(e.agent)}">${esc(agentName(e.agent))}</b> `:'';
 d.innerHTML=`<div class="ic" style="background:${k[1]}22">${k[0]}</div><div><div class="t">${who}<b style="color:${k[1]}">${k[2]}</b> ${esc(e.text)}</div><div class="m">${e.ts}${where}</div></div>`;
 d.onclick=()=>{if(R&&ids.length){hits=new Set(ids);refresh();const t=byId[ids[0]];select(t);fly(t);return}const t=byId[e.memory_id?'m'+e.memory_id:e.conv];if(t){select(t);fly(t)}};A.prepend(d);
 setTimeout(()=>{d.classList.add('out');setTimeout(()=>d.remove(),450)},9000);while(A.children.length>3)A.lastChild.remove()}
/* ---------- data flowing IN (files, AI saving memories) and OUT (AI recalling) of the brain ---------- */
const RETR=new Set(['recall','read','context']);
const PORTS={codex:[.74,.58],claude:[.74,.26],local:[.74,-.06],file:[.74,-.38]};   /* screen-fixed spots (right side) so the source/AI is always visible */
const _v=new THREE.Vector3();
function portPos(k,out){const cam=Graph.camera();_v.set(PORTS[k][0],PORTS[k][1],.5).unproject(cam).sub(cam.position).normalize();const d=cam.position.length()*.5;return out.copy(cam.position).addScaledVector(_v,d)}
const portKey=a=>{a=(a||'').toLowerCase();return a==='file'||a==='chatgpt'||a==='claude-chat'?'file':a.includes('codex')?'codex':a.includes('claude')||a==='chat'?'claude':'local'};
const agentName=a=>({codex:'Codex',claude:'Claude',local:'Brain Agent',file:'Added files'})[portKey(a)];
const agentCol=a=>({codex:'#ff5d8f',claude:'#ff9f5a',local:'#8b9bff',file:'#4fc3f7'})[portKey(a)];
const ports={};let flights=[],bursts=[];
function port(a){const k=portKey(a);if(ports[k])return ports[k];const c=agentCol(a),g=new THREE.Group();portPos(k,g.position);
 const core=new THREE.Mesh(k==='file'?new THREE.BoxGeometry(6,7.6,1.2):new THREE.SphereGeometry(4.2,24,16),new THREE.MeshBasicMaterial({color:c,transparent:true,opacity:.9}));
 const halo=new THREE.Mesh(new THREE.SphereGeometry(9,24,16),new THREE.MeshBasicMaterial({color:c,transparent:true,opacity:.18,depthWrite:false}));
 const ring=new THREE.Mesh(new THREE.TorusGeometry(10,.45,8,48),new THREE.MeshBasicMaterial({color:c,transparent:true,opacity:.6}));
 const t=new SpriteText(agentName(a));t.color=c;t.textHeight=k==='file'?4.6:6;t.fontFace='Segoe UI, Leelawadee UI, sans-serif';t.fontWeight='700';t.position.set(0,15,0);
 const sub=new SpriteText('');sub.color='rgba(230,234,244,.85)';sub.textHeight=3.2;sub.fontFace='Segoe UI, Leelawadee UI, sans-serif';sub.position.set(0,-14,0);
 g.add(core,halo,ring,t,sub);g.visible=false;Graph.scene().add(g);return ports[k]={g,core,halo,ring,sub,last:0,pulse:0,k}}
function wake(a,text){const P=port(a);P.g.visible=true;P.last=performance.now();if(text!==undefined){const q=String(text);P.sub.text=q.length>34?q.slice(0,33)+'…':q}return P}
const nodePos=n=>()=>new THREE.Vector3(n.x||0,n.y||0,n.z||0);
/* one glowing orb with a tail travelling from(): -> to(): along a curve */
function orb(from,to,c,{dur=1400,lift=40,size=1,onEnd}={}){
 const trail=[...Array(7)].map((_,j)=>{const m=new THREE.Mesh(new THREE.SphereGeometry((j?1.6-j*.17:2.3)*size,12,8),new THREE.MeshBasicMaterial({color:j?c:'#ffffff',transparent:true,opacity:j?.55-j*.07:1,depthWrite:false}));Graph.scene().add(m);return m});
 flights.push({from,to,c,trail,t0:performance.now(),dur:dur+Math.random()*400,lift:lift+Math.random()*30,side:(Math.random()-.5)*60,onEnd,hist:[]})}
function burst(pos,c){const m=new THREE.Mesh(new THREE.SphereGeometry(3,20,14),new THREE.MeshBasicMaterial({color:c,transparent:true,opacity:.6,depthWrite:false}));m.position.copy(pos);Graph.scene().add(m);
 const r=new THREE.Mesh(new THREE.TorusGeometry(4,.35,8,40),new THREE.MeshBasicMaterial({color:c,transparent:true,opacity:.8}));r.position.copy(pos);r.lookAt(Graph.camera().position);Graph.scene().add(r);bursts.push({m,r,t0:performance.now()})}
function arrive(id){born[id]=performance.now();refresh();(adj[id]||[]).slice(0,5).forEach(([o,l])=>{if(Graph.graphData().links.includes(l))for(let i=0;i<2;i++)setTimeout(()=>Graph.emitParticle(l),i*200)})}
/* OUT: an AI pulls knowledge */
function retrieve(e){const ids=(e.conv||'').split(',').filter(x=>byId[x]&&visible(byId[x]));const P=wake(e.agent,(e.text||'').replace(/ · \d+ items$/,'')),c=agentCol(e.agent);
 ids.forEach((id,i)=>setTimeout(()=>{const n=byId[id];if(!n)return;arrive(id);orb(nodePos(n),()=>P.g.position,c,{onEnd:()=>P.pulse=performance.now()})},i*140));
 if(!ids.length)P.pulse=performance.now()}
/* IN: a file / chat export / an AI saving something / the local model extracting knowledge */
function inflow(e){const t=performance.now();
 if(e.kind==='file_in'||e.kind==='import_chats'){const P=wake(e.agent||'file',(e.text||'').split(' · ')[0]);P.pulse=t;const n=e.conv&&byId[e.conv];
  const cnt=Math.min(12,Math.max(4,parseInt(((e.text||'').match(/(\d+)\s*(parts|chats|files)/i)||[])[1]||6)));
  for(let i=0;i<cnt;i++)setTimeout(()=>{const tgt=n?nodePos(n):()=>new THREE.Vector3(...REG.occipital.a);
   orb(()=>P.g.position.clone(),tgt,agentCol('file'),{dur:1500,lift:25,onEnd:()=>{const p=tgt();burst(p,agentCol('file'));if(n&&i===cnt-1)arrive(n.id)}})},i*170);return true}
 if(e.memory_id&&(e.kind.startsWith('new_')||e.kind==='reinforce'||e.kind==='confirm')){const n=byId['m'+e.memory_id];if(!n)return false;const k=EK[e.kind]||['', '#ffffff'];
  const local=(e.agent||'').startsWith('local:')||(e.agent||'').startsWith('digest');const src=local&&e.conv&&byId[e.conv]?nodePos(byId[e.conv]):null;
  if(src){orb(src,nodePos(n),k[1],{dur:1100,lift:15,size:.8,onEnd:()=>{burst(nodePos(n)(),k[1]);arrive(n.id)}});return true}   /* knowledge extracted from a chat/file */
  if(!local){const P=wake(e.agent,'Save: '+(e.text||''));P.pulse=t;orb(()=>P.g.position.clone(),nodePos(n),k[1],{onEnd:()=>{burst(nodePos(n)(),k[1]);arrive(n.id)}});return true}}
 return false}
/* client side: the moment a file is dropped on this window */
window.onBrainDrop=files=>{const P=wake('file',files.length>1?files.length+' Files':files[0].name);P.pulse=performance.now();
 for(let i=0;i<Math.min(8,files.length*3);i++)setTimeout(()=>orb(()=>{const c=Graph.camera();_v.set((Math.random()-.5)*.6,-.95,.5).unproject(c).sub(c.position).normalize();return c.position.clone().addScaledVector(_v,c.position.length()*.5)},()=>P.g.position.clone(),'#4fc3f7',{dur:900,lift:10,size:.7,onEnd:()=>P.pulse=performance.now()}),i*120)};
function animRetrieval(t){
 flights=flights.filter(f=>{const k=Math.min(1,(t-f.t0)/f.dur),e=k<.5?2*k*k:1-Math.pow(-2*k+2,2)/2,u=1-e,a=f.a||(f.a=f.from()),b=f.to();
  const mid=a.clone().add(b).multiplyScalar(.5);mid.y+=f.lift;mid.z+=f.side;
  const p=new THREE.Vector3(u*u*a.x+2*u*e*mid.x+e*e*b.x,u*u*a.y+2*u*e*mid.y+e*e*b.y,u*u*a.z+2*u*e*mid.z+e*e*b.z);
  f.hist.unshift(p);f.hist.length=Math.min(f.hist.length,f.trail.length*3);
  f.trail.forEach((m,j)=>{const h=f.hist[Math.min(j*3,f.hist.length-1)];m.position.copy(h)});
  if(k>=1){f.trail.forEach(m=>{Graph.scene().remove(m);m.geometry.dispose();m.material.dispose()});if(f.onEnd)f.onEnd();return false}return true});
 bursts=bursts.filter(b=>{const k=(t-b.t0)/900;if(k>=1){[b.m,b.r].forEach(o=>{Graph.scene().remove(o);o.geometry.dispose();o.material.dispose()});return false}
  const s=1+k*4;b.m.scale.set(s,s,s);b.m.material.opacity=.55*(1-k);b.r.scale.set(1+k*5,1+k*5,1+k*5);b.r.material.opacity=.8*(1-k);return true});
 for(const k in ports){const P=ports[k];if(!P.g.visible)continue;portPos(k,P.g.position);const age=t-P.last,pk=Math.max(0,1-(t-P.pulse)/600);
  const fade=age>6000?Math.max(0,1-(age-6000)/1200):1;if(fade<=0){P.g.visible=false;continue}
  const s=1+pk*.6+Math.sin(t/300)*.05;P.core.scale.set(s,s,s);P.halo.scale.set(1+pk*.8,1+pk*.8,1+pk*.8);P.halo.material.opacity=(.16+pk*.35)*fade;
  P.core.material.opacity=.9*fade;P.ring.material.opacity=.6*fade;P.ring.rotation.x=t/900;P.ring.rotation.y=t/1300;if(k==='file')P.core.rotation.y=t/700;
  P.g.children.forEach(o=>{if(o.material&&o.material.map){o.material.opacity=fade}})}}
async function pollEvents(){try{const r=await (await fetch('/api/events?since='+Math.max(evSince,0),{cache:'no-store'})).json();
 const th=r.thinker||{};const tb=document.getElementById('think');const nt=th.state==='thinking'&&th.conv?th.conv:null;
 tb.style.display=th.state==='thinking'?'flex':'none';thinktx.textContent=(th.doing||'Thinking')+(th.model?' · '+th.model:'');
 let need=false;if(nt!==thinkingConv){thinkingConv=nt;need=true}
 if(evSince<0){evSince=0;r.events.forEach(e=>evSince=Math.max(evSince,e.id));if(need)refresh();return}
 const fr=r.events.filter(e=>e.id>evSince);fr.forEach(e=>evSince=Math.max(evSince,e.id));
 if(fr.some(e=>!RETR.has(e.kind)&&((e.memory_id&&!byId['m'+e.memory_id])||(e.conv&&!byId[e.conv])||e.kind==='import_chats')))await load(false);
 fr.forEach(e=>{toast(e);if(RETR.has(e.kind)){retrieve(e);return}if(inflow(e))return;const id=e.memory_id?'m'+e.memory_id:((e.kind==='digest'||e.kind==='file_in')?e.conv:null);if(id&&byId[id]){born[id]=performance.now();need=true;
  setTimeout(()=>(adj[id]||[]).forEach(([o,l])=>{if(Graph.graphData().links.includes(l))for(let i=0;i<3;i++)setTimeout(()=>Graph.emitParticle(l),i*220)}),500)}});
 if(need)refresh()}catch(e){}}
setInterval(pollEvents,2500);
(function anim(){const t=performance.now();let done=false;animRetrieval(t);
 for(const id in born){const n=byId[id];const k=(t-born[id])/2800;if(!n||k>=1){delete born[id];done=true;continue}if(n.__glow){const s=.3+k*2.6;n.__glow.scale.set(s,s,s);n.__glow.material.opacity=.75*(1-k)}}
 const tn=thinkingConv&&byId[thinkingConv];if(tn&&tn.__glow&&!born[thinkingConv]){const s=1.2+Math.sin(t/260)*.35;tn.__glow.scale.set(s,s,s);tn.__glow.material.opacity=.22+Math.sin(t/260)*.12}
 hits.forEach(id=>{const n=byId[id];if(n&&n.__glow&&!born[id]){const s=1+Math.sin(t/400+hsh(id)*6)*.18;n.__glow.scale.set(s,s,s)}});
 if(shell&&showShell)shell.material.opacity=.26+Math.sin(t/1800)*.05+(thinkingConv?.08:0);
 if(done)refresh();requestAnimationFrame(anim)})();
load(true).then(()=>{const f=new URLSearchParams(location.search).get('focus');
 if(EMBED){toggleRot(true);setTimeout(()=>Graph.cameraPosition({x:-190,y:70,z:300},{x:0,y:0,z:0},1400),500)}
 else if(f&&byId[f]){setTimeout(()=>{toggleRot(false);select(byId[f]);fly(byId[f])},1500)}else setTimeout(()=>{Graph.cameraPosition({x:-260,y:120,z:260},{x:0,y:0,z:-10},1400)},600);pollEvents()});
addEventListener('focus',()=>{const f=new URLSearchParams(location.search).get('focus');});setInterval(()=>load(false),60000);
</script></body></html>
"""

AGENT_HTML = r"""<!doctype html><html lang="th"><head><meta charset="utf-8"><title>Brain Agent</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#08090d;--pan:#10131b;--line:rgba(120,140,200,.14);--txt:#e9ecf3;--mut:#8b93a7;--dim:#5a6276;--acc:#8fb4ff}
*{box-sizing:border-box}html,body{margin:0;height:100%}
body{background:radial-gradient(700px 420px at 50% -10%,#18203a 0%,var(--bg) 60%);color:var(--txt);font:14px/1.6 "Segoe UI Variable Text","Segoe UI","Leelawadee UI",sans-serif;display:flex;flex-direction:column;-webkit-font-smoothing:antialiased}
header{display:flex;align-items:center;gap:10px;padding:14px 18px;border-bottom:1px solid var(--line)}
.lg{width:30px;height:30px;border-radius:9px;background:radial-gradient(circle at 30% 30%,#c4b5ff,#5b7cff 60%,#2c2f6e);box-shadow:0 0 16px rgba(120,140,255,.45)}
header b{font-size:15px}header span{display:block;font-size:11px;color:var(--mut)}
header .r{margin-left:auto;display:flex;gap:6px}
.hb{background:rgba(255,255,255,.04);border:1px solid var(--line);color:#cfd4df;border-radius:9px;padding:5px 10px;font:inherit;font-size:12px;cursor:pointer}.hb:hover{border-color:rgba(143,180,255,.4)}
#chat{flex:1;overflow:auto;padding:18px 18px 8px;scroll-behavior:smooth}
.wel{text-align:center;margin:8vh auto 0;max-width:460px}.wel .orb{width:74px;height:74px;margin:0 auto 14px;border-radius:50%;background:radial-gradient(circle at 35% 30%,#d7ccff,#6b86ff 55%,#23265c);box-shadow:0 0 40px rgba(120,140,255,.55);animation:fl 4s ease-in-out infinite}
@keyframes fl{50%{transform:translateY(-6px);box-shadow:0 0 60px rgba(150,170,255,.7)}}
.wel h2{margin:0 0 4px;font-size:19px}.wel p{color:var(--mut);margin:0 0 16px;font-size:13px}
.sug{display:flex;flex-wrap:wrap;gap:8px;justify-content:center}.sug span{border:1px solid var(--line);background:rgba(255,255,255,.03);border-radius:99px;padding:6px 12px;font-size:12.5px;cursor:pointer}.sug span:hover{border-color:rgba(143,180,255,.45);background:rgba(143,180,255,.08)}
.msg{display:flex;gap:10px;margin:14px 0;animation:in .35s ease both}@keyframes in{from{opacity:0;transform:translateY(6px)}}
.msg.u{justify-content:flex-end}.msg.u .bub{background:linear-gradient(135deg,#3a4fd0,#5b46c7);border:0;border-radius:16px 16px 4px 16px;max-width:78%}
.av{width:28px;height:28px;border-radius:50%;flex:0 0 auto;background:radial-gradient(circle at 35% 30%,#d7ccff,#6b86ff 55%,#23265c);margin-top:2px}
.bub{background:var(--pan);border:1px solid var(--line);border-radius:4px 16px 16px 16px;padding:10px 14px;max-width:86%;word-break:break-word}
.bub p{margin:0 0 8px}.bub p:last-child{margin:0}.bub ul,.bub ol{margin:4px 0 8px;padding-left:20px}.bub code{background:rgba(255,255,255,.07);border-radius:5px;padding:1px 5px;font-size:12.5px}
.bub b{color:#fff}
.steps{display:flex;flex-direction:column;gap:4px;margin-bottom:8px}
.st{font-size:12px;color:var(--mut);display:flex;align-items:center;gap:7px;cursor:pointer}.st i{width:16px;height:16px;border-radius:5px;display:grid;place-items:center;font-style:normal;font-size:10px;background:rgba(143,180,255,.12);color:var(--acc)}
.pv{display:none;white-space:pre-wrap;font-size:11.5px;color:var(--dim);background:rgba(255,255,255,.02);border:1px solid var(--line);border-radius:8px;padding:6px 8px;margin:2px 0 4px 23px}
.st.open + .pv{display:block}
.st.run i{animation:sp 1s linear infinite}@keyframes sp{to{transform:rotate(360deg)}}
.cite{display:inline-block;background:rgba(143,180,255,.14);color:var(--acc);border-radius:6px;padding:0 6px;margin:0 1px;cursor:pointer;font-size:12px}
.ind{display:flex;align-items:center;gap:9px;font-size:12px;color:var(--mut);margin:2px 0 8px;flex-wrap:wrap}
.ind .sp{width:13px;height:13px;border-radius:50%;border:2px solid rgba(143,180,255,.25);border-top-color:var(--acc);animation:sp .8s linear infinite;flex:none}
.ind .lb{color:#d5dbe8}.ind .tm{margin-left:auto;font-variant-numeric:tabular-nums;color:var(--dim)}
.ind .pg{flex-basis:100%;height:3px;background:rgba(255,255,255,.06);border-radius:2px;overflow:hidden}.ind .pg i{display:block;height:100%;width:0;background:linear-gradient(90deg,#4f6bff,#8fb4ff);transition:width .3s}
.ind.done{color:var(--dim)}.ind.done .sp,.ind.done .pg{display:none}
.dots i{display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--acc);margin:0 2px;animation:b 1s infinite}.dots i:nth-child(2){animation-delay:.15s}.dots i:nth-child(3){animation-delay:.3s}@keyframes b{50%{transform:translateY(-4px);opacity:.4}}
footer{padding:10px 16px 16px}
.inp{display:flex;align-items:flex-end;gap:8px;background:var(--pan);border:1px solid var(--line);border-radius:16px;padding:8px 8px 8px 14px;box-shadow:0 8px 30px rgba(0,0,0,.3)}
.inp:focus-within{border-color:rgba(143,180,255,.45)}
textarea{flex:1;background:none;border:0;outline:none;color:var(--txt);font:inherit;resize:none;max-height:140px;min-height:24px;padding:4px 0}
.send{width:36px;height:36px;border-radius:11px;border:0;background:linear-gradient(135deg,#4f6bff,#7a5cff);color:#fff;cursor:pointer;display:grid;place-items:center}.send:disabled{opacity:.4;cursor:default}
.note{text-align:center;font-size:11px;color:var(--dim);margin-top:6px}
::-webkit-scrollbar{width:6px}::-webkit-scrollbar-thumb{background:#262c3a;border-radius:3px}
</style></head><body>
<header><div class="lg"></div><div><b>Brain Agent</b><span id="st">Local model · no credits Claude/Codex</span></div>
<div class="r"><button class="hb" onclick="window.open('/graph','brain3d')">Brain 3D ↗</button><button class="hb" onclick="brainUpload()" title="Add a file for the brain to read, then ask Agent ">📎 Files</button><button class="hb" id="newc">New chat</button></div></header>
<div id="chat"></div>
<footer><div class="inp"><textarea id="t" rows="1" placeholder="Ask anything about your work, memories or past chats…"></textarea>
<button class="send" id="go"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M5 12h14M13 6l6 6-6 6"/></svg></button></div>
<div class="note">Agent only reads the Shared Brain on this PC · Enter to send · Shift+Enter for a new line</div></footer>
<script>
const SUG=__BRAIN_AGENT_SUGGESTIONS__;
const TOOL={search_memory:["🔎","Search memory"],search_chats:["💬","Search chats"],read_chat:["📖","Read chat"],list_items:["📋","List items"],recent_chats:["🕘","Recent chats"],remember:["💾","Save memory"]};
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const chat=document.getElementById('chat'),t=document.getElementById('t'),go=document.getElementById('go');
let hist=[];try{hist=JSON.parse(sessionStorage.getItem('agentHist')||'[]')}catch(e){}
function save(){try{sessionStorage.setItem('agentHist',JSON.stringify(hist.slice(-30)))}catch(e){}}
function md(s){s=esc(s);s=s.replace(/\*\*(.+?)\*\*/g,'<b>$1</b>').replace(/`([^`]+)`/g,'<code>$1</code>');
 const lines=s.split('\n');let out='',list=null;
 for(const l of lines){const m=l.match(/^\s*(?:[-*•]|(\d+)[.)])\s+(.*)/);if(m){const tag=m[1]?'ol':'ul';if(list!==tag){if(list)out+=`</${list}>`;out+=`<${tag}>`;list=tag}out+=`<li>${m[2]}</li>`}else{if(list){out+=`</${list}>`;list=null}if(l.trim())out+=`<p>${l}</p>`}}
 if(list)out+=`</${list}>`;return out.replace(/\[?#(\d+)\]?/g,(m,id)=>`<span class="cite" data-id="${id}" title="Open in Brain 3D">#${id}</span>`)}
function bindCites(el){el.querySelectorAll('.cite').forEach(c=>c.onclick=()=>window.open('/graph?focus=m'+c.dataset.id,'brain3d'))}
function welcome(){chat.innerHTML=`<div class="wel"><div class="orb"></div><h2>Ask your brain anything</h2><p>Agent runs on your PC and searches your memories, lessons and past chats with Codex/Claude for you</p><div class="sug">${SUG.map(s=>`<span>${esc(s)}</span>`).join('')}</div></div>`;
 chat.querySelectorAll('.sug span').forEach(s=>s.onclick=()=>{t.value=s.textContent;send()})}
function addUser(x){const d=document.createElement('div');d.className='msg u';d.innerHTML=`<div class="bub">${esc(x).replace(/\n/g,'<br>')}</div>`;chat.appendChild(d)}
function addBot(text){const d=document.createElement('div');d.className='msg';d.innerHTML=`<div class="av"></div><div class="bub">${text!==undefined?md(text):''}</div>`;chat.appendChild(d);bindCites(d);return d.querySelector('.bub')}
function render(){if(!hist.length)return welcome();chat.innerHTML='';hist.forEach(m=>m.role==='user'?addUser(m.content):addBot(m.content));chat.scrollTop=1e9}
async function send(){const q=t.value.trim();if(!q||go.disabled)return;if(!hist.length)chat.innerHTML='';t.value='';t.style.height='';
 hist.push({role:'user',content:q});addUser(q);const b=addBot();
 b.innerHTML=`<div class="ind"><span class="sp"></span><span class="lb">Starting…</span><span class="tm"></span><div class="pg"><i></i></div></div><div class="steps"></div><div class="body"></div>`;
 const ind=b.querySelector('.ind'),lb=ind.querySelector('.lb'),tm=ind.querySelector('.tm'),pg=ind.querySelector('.pg i'),steps=b.querySelector('.steps'),body=b.querySelector('.body');
 chat.scrollTop=1e9;go.disabled=true;let last=null,raw='',etaEnd=0;const t0=Date.now();
 const fmt=x=>x<60?Math.round(x)+'s':Math.floor(x/60)+'m '+String(Math.round(x%60)).padStart(2,'0')+'s';
 const tick=setInterval(()=>{const el=(Date.now()-t0)/1000,left=etaEnd?Math.max(0,(etaEnd-Date.now())/1000):0;
  tm.textContent=fmt(el)+(etaEnd?(left>1?' · ~'+fmt(left)+' left':' · almost done…'):'');pg.style.width=etaEnd?Math.min(96,el/((el+left)||1)*100)+'%':'8%'},250);
 const phase=(label,eta)=>{lb.textContent=label;if(eta!==undefined)etaEnd=Date.now()+Math.max(1,eta)*1000};
 let mdT=null;const paint=()=>{mdT=null;body.innerHTML=md(raw);chat.scrollTop=1e9};
 try{const res=await fetch('/api/agent',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({messages:hist})});
  const rd=res.body.getReader(),dec=new TextDecoder();let buf='';
  for(;;){const {value,done}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});let i;
   while((i=buf.indexOf('\n'))>=0){const line=buf.slice(0,i);buf=buf.slice(i+1);if(!line.trim())continue;const e=JSON.parse(line);
    if(e.type==='status')phase(e.label||'Thinking…',e.eta);
    else if(e.type==='step'){const k=TOOL[e.tool]||['⚙️',e.tool];const a=Object.values(e.args||{}).filter(x=>typeof x!=='object').join(' · ');
     phase(k[1]+(a?': '+a:'')+'…');
     const s=document.createElement('div');s.className='st run';s.innerHTML=`<i>${k[0]}</i>${k[1]}${a?': <span style="color:#cfd4df">'+esc(a)+'</span>':''}`;const pv=document.createElement('div');pv.className='pv';steps.append(s,pv);s.onclick=()=>s.classList.toggle('open');last=[s,pv]}
    else if(e.type==='result'&&last){last[0].classList.remove('run');last[1].textContent=e.preview}
    else if(e.type==='token'){raw+=e.text;if(!mdT)mdT=setTimeout(paint,90)}
    else if(e.type==='reset'){raw='';body.innerHTML=''}
    else if(e.type==='answer'){clearTimeout(mdT);body.innerHTML=md(e.text);bindCites(body);hist.push({role:'assistant',content:e.text});save();
     ind.classList.add('done');lb.textContent='Answered in '+fmt(e.secs||(Date.now()-t0)/1000);tm.textContent=''}
    chat.scrollTop=1e9}}}
 catch(e){body.textContent='Cannot reach the brain: '+e;ind.classList.add('done');lb.textContent='Stopped'}
 clearInterval(tick);if(!ind.classList.contains('done')){ind.classList.add('done');lb.textContent='Done';tm.textContent=''}
 go.disabled=false;t.focus()}
t.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send()}});
t.addEventListener('input',()=>{t.style.height='auto';t.style.height=Math.min(140,t.scrollHeight)+'px'});
go.onclick=send;document.getElementById('newc').onclick=()=>{hist=[];save();welcome()};
fetch('/api/thinker').then(r=>r.json()).then(th=>{document.getElementById('st').textContent=(th.model?th.model:'No model yet')+' · Runs locally · uses no Claude/Codex credits'}).catch(()=>{});
render();t.focus();

;(()=>{const q=new URLSearchParams(location.search).get('q');if(q){t.value=q;t.focus()}})();
</script></body></html>
"""

LIVE_HTML = r"""<!doctype html><html lang="th"><head><meta charset="utf-8"><title>Brain Live</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#0b0d12;--line:#20253a;--txt:#e9ecf2;--mut:#8a92a4;--dim:#5b6376}
*{box-sizing:border-box}html,body{margin:0;height:100%;overflow:hidden}
body{background:var(--bg);color:var(--txt);font:13px/1.45 "Segoe UI Variable Text","Segoe UI","Leelawadee UI",sans-serif;display:flex;flex-direction:column}
#cv{width:100%;height:250px;display:block;flex:0 0 auto}
.st{padding:0 16px 10px;text-align:center}
.st b{font-size:15px;display:block}.st span{color:var(--mut);font-size:12px}
.chips{display:flex;gap:6px;justify-content:center;margin-top:8px;flex-wrap:wrap}.chip{background:#141826;border:1px solid var(--line);border-radius:99px;padding:3px 10px;font-size:11.5px;color:#c9cfdb}.chip b{display:inline;font-size:12px;margin-right:3px}
h4{margin:6px 16px 4px;font-size:10.5px;color:var(--dim);text-transform:uppercase;letter-spacing:.6px}
#feed{flex:1;overflow:auto;padding:0 12px 14px}
.ev{display:flex;gap:10px;padding:9px 10px;margin:6px 0;border-radius:10px;background:#121623;border:1px solid var(--line);animation:in .6s cubic-bezier(.2,.9,.3,1.3) both}
.ev.glow{animation:in .6s cubic-bezier(.2,.9,.3,1.3) both,glow 2.4s ease-out}
.ev .ic{width:26px;height:26px;border-radius:8px;display:grid;place-items:center;flex:0 0 auto;font-size:14px}
.ev .t{font-size:12.5px;color:#dfe3ec;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}
.ev .m{font-size:10.5px;color:var(--dim);margin-top:2px}
@keyframes in{from{opacity:0;transform:translateY(-14px) scale(.96)}to{opacity:1;transform:none}}
@keyframes glow{0%{box-shadow:0 0 0 1px var(--c),0 0 26px var(--c)}100%{box-shadow:0 0 0 0 transparent}}
.empty{color:var(--dim);text-align:center;padding:20px}
::-webkit-scrollbar{width:6px}::-webkit-scrollbar-thumb{background:#262c3a;border-radius:3px}
</style></head><body>
<canvas id="cv"></canvas>
<div class="st"><b id="state">Connecting…</b><span id="doing">&nbsp;</span>
<div class="chips"><span class="chip"><b id="c1">0</b>New knowledge</span><span class="chip"><b id="c2">0</b>Lesson reinforced</span><span class="chip"><b id="c3">0</b>Chats digested</span><span class="chip"><b id="c4">–</b>To digest</span></div></div>
<h4>Brain activity (live)</h4><div id="feed"><div class="empty">Waiting for the brain…</div></div>
<script>
const K={recall:["🔍","#ffd166","Recalled"],read:["📖","#ffd166","Opened"],context:["🧭","#ffd166","Read overview"],import_chats:["💬","#10a37f","Chats imported"],file_in:["📥","#4fc3f7","New file read"],file_fail:["⚠️","#ef6b6b","Could not read file"],new_fact:["✨","#6aa9f5","New knowledge"],new_decision:["⚖️","#e9c46a","New decision"],new_todo:["📌","#5ad48a","New task"],new_lesson:["🎓","#22d3ee","New lesson"],new_preference:["💗","#e98bb8","Learned about you"],new_convention:["📏","#a98bf0","New rule"],new_howto:["🛠️","#4cc3b5","New how-to"],new_bug:["🐞","#ef6b6b","Bugs found"],new_episode:["🗒️","#8d96a9","Work log"],new_note:["⚡","#b8f05a","Short-term note"],new_person:["👤","#f0a070","Person"],
 reinforce:["🔁","#22d3ee","Lesson reinforced"],confirm:["✅","#22d3ee","Lesson confirmed"],refresh:["♻️","#8a92a4","Refreshed memory"],digest:["🧩","#ff5d8f","Chat digested"],thinking:["🧠","#ff9f5a","Started thinking"],forget:["🗑️","#ef6b6b","Forget"]};
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const cv=document.getElementById('cv'),ctx=cv.getContext('2d');let W,H,DPR=devicePixelRatio||1;
function rs(){W=cv.clientWidth;H=cv.clientHeight;cv.width=W*DPR;cv.height=H*DPR}addEventListener('resize',rs);rs();
// neuron field
const N=70,P=[...Array(N)].map(()=>({a:Math.random()*6.28,r:30+Math.random()*80,s:(Math.random()*.6+.2)*(Math.random()<.5?-1:1),z:Math.random()}));
let energy=.15,target=.15,sparks=[],rings=[],t0=performance.now();
function spark(color){const a=Math.random()*6.28;sparks.push({x:W/2+Math.cos(a)*W*.6,y:H/2+Math.sin(a)*H*.7,c:color,t:0});}
function ring(color){rings.push({c:color,t:0})}
let outs=[];function sparkOut(color){const a=Math.random()*6.28;outs.push({a,c:color,t:0})}
function frame(now){const dt=Math.min(.05,(now-t0)/1000);t0=now;energy+=(target-energy)*dt*2;
 ctx.setTransform(DPR,0,0,DPR,0,0);ctx.fillStyle='rgba(11,13,18,.35)';ctx.fillRect(0,0,W,H);
 const cx=W/2,cy=H/2,pts=[];
 P.forEach(p=>{p.a+=p.s*dt*(.3+energy*2.2);const r=p.r*(1+Math.sin(now/900+p.z*6)*.06*energy*4);const x=cx+Math.cos(p.a)*r*1.35,y=cy+Math.sin(p.a)*r*.8;pts.push([x,y,p])});
 ctx.lineWidth=.6;for(let i=0;i<N;i++)for(let j=i+1;j<N;j+=3){const a=pts[i],b=pts[j],d=Math.hypot(a[0]-b[0],a[1]-b[1]);if(d<48){ctx.strokeStyle=`rgba(120,150,230,${(1-d/48)*(.12+energy*.5)})`;ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke()}}
 pts.forEach(([x,y,p])=>{ctx.fillStyle=`rgba(${150+p.z*80|0},${180+p.z*60|0},255,${.35+energy*.6})`;ctx.beginPath();ctx.arc(x,y,1.1+p.z*1.6,0,7);ctx.fill()});
 const g=ctx.createRadialGradient(cx,cy,0,cx,cy,46+energy*40);g.addColorStop(0,`rgba(170,140,255,${.55+energy*.4})`);g.addColorStop(.4,`rgba(90,120,255,${.18+energy*.3})`);g.addColorStop(1,'rgba(0,0,0,0)');ctx.fillStyle=g;ctx.beginPath();ctx.arc(cx,cy,90+energy*40,0,7);ctx.fill();
 sparks=sparks.filter(s=>{s.t+=dt*1.2;const k=Math.min(1,s.t);const x=s.x+(cx-s.x)*k*k,y=s.y+(cy-s.y)*k*k;ctx.fillStyle=s.c;ctx.shadowColor=s.c;ctx.shadowBlur=14;ctx.beginPath();ctx.arc(x,y,3.2,0,7);ctx.fill();ctx.shadowBlur=0;if(k>=1){ring(s.c);return false}return true});
 outs=outs.filter(s=>{s.t+=dt*1.1;const k=Math.min(1,s.t),e=k*k;const x=cx+Math.cos(s.a)*W*.62*e,y=cy+Math.sin(s.a)*H*.7*e;
  ctx.fillStyle=s.c;ctx.shadowColor=s.c;ctx.shadowBlur=16;ctx.beginPath();ctx.arc(x,y,3.4*(1-k*.5),0,7);ctx.fill();
  ctx.strokeStyle=s.c;ctx.globalAlpha=.35*(1-k);ctx.lineWidth=1.6;ctx.beginPath();ctx.moveTo(cx+Math.cos(s.a)*W*.62*e*.55,cy+Math.sin(s.a)*H*.7*e*.55);ctx.lineTo(x,y);ctx.stroke();ctx.globalAlpha=1;ctx.shadowBlur=0;return k<1});
 rings=rings.filter(r=>{r.t+=dt;const k=r.t/1.4;ctx.strokeStyle=r.c;ctx.globalAlpha=Math.max(0,1-k);ctx.lineWidth=2.2;ctx.beginPath();ctx.ellipse(cx,cy,20+k*150,12+k*90,0,0,7);ctx.stroke();ctx.globalAlpha=1;return k<1});
 requestAnimationFrame(frame)}requestAnimationFrame(frame);
let since=0,first=true,cnt={n:0,r:0,d:0};
function card(e,fresh){const k=K[e.kind]||["•","#8a92a4",e.kind];const d=document.createElement('div');d.className='ev'+(fresh?' glow':'');d.style.setProperty('--c',k[1]);
 d.innerHTML=`<div class="ic" style="background:${k[1]}22">${k[0]}</div><div><div class="t"><b style="color:${k[1]}">${k[2]}</b> ${esc(e.text)}</div><div class="m">${e.ts} · ${esc((e.agent||'').replace('local:','Local model '))}</div></div>`;return d}
async function poll(){try{const r=await (await fetch('/api/events?since='+since,{cache:'no-store'})).json();const th=r.thinker||{};
 const st=document.getElementById('state'),dg=document.getElementById('doing');
 if(!th.model){st.textContent='No local model yet';target=.12}else if(th.state==='thinking'){st.textContent='🧠 Thinking ('+th.model+')';target=.9}else if(th.state==='idle'){st.textContent='😌 idle ('+th.model+')';target=.2}else{st.textContent='⏳ '+th.state;target=.1}
 dg.textContent=th.doing||(th.last?'last thought '+th.last:' ');
 const feed=document.getElementById('feed');if(r.events.length&&feed.querySelector('.empty'))feed.innerHTML='';
 r.events.forEach(e=>{since=Math.max(since,e.id);const k=K[e.kind]||["","#8a92a4"];
  if(e.kind.startsWith('new_'))cnt.n++;if(e.kind==='reinforce'||e.kind==='confirm')cnt.r++;if(e.kind==='digest')cnt.d++;
  feed.prepend(card(e,!first));
  if(!first){if(['recall','read','context'].includes(e.kind)){const n=Math.min(8,Math.max(2,(e.conv||'').split(',').filter(Boolean).length));target=Math.max(target,.6);setTimeout(()=>target=.2,2500);
    for(let i=0;i<n;i++)setTimeout(()=>sparkOut(k[1]),i*120)}else{spark(k[1]);if(e.kind!=='thinking')setTimeout(()=>spark(k[1]),180)}}});
 while(feed.children.length>80)feed.lastChild.remove();
 c1.textContent=cnt.n;c2.textContent=cnt.r;c3.textContent=cnt.d;first=false}
 catch(e){document.getElementById('state').textContent='Cannot reach the brain';target=.05}}
async function undig(){try{const s=await (await fetch('/api/map',{cache:'no-store'})).json();c4.textContent=s.undigested??'–'}catch(e){}}
poll();undig();setInterval(poll,2000);setInterval(undig,15000);
</script></body></html>
"""


HOME_HTML = r"""<!doctype html><html lang="th"><head><meta charset="utf-8"><title>Shared Brain</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<script>try{const t=localStorage.getItem('sbTheme');if(t)document.documentElement.dataset.theme=t}catch(e){}</script>
<style>
:root{--bg:#fff;--tx:#1d1d1f;--tx2:#86868b;--ln:#ececec;--hov:#f5f5f7;--acc:#0a7cff;--hl:#fff6d6}
:root[data-theme=dark]{--bg:#161616;--tx:#ececec;--tx2:#8a8a8e;--ln:#2a2a2a;--hov:#1f1f1f;--acc:#4ea1ff;--hl:#3a3420}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#161616;--tx:#ececec;--tx2:#8a8a8e;--ln:#2a2a2a;--hov:#1f1f1f;--acc:#4ea1ff;--hl:#3a3420}}
*{box-sizing:border-box}html,body{margin:0;background:var(--bg);color:var(--tx);font:15px/1.6 "Segoe UI","Leelawadee UI",-apple-system,sans-serif;-webkit-font-smoothing:antialiased}
button,input,select{font:inherit;color:inherit}
.wrap{max-width:720px;margin:0 auto;padding:0 24px 90px}
header{display:flex;align-items:center;height:64px;max-width:720px;margin:0 auto;padding:0 24px;font-weight:600}
header .r{margin-left:auto;display:flex;gap:4px}.ib{background:none;border:0;color:var(--tx2);cursor:pointer;padding:6px 10px;border-radius:8px;font-size:14px}.ib:hover{background:var(--hov);color:var(--tx)}
.hero{position:relative;height:320px;border-radius:18px;overflow:hidden;background:#07080c;margin-top:8px}
.hero iframe{border:0;width:100%;height:100%;display:block}
.hero .exp{position:absolute;right:10px;top:10px;background:rgba(255,255,255,.08);border:0;color:#cfd3dc;border-radius:8px;width:30px;height:30px;cursor:pointer;font-size:15px}.hero .exp:hover{background:rgba(255,255,255,.16)}
.hero .cap{position:absolute;left:14px;bottom:10px;font-size:11.5px;color:rgba(220,224,232,.55);pointer-events:none}
.q{display:flex;align-items:center;gap:10px;border:1px solid var(--ln);border-radius:14px;padding:0 16px;margin:18px 0 8px;transition:border-color .15s,box-shadow .15s}
.q:focus-within{border-color:var(--acc);box-shadow:0 0 0 4px color-mix(in srgb,var(--acc) 15%,transparent)}
.q input{flex:1;border:0;outline:0;background:none;padding:15px 0;font-size:16px}.q svg{flex:none;color:var(--tx2)}
.hint{font-size:12.5px;color:var(--tx2);margin:0 4px 26px}
#ans{display:none;border-radius:12px;background:var(--hov);padding:14px 16px;margin:-12px 0 26px;white-space:pre-wrap;font-size:14.5px}#ans.on{display:block}
#ans .src{margin-top:8px;font-size:12.5px;color:var(--tx2)}#ans a{color:var(--acc);cursor:pointer;text-decoration:none}
.bar{display:flex;align-items:center;gap:2px;border-bottom:1px solid var(--ln);margin-bottom:6px}
.tab{background:none;border:0;padding:10px 12px;cursor:pointer;color:var(--tx2);border-bottom:2px solid transparent;margin-bottom:-1px;font-size:14px}
.tab.on{color:var(--tx);border-bottom-color:var(--tx)}.tab small{margin-left:5px;color:var(--tx2)}
select{margin-left:auto;border:0;background:none;color:var(--tx2);font-size:13.5px;cursor:pointer;padding:6px 4px;outline:0}select option{background:var(--bg);color:var(--tx)}
.it{display:flex;gap:12px;padding:11px 8px;margin:0 -8px;border-radius:10px;cursor:pointer;transition:background .8s}
.it:hover{background:var(--hov)}.it.hl{background:var(--hl);transition:none}
.it .t{flex:1;min-width:0;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.it.open .t{display:block}.it .m{font-size:12.5px;color:var(--tx2);white-space:nowrap;padding-top:2px}
.it .x{display:none;margin-top:8px;font-size:13px;gap:14px}.it.open .x{display:flex}.it .x a{color:var(--tx2);cursor:pointer}.it .x a:hover{color:var(--tx)}.it .x a.del:hover{color:#e5484d}
.it .sub{font-size:13px;color:var(--tx2);margin-top:2px}
.ck{width:18px;height:18px;border:1.5px solid var(--tx2);border-radius:50%;flex:none;margin-top:3px;cursor:pointer;transition:.15s}.ck:hover{border-color:var(--acc)}.ck.d{background:var(--acc);border-color:var(--acc)}
.it.done .t{text-decoration:line-through;color:var(--tx2)}
.dot{width:6px;height:6px;border-radius:50%;background:var(--tx2);flex:none;margin:10px 6px 0}
.empty{color:var(--tx2);padding:28px 0;text-align:center;font-size:14px}
.more{display:block;margin:10px auto 0;background:none;border:0;color:var(--tx2);cursor:pointer;font-size:13.5px}.more:hover{color:var(--tx)}
#st{position:fixed;left:50%;bottom:18px;transform:translateX(-50%);font-size:12.5px;color:var(--tx2);display:flex;align-items:center;gap:8px;background:var(--bg);border:1px solid var(--ln);border-radius:99px;padding:6px 14px;opacity:0;transition:opacity .3s;pointer-events:none;max-width:90vw;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#st.on{opacity:1}#st i{width:7px;height:7px;border-radius:50%;flex:none}
</style></head><body>
<header>Shared Brain<div class="r"><button class="ib" onclick="brainUpload()">+ เพิ่มไฟล์</button><button class="ib" id="thm" title="สว่าง / มืด"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="vertical-align:-2px"><circle cx="12" cy="12" r="8"/><path d="M12 4a8 8 0 0 1 0 16z" fill="currentColor"/></svg></button><button class="ib" onclick="window.open('/library','_blank')" title="มุมมองแบบละเอียด">⋯</button></div></header>
<div class="wrap">
 <div class="hero"><iframe id="g3" src="/graph?mode=network&embed=1" title="เครือข่ายความรู้ 3D"></iframe><button class="exp" onclick="window.open('/graph?mode=network','_blank')" title="เปิดเต็มจอ">⤢</button><div class="cap">ลากเพื่อหมุน · เลื่อนเพื่อซูม · คลิกจุดเพื่อเปิด</div></div>
 <label class="q"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg><input id="q" placeholder="ค้นหา หรือถามอะไรก็ได้" autocomplete="off" autofocus></label>
 <div class="hint">พิมพ์เพื่อค้นหา · กด Enter เพื่อให้ AI ในเครื่องตอบ · ลากไฟล์มาวางที่ไหนก็ได้</div>
 <div id="ans"></div>
 <div class="bar" id="tabs"><button class="tab on" data-t="todo">งานค้าง<small></small></button><button class="tab" data-t="know">ความรู้<small></small></button><button class="tab" data-t="file">ไฟล์<small></small></button><button class="tab" data-t="chat">แชต<small></small></button><select id="pj"></select></div>
 <div id="list"></div>
</div>
<div id="st"><i></i><span></span></div>
<script>
const $=id=>document.getElementById(id);const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const NAMES=__BRAIN_PROJECT_LABELS_HOME__;
const AG={codex:"Codex","claude-code":"Claude Code",claude:"Claude",chat:"Claude",chatgpt:"ChatGPT","claude-chat":"Claude",file:"ไฟล์","local-agent":"Agent"};
const pn=s=>{s=(s||'').replace('project:','');return !s||s==='global'?'ทั่วไป':NAMES[s]||s.replace(/[-_]+/g,' ')};
const when=d=>{if(!d)return'';const t=new Date(d.replace(' ','T')),s=(Date.now()-t)/1000;if(s<3600)return Math.max(1,Math.floor(s/60))+' นาที';if(s<86400)return Math.floor(s/3600)+' ชม.';if(s<604800)return Math.floor(s/86400)+' วัน';return t.toLocaleDateString('th-TH',{day:'numeric',month:'short'})};
let L={mem:[],convs:[],files:[]},tab='todo',proj='',q='',limit=30;
$('thm').onclick=()=>{const c=document.documentElement.dataset.theme||(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light'),n=c==='dark'?'light':'dark';document.documentElement.dataset.theme=n;try{localStorage.setItem('sbTheme',n)}catch(e){}};
async function load(){try{L=await fetch('/api/library',{cache:'no-store'}).then(r=>r.json());projects();draw()}catch(e){$('list').innerHTML='<div class="empty">เชื่อมต่อไม่ได้ — เปิด restart-brain-ui.cmd</div>'}}
const A=()=>L.mem.filter(m=>m.status==='active');
function projects(){const c={};A().forEach(m=>{if(m.scope!=='global')c[m.scope]=(c[m.scope]||0)+1});
 $('pj').innerHTML='<option value="">ทุกโปรเจกต์</option>'+Object.entries(c).sort((a,b)=>b[1]-a[1]).map(([s])=>`<option value="${esc(s)}"${s===proj?' selected':''}>${esc(pn(s))}</option>`).join('')+`<option value="global"${proj==='global'?' selected':''}>ทั่วไป</option>`}
$('pj').onchange=e=>{proj=e.target.value;limit=30;draw()};
document.querySelectorAll('.tab').forEach(b=>b.onclick=()=>{tab=b.dataset.t;limit=30;document.querySelectorAll('.tab').forEach(x=>x.classList.toggle('on',x===b));draw()});
const match=s=>!q||String(s).toLowerCase().includes(q);
const inP=s=>!proj||s===proj;
function rows(){const mem=A().filter(m=>inP(m.scope));
 if(tab==='todo')return mem.filter(m=>m.type==='todo'&&match(m.content)).map(m=>({k:'m',m}));
 if(tab==='know')return mem.filter(m=>m.type!=='todo'&&match(m.content)).sort((a,b)=>b.updated.localeCompare(a.updated)).map(m=>({k:'m',m}));
 if(tab==='file')return L.files.filter(f=>match(f.name)).map(f=>({k:'f',f,c:L.convs.find(c=>c.agent==='file'&&c.session_id===f.session_id)})).filter(x=>!proj||(x.c&&inP('project:'+x.c.project)));
 return L.convs.filter(c=>c.agent!=='file'&&match((c.title||'')+' '+(c.summary||''))&&(!proj||inP('project:'+c.project))).map(c=>({k:'c',c}))}
function counts(){const mem=A().filter(m=>inP(m.scope));const n=[mem.filter(m=>m.type==='todo').length,mem.filter(m=>m.type!=='todo').length,L.files.length,L.convs.filter(c=>c.agent!=='file').length];
 document.querySelectorAll('.tab small').forEach((s,i)=>s.textContent=n[i]||'')}
function draw(){counts();const R=rows();
 $('list').innerHTML=R.slice(0,limit).map(r=>{
  if(r.k==='m'){const m=r.m,todo=m.type==='todo';return `<div class="it" data-id="${m.id}">${todo?`<span class="ck" onclick="event.stopPropagation();done(${m.id},this)" title="ทำเสร็จแล้ว"></span>`:'<span class="dot"></span>'}<div style="flex:1;min-width:0"><div class="t">${esc(m.content)}</div><div class="x"><a onclick="ask('${esc(m.content.slice(0,70)).replace(/'/g,'')}')">ถามต่อ</a><a class="del" onclick="forget(${m.id})">ลืม</a></div></div><span class="m">${proj?'':esc(pn(m.scope))+' · '}${when(m.updated)}</span></div>`}
  if(r.k==='f'){const f=r.f,c=r.c;return `<div class="it"><span class="dot" style="${f.status==='ok'?'':'background:#e5484d'}"></span><div style="flex:1;min-width:0"><div class="t">${esc(f.name)}</div>${c&&c.summary?`<div class="sub">${esc(c.summary)}</div>`:f.status!=='ok'?`<div class="sub">${f.status==='skipped'?'ยังไม่รองรับไฟล์ชนิดนี้':'อ่านไม่ได้'}</div>`:''}</div><span class="m">${when(f.date)}</span></div>`}
  const c=r.c;return `<div class="it"><span class="dot"></span><div style="flex:1;min-width:0"><div class="t">${esc(c.title||'(ไม่มีชื่อ)')}</div>${c.summary?`<div class="sub">${esc(c.summary)}</div>`:''}</div><span class="m">${AG[c.agent]||c.agent} · ${when(c.date)}</span></div>`}).join('')
  +(R.length>limit?`<button class="more" onclick="limit+=30;draw()">แสดงเพิ่ม (${R.length-limit})</button>`:'')
  ||`<div class="empty">${q?'ไม่พบ — กด Enter เพื่อให้ AI ช่วยหา':tab==='todo'?'ไม่มีงานค้าง':tab==='file'?'ยังไม่มีไฟล์ ลากไฟล์มาวางได้เลย':'ยังไม่มี'}</div>`;
 document.querySelectorAll('.it').forEach(e=>e.onclick=()=>e.classList.toggle('open'))}
async function done(id,el){el.classList.add('d');el.closest('.it').classList.add('done');await fetch('/api/forget?id='+id+'&reason=done',{method:'POST'});setTimeout(load,600)}
async function forget(id){if(!confirm('ลืมข้อนี้?'))return;await fetch('/api/forget?id='+id,{method:'POST'});load()}
/* search + ask */
let qt;$('q').oninput=()=>{clearTimeout(qt);qt=setTimeout(()=>{q=$('q').value.trim().toLowerCase();limit=30;if(!q)$('ans').classList.remove('on');draw()},120)};
$('q').onkeydown=e=>{if(e.key==='Enter'&&$('q').value.trim())ask($('q').value.trim());if(e.key==='Escape'){$('q').value='';q='';$('ans').classList.remove('on');draw()}};
async function ask(text){$('q').value=text;const a=$('ans');a.classList.add('on');a.textContent='กำลังคิด…';window.scrollTo({top:0,behavior:'smooth'});
 try{const r=await fetch('/api/ask',{method:'POST',body:JSON.stringify({q:text})}).then(r=>r.json());
  if(r.answer){a.innerHTML=esc(r.answer).replace(/\[#(\d+)\]/g,'<a onclick="jump($1)">[$1]</a>')}
  else{const m=(r.memories||[]).slice(0,5);a.innerHTML=(m.length?'ผลที่ใกล้เคียง:\n'+m.map(x=>'• '+esc(x.content)).join('\n'):'ไม่พบข้อมูลที่เกี่ยวข้อง')+`<div class="src">${esc(r.note||'')}</div>`}}
 catch(e){a.textContent='ถามไม่สำเร็จ ลองใหม่อีกครั้ง'}}
function jump(id){const m=L.mem.find(x=>x.id===id);if(!m)return;tab=m.type==='todo'?'todo':'know';proj='';q='';$('pj').value='';document.querySelectorAll('.tab').forEach(x=>x.classList.toggle('on',x.dataset.t===tab));limit=999;draw();
 const e=document.querySelector(`.it[data-id="${id}"]`);if(e){e.classList.add('open');e.scrollIntoView({behavior:'smooth',block:'center'});flash([id])}}
/* activity: data in / out */
const AGN=a=>AG[a]||((a||'').startsWith('local')||(a||'').startsWith('digest')?'AI ในเครื่อง':a);
const IN={new_fact:'ความรู้ใหม่',new_decision:'การตัดสินใจใหม่',new_todo:'งานค้างใหม่',new_lesson:'บทเรียนใหม่',new_howto:'วิธีทำใหม่',new_note:'โน้ตใหม่',new_preference:'ความชอบใหม่',new_convention:'กติกาใหม่',new_bug:'บั๊กใหม่',file_in:'รับไฟล์',import_chats:'นำเข้าแชต',digest:'สรุปแชตแล้ว'};
let since=-1,stT;
function status(color,txt){const s=$('st');s.querySelector('i').style.background=color;s.querySelector('span').textContent=txt;s.classList.add('on');clearTimeout(stT);stT=setTimeout(()=>s.classList.remove('on'),5000)}
function flash(ids){ids.forEach(id=>document.querySelectorAll(`.it[data-id="${id}"]`).forEach(e=>{e.classList.add('hl');setTimeout(()=>e.classList.remove('hl'),900)}))}
window.onBrainDrop=f=>status('#30a46c','กำลังรับ '+(f.length>1?f.length+' ไฟล์':f[0].name));
async function poll(){try{const r=await fetch('/api/events?since='+Math.max(since,0),{cache:'no-store'}).then(r=>r.json());const first=since<0;if(first)since=0;
 const fr=r.events.filter(e=>e.id>since);fr.forEach(e=>since=Math.max(since,e.id));if(first)return;let re=false;
 fr.forEach(e=>{if(['recall','read','context'].includes(e.kind)){status('#f5a524','↑ '+AGN(e.agent)+' ดึงข้อมูล: '+e.text);flash((e.conv||'').split(',').filter(x=>x[0]==='m').map(x=>+x.slice(1)))}
  else if(IN[e.kind]){status('#30a46c','↓ '+IN[e.kind]+': '+e.text);re=true;if(e.memory_id)setTimeout(()=>flash([e.memory_id]),800)}
  else if(e.kind==='file_fail')status('#e5484d',e.text)});if(re)load()}catch(e){}}
addEventListener('message',e=>{const d=e.data||{};if(!d.sbFocus)return;const id=String(d.sbFocus);
 if(id[0]==='m')jump(+id.slice(1));else if(id.startsWith('c:file:')){tab='file';document.querySelectorAll('.tab').forEach(x=>x.classList.toggle('on',x.dataset.t===tab));draw()}
 else if(id.startsWith('c:')){tab='chat';document.querySelectorAll('.tab').forEach(x=>x.classList.toggle('on',x.dataset.t===tab));draw()}
 else if(id.startsWith('e:project:')){proj=id.slice(2);$('pj').value=proj;draw()}});
load();poll();setInterval(poll,2500);setInterval(load,60000);
</script></body></html>
"""


LIB_HTML = r"""<!doctype html><html lang="th"><head><meta charset="utf-8"><title>Shared Brain</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<script>try{const t=localStorage.getItem('sbTheme');if(t)document.documentElement.dataset.theme=t}catch(e){}</script>
<style>
:root{--bg:#ffffff;--side:#f7f7f5;--hov:rgba(55,53,47,.06);--sel:rgba(55,53,47,.09);--tx:#37352f;--tx2:#787774;--tx3:#a5a29a;--ln:rgba(55,53,47,.09);--card:#ffffff;--acc:#2383e2;--peek:#ffffff;--shadow:0 8px 30px rgba(15,15,15,.1),0 0 0 1px rgba(15,15,15,.05);--hl:rgba(255,212,0,.28);--call:#f1f1ef}
:root[data-theme=dark]{--bg:#191919;--side:#202020;--hov:rgba(255,255,255,.055);--sel:rgba(255,255,255,.08);--tx:#e6e6e4;--tx2:#9b9b98;--tx3:#6f6f6c;--ln:rgba(255,255,255,.08);--card:#202020;--acc:#529cca;--peek:#202020;--shadow:0 10px 36px rgba(0,0,0,.5),0 0 0 1px rgba(255,255,255,.06);--hl:rgba(255,212,0,.18);--call:#262626}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#191919;--side:#202020;--hov:rgba(255,255,255,.055);--sel:rgba(255,255,255,.08);--tx:#e6e6e4;--tx2:#9b9b98;--tx3:#6f6f6c;--ln:rgba(255,255,255,.08);--card:#202020;--acc:#529cca;--peek:#202020;--shadow:0 10px 36px rgba(0,0,0,.5),0 0 0 1px rgba(255,255,255,.06);--hl:rgba(255,212,0,.18);--call:#262626}}
*{box-sizing:border-box}html,body{margin:0;height:100%;background:var(--bg);color:var(--tx);font:15px/1.55 ui-sans-serif,"Segoe UI","Leelawadee UI",-apple-system,sans-serif;-webkit-font-smoothing:antialiased}
button,input{font:inherit;color:inherit}::selection{background:rgba(35,131,226,.25)}
#app{display:flex;height:100vh}
aside{width:248px;flex:none;background:var(--side);display:flex;flex-direction:column;padding:10px 6px;overflow:auto;border-right:1px solid var(--ln)}
.ws{display:flex;align-items:center;gap:9px;padding:6px 10px 10px;font-weight:600;font-size:14px}.ws i{width:22px;height:22px;border-radius:5px;background:linear-gradient(135deg,#6b7bff,#a86bff);display:grid;place-items:center;font-style:normal;color:#fff;font-size:12px}
.ws .tg{margin-left:auto;cursor:pointer;color:var(--tx2);border-radius:5px;padding:2px 5px;font-weight:400}.ws .tg:hover{background:var(--hov)}
.si{display:flex;align-items:center;gap:9px;padding:4px 10px;border-radius:6px;cursor:pointer;color:var(--tx2);font-size:14px;min-height:30px;user-select:none}
.si:hover{background:var(--hov)}.si.on{background:var(--sel);color:var(--tx);font-weight:500}.si .e{width:20px;text-align:center;flex:none}.si .c{margin-left:auto;font-size:12px;color:var(--tx3)}
.si .k{margin-left:auto;font-size:11px;color:var(--tx3);border:1px solid var(--ln);border-radius:4px;padding:0 5px}
.sh{font-size:12px;color:var(--tx3);font-weight:500;padding:14px 10px 4px}
.grow{flex:1}
#act{margin:8px 6px 2px;padding:8px 10px;border-radius:8px;font-size:12px;color:var(--tx2);display:flex;align-items:center;gap:8px;min-height:34px;transition:background .3s}
#act.live{background:var(--hov)}#act .dot{width:7px;height:7px;border-radius:50%;background:var(--tx3);flex:none}
#act.in .dot{background:#4dab9a;box-shadow:0 0 0 0 rgba(77,171,154,.6);animation:pu 1.2s infinite}#act.out .dot{background:#d9a53a;box-shadow:0 0 0 0 rgba(217,165,58,.6);animation:pu 1.2s infinite}#act.think .dot{background:#9a6dd7;animation:pu 1.6s infinite}
@keyframes pu{70%{box-shadow:0 0 0 7px rgba(0,0,0,0)}}
#act span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
main{flex:1;overflow:auto;position:relative}
.topbar{position:sticky;top:0;z-index:4;height:44px;display:flex;align-items:center;gap:6px;padding:0 14px;background:var(--bg);font-size:14px;color:var(--tx2)}
.crumb{display:flex;align-items:center;gap:6px}.crumb b{font-weight:400;color:var(--tx)}
.tbtn{margin-left:auto;display:flex;gap:2px}.tbtn button{background:none;border:0;border-radius:6px;padding:4px 9px;cursor:pointer;color:var(--tx2);font-size:14px}.tbtn button:hover{background:var(--hov)}
.page{max-width:900px;margin:0 auto;padding:36px 64px 120px}
.icon{font-size:66px;line-height:1;margin:10px 0 8px}
h1{font-size:38px;line-height:1.2;font-weight:700;margin:0 0 6px;letter-spacing:-.01em}
.meta{color:var(--tx2);font-size:14px;margin-bottom:24px;display:flex;gap:14px;flex-wrap:wrap}
.callout{display:flex;gap:12px;background:var(--call);border-radius:6px;padding:16px 18px;margin:4px 0 22px}.callout .ce{font-size:20px;line-height:1.4}.callout .cs{font-size:12px;color:var(--tx2);margin-top:6px}
h2{font-size:20px;font-weight:600;margin:30px 0 4px;display:flex;align-items:center;gap:8px;cursor:pointer;user-select:none;border-radius:6px;padding:2px 4px;margin-left:-4px}
h2:hover{background:var(--hov)}h2 .ar{font-size:12px;color:var(--tx2);transition:transform .15s;width:16px}h2.closed .ar{transform:rotate(-90deg)}h2 .n{font-size:14px;color:var(--tx3);font-weight:400}
.blk.closed{display:none}
.row{display:flex;align-items:flex-start;gap:8px;padding:3px 6px;margin:0 -6px;border-radius:5px;cursor:pointer;position:relative;transition:background .6s}
.row:hover{background:var(--hov)}.row .b{width:22px;flex:none;color:var(--tx2);text-align:center;line-height:1.55}
.row .tx{flex:1;min-width:0;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}.row .tx .sub{display:block}.row .sub{font-size:12.5px;color:var(--tx3)}
.row .rt{opacity:0;font-size:12px;color:var(--tx3);white-space:nowrap;padding-left:8px}.row:hover .rt{opacity:1}
.row.flash{background:var(--hl)}
.cb{width:16px;height:16px;border:1.5px solid var(--tx2);border-radius:3px;margin:4px 3px 0;flex:none;cursor:pointer;display:grid;place-items:center;font-size:11px;color:#fff}
.cb:hover{background:var(--hov)}.cb.done{background:var(--acc);border-color:var(--acc)}
.row.todo.done .tx{text-decoration:line-through;color:var(--tx3)}
.empty{color:var(--tx3);font-size:14px;padding:4px 0 4px 2px}
.gal{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:14px;margin:8px 0 6px}
.gc{border-radius:10px;background:var(--card);box-shadow:var(--shadow);cursor:pointer;overflow:hidden;transition:transform .12s,box-shadow .12s}
.gc:hover{transform:translateY(-2px)}.gc .cv{height:64px;display:flex;align-items:flex-end;padding:0 14px;font-size:30px}.gc .ct{padding:8px 14px 12px}.gc .ct b{display:block;font-weight:600;font-size:14.5px}.gc .ct span{font-size:12px;color:var(--tx2)}
.prop{display:inline-flex;align-items:center;font-size:12px;padding:0 7px;border-radius:4px;line-height:20px;margin-right:4px;white-space:nowrap}
.p-todo{background:rgba(77,171,154,.18);color:#3f8f81}.p-decision{background:rgba(217,165,58,.2);color:#a8771b}.p-fact{background:rgba(82,156,202,.18);color:#3a7fae}.p-lesson{background:rgba(154,109,215,.18);color:#7c56b4}
.p-howto{background:rgba(77,171,154,.15);color:#3f8f81}.p-preference{background:rgba(226,85,161,.15);color:#c23d87}.p-bug{background:rgba(224,62,62,.15);color:#c43c3c}.p-convention{background:rgba(120,119,116,.18);color:var(--tx2)}.p-note{background:rgba(217,115,13,.15);color:#c46a10}.p-episode,.p-person{background:rgba(120,119,116,.15);color:var(--tx2)}
:root[data-theme=dark] .prop{filter:brightness(1.35)}
/* side peek */
#peek{position:fixed;top:0;right:0;height:100vh;width:min(560px,92vw);background:var(--peek);box-shadow:var(--shadow);transform:translateX(105%);transition:transform .22s cubic-bezier(.2,.8,.2,1);z-index:30;overflow:auto}
#peek.on{transform:none}#peek .pt{display:flex;gap:4px;padding:10px 12px;position:sticky;top:0;background:var(--peek)}#peek .pt button{background:none;border:0;border-radius:6px;padding:4px 9px;cursor:pointer;color:var(--tx2)}#peek .pt button:hover{background:var(--hov)}
#peek .pc{padding:10px 44px 60px}#peek h3{font-size:26px;line-height:1.3;margin:6px 0 16px;font-weight:700}
.props{display:grid;grid-template-columns:140px 1fr;gap:2px 8px;font-size:14px;margin-bottom:18px}.props div{padding:5px 6px;border-radius:4px}.props div:nth-child(odd){color:var(--tx2)}
.body{font-size:15.5px;line-height:1.7;white-space:pre-wrap;border-top:1px solid var(--ln);padding-top:16px}
.danger{color:#d44c47!important}
/* quick find */
#qf{position:fixed;inset:0;background:rgba(15,15,15,.45);z-index:40;display:none;align-items:flex-start;justify-content:center;padding-top:11vh}
#qf.on{display:flex}#qf .box{width:min(680px,92vw);background:var(--peek);border-radius:12px;box-shadow:var(--shadow);overflow:hidden}
#qf input{width:100%;border:0;outline:0;background:none;font-size:17px;padding:16px 18px;border-bottom:1px solid var(--ln)}
#qr{max-height:56vh;overflow:auto;padding:6px}#qr .row{margin:0;padding:7px 10px}#qr .row.k{background:var(--sel)}
.qh{font-size:12px;color:var(--tx3);padding:8px 10px 2px}
.toast{position:fixed;right:22px;bottom:22px;background:var(--peek);box-shadow:var(--shadow);border-radius:10px;padding:10px 14px;font-size:14px;z-index:50;display:flex;gap:9px;align-items:center;animation:tin .25s ease}
@keyframes tin{from{transform:translateY(10px);opacity:0}}
@media (max-width:820px){aside{display:none}.page{padding:24px 22px 80px}h1{font-size:30px}}
</style></head><body><div id="app">
<aside>
 <div class="ws"><i>S</i>Shared Brain<span class="tg" id="thm" title="สลับโหมดสว่าง/มืด"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="8"/><path d="M12 4a8 8 0 0 1 0 16z" fill="currentColor"/></svg></span></div>
 <div class="si" id="sSearch"><span class="e">🔍</span>ค้นหา<span class="k">Ctrl K</span></div>
 <div class="si" id="sAsk"><span class="e">💬</span>ถาม Agent</div>
 <div class="si" id="sUp"><span class="e">📥</span>โยนไฟล์เข้าคลัง</div>
 <div class="sh">คลังความรู้</div>
 <div class="si" data-r="home"><span class="e">🏠</span>หน้าแรก</div>
 <div class="si" data-r="todo"><span class="e">☑️</span>งานค้างทั้งหมด<span class="c" id="cTodo"></span></div>
 <div class="si" data-r="lessons"><span class="e">🎓</span>บทเรียนที่ AI เรียนรู้<span class="c" id="cLes"></span></div>
 <div class="si" data-r="files"><span class="e">📄</span>ไฟล์<span class="c" id="cFile"></span></div>
 <div class="sh">โปรเจกต์</div><div id="plist"></div>
 <div class="grow"></div>
 <div class="sh">มุมมองอื่น</div>
 <div class="si" onclick="window.open('/dashboard#net','_blank')"><span class="e">🕸️</span>เครือข่ายความรู้</div>
 <div class="si" onclick="window.open('/dashboard#time','_blank')"><span class="e">🕘</span>ไทม์ไลน์</div>
 <div id="act"><span class="dot"></span><span id="actx">พร้อม</span></div>
</aside>
<main id="main"><div class="topbar"><div class="crumb" id="crumb"></div><div class="tbtn"><button onclick="openQF()">ค้นหา</button><button onclick="openAgent()">ถาม Agent</button><button onclick="brainUpload()">โยนไฟล์</button></div></div><div class="page" id="page"></div></main>
</div>
<div id="peek"><div class="pt"><button onclick="closePeek()" title="ปิด">»</button><span style="flex:1"></span><button id="pkNet">ดูในเครือข่าย</button><button id="pkAsk">ถาม Agent</button><button id="pkDel" class="danger">ลืม</button></div><div class="pc" id="pkc"></div></div>
<div id="qf"><div class="box"><input id="qi" placeholder="ค้นหาความรู้ แชต หรือไฟล์… (Enter = ถาม Agent)" autocomplete="off"><div id="qr"></div></div></div>
<script>
const $=id=>document.getElementById(id);const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const TY={todo:"งานค้าง",decision:"การตัดสินใจ",fact:"ข้อมูล",lesson:"บทเรียน",preference:"ความชอบ",convention:"กติกา",howto:"วิธีทำ",bug:"บั๊ก",note:"โน้ต",episode:"บันทึกงาน",person:"บุคคล"};
const SECT=[["decision","⚖️","การตัดสินใจ"],["fact","📌","ข้อมูลสำคัญ"],["howto","🛠️","วิธีทำ"],["convention","📏","กติกา"],["bug","🐞","บั๊ก / สิ่งที่ต้องระวัง"],["lesson","🎓","บทเรียน"],["preference","💗","ความชอบ"],["note","⚡","โน้ตระยะสั้น"],["episode","🗒️","บันทึกงาน"],["person","👤","บุคคล"]];
const AG={codex:"Codex","claude-code":"Claude Code",claude:"Claude",chat:"Claude",chatgpt:"ChatGPT","claude-chat":"Claude Chat",file:"ไฟล์","local-agent":"Brain Agent"};
const NAMES=__BRAIN_PROJECT_LABELS_LIB__;
const EMO=["📁","🗂️","📘","🧩","🛰️","⚙️","📦","🧪"];
const pkey=s=>(s||'').replace('project:','');
const pname=s=>!s||s==='global'?'ทั่วไป':(NAMES[pkey(s)]||[pkey(s).replace(/[-_]+/g,' ').replace(/\b\w/g,c=>c.toUpperCase())])[0];
const pemo=s=>!s||s==='global'?'📒':(NAMES[pkey(s)]||[0,EMO[[...pkey(s)].reduce((a,c)=>a+c.charCodeAt(0),0)%EMO.length]])[1];
const when=d=>{if(!d)return'';const t=new Date(d.replace(' ','T'));const s=(Date.now()-t)/1000;if(s<60)return'เมื่อสักครู่';if(s<3600)return Math.floor(s/60)+' นาทีที่แล้ว';if(s<86400)return Math.floor(s/3600)+' ชม.ที่แล้ว';if(s<86400*7)return Math.floor(s/86400)+' วันที่แล้ว';return t.toLocaleDateString('th-TH',{day:'numeric',month:'short'})};
let L={mem:[],convs:[],files:[]},route='home',open={};
const act=()=>L.mem.filter(m=>m.status==='active');
/* ---------- theme ---------- */
$('thm').onclick=()=>{const cur=document.documentElement.dataset.theme||(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light');const n=cur==='dark'?'light':'dark';document.documentElement.dataset.theme=n;try{localStorage.setItem('sbTheme',n)}catch(e){}};
/* ---------- data ---------- */
async function load(){try{L=await fetch('/api/library',{cache:'no-store'}).then(r=>r.json());side();draw()}catch(e){$('page').innerHTML='<div class="empty" style="padding-top:60px">เชื่อมต่อคลังความรู้ไม่ได้ — เปิด restart-brain-ui.cmd</div>'}}
function projects(){const P={};act().forEach(m=>{if(m.scope!=='global')(P[m.scope]=P[m.scope]||{n:0,last:''}).n++;const p=P[m.scope];if(p&&m.updated>p.last)p.last=m.updated});
 L.convs.forEach(c=>{if(c.project){const s='project:'+c.project;const p=P[s]=P[s]||{n:0,last:''};if(c.date>p.last)p.last=c.date}});return Object.entries(P).filter(([s,p])=>p.n>0||!/[0-9a-f]{8}/i.test(s)).sort((a,b)=>b[1].last.localeCompare(a[1].last))}
function side(){const A=act();$('cTodo').textContent=A.filter(m=>m.type==='todo').length||'';$('cLes').textContent=A.filter(m=>m.type==='lesson').length||'';$('cFile').textContent=L.files.filter(f=>f.status==='ok').length||'';
 $('plist').innerHTML=projects().map(([s,p])=>`<div class="si" data-r="p:${esc(s)}"><span class="e">${pemo(s)}</span>${esc(pname(s))}<span class="c">${p.n||''}</span></div>`).join('')+`<div class="si" data-r="p:global"><span class="e">📒</span>ทั่วไป<span class="c">${A.filter(m=>m.scope==='global').length||''}</span></div>`;
 document.querySelectorAll('.si[data-r]').forEach(e=>{e.onclick=()=>nav(e.dataset.r);e.classList.toggle('on',e.dataset.r===route)})}
function nav(r){route=r;location.hash='#/'+encodeURIComponent(r);document.querySelectorAll('.si[data-r]').forEach(e=>e.classList.toggle('on',e.dataset.r===route));draw();$('main').scrollTop=0}
/* ---------- blocks ---------- */
function row(m){const todo=m.type==='todo';return `<div class="row${todo?' todo':''}" data-id="${m.id}" onclick="peek(${m.id})">${todo?`<span class="cb" title="ทำเสร็จแล้ว" onclick="event.stopPropagation();done(${m.id},this)"></span>`:'<span class="b">•</span>'}<div class="tx">${esc(m.content)}</div><span class="rt">${route.startsWith('p:')?'':esc(pname(m.scope))+' · '}${when(m.updated)}</span></div>`}
function section(key,emo,title,items,html){const closed=open[route+key]===false;return `<h2 class="${closed?'closed':''}" data-k="${key}"><span class="ar">▼</span>${emo} ${title} <span class="n">${items}</span></h2><div class="blk${closed?' closed':''}">${html}</div>`}
function convRow(c){return `<div class="row" onclick="openConv('${esc(c.agent)}','${esc(c.session_id)}')"><span class="b">${c.agent==='file'?'📄':'💬'}</span><div class="tx">${esc((c.title||'(ไม่มีชื่อ)').replace('📄 ',''))}${c.summary?`<div class="sub">${esc(c.summary.slice(0,200))}</div>`:''}</div><span class="rt">${AG[c.agent]||c.agent} · ${when(c.date)}</span></div>`}
function wire(){document.querySelectorAll('h2[data-k]').forEach(h=>h.onclick=()=>{const k=route+h.dataset.k;open[k]=h.classList.contains('closed');h.classList.toggle('closed');h.nextElementSibling.classList.toggle('closed')})}
function crumb(parts){$('crumb').innerHTML=parts.map((p,i)=>i<parts.length-1?`<span style="cursor:pointer" onclick="nav('home')">${p}</span><span>/</span>`:`<b>${p}</b>`).join('')}
/* ---------- pages ---------- */
function draw(){const A=act(),P=$('page');
 if(route==='home'){const hr=new Date().getHours();crumb(['🏠 หน้าแรก']);const pr=projects();const todo=A.filter(m=>m.type==='todo');
  P.innerHTML=`<div class="icon">🧠</div><h1>${hr<12?'อรุณสวัสดิ์':hr<17?'สวัสดีตอนบ่าย':'สวัสดีตอนเย็น'}</h1><div class="meta"><span>${A.length} ความรู้</span><span>${L.stats.conversations} แชต</span><span>${L.files.filter(f=>f.status==='ok').length} ไฟล์</span><span>อัปเดต ${L.now}</span></div>
  <div class="sh" style="padding:0 0 4px">โปรเจกต์ล่าสุด</div><div class="gal">${pr.slice(0,8).map(([s,p])=>`<div class="gc" onclick="nav('p:${esc(s)}')"><div class="cv" style="background:linear-gradient(135deg,hsl(${[...s].reduce((a,c)=>a+c.charCodeAt(0),0)%360} 60% 70% / .35),transparent)">${pemo(s)}</div><div class="ct"><b>${esc(pname(s))}</b><span>${p.n} ความรู้ · ${when(p.last)}</span></div></div>`).join('')}</div>
  ${section('todo','☑️','งานค้าง',todo.length,todo.slice(0,8).map(row).join('')+(todo.length>8?`<div class="row" onclick="nav('todo')"><span class="b"></span><div class="tx" style="color:var(--tx2)">ดูทั้งหมด ${todo.length} รายการ →</div></div>`:'')||'<div class="empty">ไม่มีงานค้าง</div>')}
  ${section('new','✨','เพิ่งเรียนรู้',A.filter(m=>m.type!=='todo').length,A.filter(m=>m.type!=='todo').sort((a,b)=>b.updated.localeCompare(a.updated)).slice(0,8).map(row).join(''))}
  ${section('chat','💬','แชตล่าสุด',L.convs.filter(c=>c.agent!=='file').length,L.convs.filter(c=>c.agent!=='file').slice(0,6).map(convRow).join('')||'<div class="empty">ยังไม่มี</div>')}`}
 else if(route==='todo'){crumb(['🏠 หน้าแรก','☑️ งานค้างทั้งหมด']);const by={};A.filter(m=>m.type==='todo').forEach(m=>(by[m.scope]=by[m.scope]||[]).push(m));
  P.innerHTML=`<div class="icon">☑️</div><h1>งานค้างทั้งหมด</h1><div class="meta"><span>ติ๊กเมื่อทำเสร็จ ระบบจะเอาออกจากคลัง</span></div>`+(Object.entries(by).map(([s,xs])=>section(s,pemo(s),esc(pname(s)),xs.length,xs.map(row).join(''))).join('')||'<div class="empty">ไม่มีงานค้าง 🎉</div>')}
 else if(route==='lessons'){crumb(['🏠 หน้าแรก','🎓 บทเรียน']);const xs=A.filter(m=>m.type==='lesson').sort((a,b)=>(b.conf||.5)-(a.conf||.5));
  P.innerHTML=`<div class="icon">🎓</div><h1>บทเรียนที่ AI เรียนรู้</h1><div class="meta"><span>กฎที่ Codex และ Claude จะทำตาม · เรียงตามความมั่นใจ</span></div>`+(xs.map(m=>row(m).replace('<span class="rt">',`<span class="rt">มั่นใจ ${Math.round((m.conf||.5)*100)}% · `)).join('')||'<div class="empty">ยังไม่มี</div>')}
 else if(route==='files'){crumb(['🏠 หน้าแรก','📄 ไฟล์']);
  P.innerHTML=`<div class="icon">📄</div><h1>ไฟล์</h1><div class="meta"><span>ลากไฟล์มาวางที่หน้านี้ได้เลย · PDF, Word, Excel, PowerPoint, ข้อความ, ไฟล์ export แชต</span></div>`+
  (L.files.map(f=>`<div class="row" ${f.session_id?`onclick="openConv('file','${esc(f.session_id)}')"`:''}><span class="b">${f.status==='ok'?(f.kind==='chats'?'💬':'📄'):'⚠️'}</span><div class="tx">${esc(f.name)}${(()=>{const c=L.convs.find(c=>c.agent==='file'&&c.session_id===f.session_id);return c&&c.summary?`<div class="sub">${esc(c.summary)}</div>`:f.status!=='ok'?`<div class="sub">${esc((f.detail||'').slice(0,120))}</div>`:''})()}</div><span class="rt">${when(f.date)}</span></div>`).join('')||'<div class="empty">ยังไม่มีไฟล์</div>')}
 else if(route.startsWith('p:')){const s=route.slice(2),xs=A.filter(m=>m.scope===s),cv=L.convs.filter(c=>s==='global'?!c.project:('project:'+c.project)===s);
  crumb(['🏠 หน้าแรก',pemo(s)+' '+esc(pname(s))]);const sum=cv.find(c=>c.summary&&c.agent!=='file');const todo=xs.filter(m=>m.type==='todo');
  let h=`<div class="icon">${pemo(s)}</div><h1>${esc(pname(s))}</h1><div class="meta"><span>${xs.length} ความรู้</span><span>${cv.length} แชต/ไฟล์</span>${cv[0]?`<span>ล่าสุด ${when(cv[0].date)}</span>`:''}</div>`;
  if(sum)h+=`<div class="callout"><div class="ce">💡</div><div><div>${esc(sum.summary)}</div><div class="cs">สรุปจากแชตล่าสุด “${esc(sum.title||'')}” · ${AG[sum.agent]||sum.agent} · ${when(sum.date)}</div></div></div>`;
  h+=section('todo','☑️','งานค้าง',todo.length,todo.map(row).join('')||'<div class="empty">ไม่มีงานค้าง</div>');
  SECT.forEach(([t,e,n])=>{const it=xs.filter(m=>m.type===t);if(it.length)h+=section(t,e,n,it.length,it.sort((a,b)=>b.updated.localeCompare(a.updated)).map(row).join(''))});
  const fl=cv.filter(c=>c.agent==='file'),ch=cv.filter(c=>c.agent!=='file');
  if(fl.length)h+=section('files','📄','ไฟล์',fl.length,fl.map(convRow).join(''));
  if(ch.length)h+=section('chats','💬','แชตที่เกี่ยวข้อง',ch.length,ch.slice(0,30).map(convRow).join(''));
  P.innerHTML=h}
 wire()}
/* ---------- side peek ---------- */
let pk=null;
function peek(id){const m=L.mem.find(x=>x.id===id);if(!m)return;pk=m;
 $('pkc').innerHTML=`<div style="font-size:40px;margin-top:8px">${SECT.find(s=>s[0]===m.type)?.[1]||(m.type==='todo'?'☑️':'📝')}</div><h3>${esc(m.content.length>90?m.content.slice(0,88)+'…':m.content)}</h3>
 <div class="props"><div>ประเภท</div><div><span class="prop p-${m.type}">${TY[m.type]||m.type}</span></div><div>โปรเจกต์</div><div>${pemo(m.scope)} ${esc(pname(m.scope))}</div>
 <div>บันทึกโดย</div><div>${esc((m.src||'-').replace('digest:','ย่อยจากแชต · ').replace('local:','โมเดลในเครื่อง '))}</div><div>อัปเดต</div><div>${esc(m.updated)} (${when(m.updated)})</div>
 ${m.type==='lesson'?`<div>ความมั่นใจ</div><div>${Math.round((m.conf||.5)*100)}% · ยืนยัน ${m.times} ครั้ง</div>`:''}${m.expires?`<div>หมดอายุ</div><div>${esc(m.expires)}</div>`:''}<div>รหัส</div><div>#${m.id}</div></div><div class="body">${esc(m.content)}</div>`;
 $('peek').classList.add('on')}
function closePeek(){$('peek').classList.remove('on')}
$('pkNet').onclick=()=>pk&&window.open('/graph?mode=network&focus=m'+pk.id,'_blank');$('pkAsk').onclick=()=>pk&&openAgent(pk.content.slice(0,80));
$('pkDel').onclick=async()=>{if(pk&&confirm('ให้ลืมความรู้นี้?')){await fetch('/api/forget?id='+pk.id,{method:'POST'});closePeek();load()}};
async function done(id,el){el.classList.add('done');el.textContent='✓';el.closest('.row').classList.add('done');await fetch('/api/forget?id='+id+'&reason=done',{method:'POST'});setTimeout(load,700)}
function openConv(a,sid){window.open('/graph?mode=network&focus='+encodeURIComponent('c:'+a+':'+sid),'_blank')}
const openAgent=q=>window.open('/agent'+(q?'?q='+encodeURIComponent(q):''),'brainagent','width=560,height=820');
$('sAsk').onclick=()=>openAgent();$('sUp').onclick=()=>brainUpload();$('sSearch').onclick=()=>openQF();
/* ---------- quick find ---------- */
let qsel=0,qitems=[],qt=null;
function openQF(){$('qf').classList.add('on');$('qi').value='';$('qr').innerHTML='<div class="qh">พิมพ์เพื่อค้นหา · ค้นตามความหมาย ไทย/อังกฤษได้</div>';setTimeout(()=>$('qi').focus(),20)}
$('qf').onclick=e=>{if(e.target.id==='qf')$('qf').classList.remove('on')};
$('qi').oninput=()=>{clearTimeout(qt);qt=setTimeout(qsearch,220)};
async function qsearch(){const v=$('qi').value.trim();if(!v){$('qr').innerHTML='';return}
 const [m,c]=await Promise.all([fetch('/api/search?q='+encodeURIComponent(v)).then(r=>r.json()),fetch('/api/conv?q='+encodeURIComponent(v)).then(r=>r.json()).catch(()=>[])]);
 m.forEach(x=>{if(!L.mem.find(y=>y.id===x.id))L.mem.push({...x,src:x.source,status:'active',times:1})});
 qitems=[{k:'ask',v}].concat(m.slice(0,8).map(x=>({k:'m',x})),c.slice(0,6).map(x=>({k:'c',x})));qsel=0;qdraw()}
function qdraw(){let h='',sec='';qitems.forEach((it,i)=>{const s=it.k==='ask'?'':it.k==='m'?'ความรู้':'แชต / ไฟล์';if(s&&s!==sec){sec=s;h+=`<div class="qh">${s}</div>`}
 h+=`<div class="row${i===qsel?' k':''}" data-i="${i}"><span class="b">${it.k==='ask'?'💬':it.k==='m'?'•':it.x.agent==='file'?'📄':'💬'}</span><div class="tx">${it.k==='ask'?`ถาม Agent: <b>${esc(it.v)}</b>`:it.k==='m'?esc(it.x.content):esc(it.x.conversation.replace('📄 ',''))+`<div class="sub">${esc((it.x.agent==='file'?it.x.answer:it.x.user).slice(0,140))}</div>`}</div>${it.k==='m'?`<span class="rt" style="opacity:1">${esc(pname(it.x.scope))}</span>`:it.k==='c'?`<span class="rt" style="opacity:1">${AG[it.x.agent]||it.x.agent}</span>`:''}</div>`});
 $('qr').innerHTML=h;$('qr').querySelectorAll('.row').forEach(r=>{r.onclick=()=>qgo(+r.dataset.i);r.onmousemove=()=>{if(qsel!==+r.dataset.i){qsel=+r.dataset.i;qdraw()}}})}
function qgo(i){const it=qitems[i];if(!it)return;$('qf').classList.remove('on');if(it.k==='ask')openAgent(it.v);else if(it.k==='m')peek(it.x.id);else openConv(it.x.agent,it.x.session_id)}
$('qi').onkeydown=e=>{if(e.key==='ArrowDown'){qsel=Math.min(qitems.length-1,qsel+1);qdraw();e.preventDefault()}else if(e.key==='ArrowUp'){qsel=Math.max(0,qsel-1);qdraw();e.preventDefault()}else if(e.key==='Enter'){qitems.length?qgo(qsel):openAgent($('qi').value)}else if(e.key==='Escape')$('qf').classList.remove('on')};
addEventListener('keydown',e=>{if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'){e.preventDefault();openQF()}else if(e.key==='Escape'){closePeek();$('qf').classList.remove('on')}});
/* ---------- live activity (data in / out) ---------- */
const OUT=new Set(['recall','read','context']),INK={new_fact:'ความรู้ใหม่',new_decision:'การตัดสินใจใหม่',new_todo:'งานค้างใหม่',new_lesson:'บทเรียนใหม่',new_preference:'ความชอบใหม่',new_howto:'วิธีทำใหม่',new_convention:'กติกาใหม่',new_bug:'บั๊กใหม่',new_note:'โน้ตใหม่',file_in:'อ่านไฟล์',import_chats:'นำเข้าแชต',digest:'ย่อยแชตเป็นความรู้',reinforce:'บทเรียนแข็งแรงขึ้น'};
let since=-1,actT=null;
const who=a=>AG[a]||((a||'').startsWith('local')||(a||'').startsWith('digest')?'โมเดลในเครื่อง':a||'');
function activity(cls,txt){const A=$('act');A.className='live '+cls;$('actx').textContent=txt;clearTimeout(actT);actT=setTimeout(()=>{A.className='';$('actx').textContent='พร้อม'},6000)}
function flash(ids){ids.forEach((id,i)=>setTimeout(()=>{document.querySelectorAll(`.row[data-id="${id}"]`).forEach(r=>{r.classList.add('flash');setTimeout(()=>r.classList.remove('flash'),1600)})},i*120))}
function toast(h){const t=document.createElement('div');t.className='toast';t.innerHTML=h;document.body.appendChild(t);setTimeout(()=>{t.style.transition='.3s';t.style.opacity=0;setTimeout(()=>t.remove(),300)},4200)}
window.onBrainDrop=f=>{activity('in','กำลังรับไฟล์ '+(f.length>1?f.length+' ไฟล์':f[0].name));};
async function poll(){try{const r=await fetch('/api/events?since='+Math.max(since,0),{cache:'no-store'}).then(r=>r.json());const th=r.thinker||{};
 const first=since<0;if(first)since=0;const fr=r.events.filter(e=>e.id>since);fr.forEach(e=>since=Math.max(since,e.id));
 if(!first){let reload=false;fr.forEach(e=>{if(OUT.has(e.kind)){activity('out',`↑ ${who(e.agent)} ดึง: ${e.text}`);flash((e.conv||'').split(',').filter(x=>x[0]==='m').map(x=>x.slice(1)))}
  else if(INK[e.kind]){activity('in',`↓ ${INK[e.kind]}: ${e.text}`);reload=true;if(e.kind==='file_in'||e.kind==='import_chats')toast(`📥 <span>${esc(INK[e.kind])}: <b>${esc(e.text)}</b></span>`);if(e.memory_id)setTimeout(()=>flash([e.memory_id]),900)}
  else if(e.kind==='file_fail')toast(`⚠️ <span>${esc(e.text)}</span>`)});if(reload)load()}
 if(th.state==='thinking'&&!$('act').classList.contains('live')){$('act').className='think';$('actx').textContent=th.doing||'โมเดลในเครื่องกำลังคิด…'}else if(th.state!=='thinking'&&$('act').className==='think'){$('act').className='';$('actx').textContent='พร้อม'}}catch(e){}}
/* ---------- start ---------- */
{const h=decodeURIComponent((location.hash||'').replace(/^#\//,''));if(h)route=h}
load();poll();setInterval(poll,2500);setInterval(load,60000);
</script></body></html>
"""


APP_HTML = r"""<!doctype html><html lang="th"><head><meta charset="utf-8"><title>Shared Brain</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#0b0d12;--pn:#11141b;--pn2:#151924;--ln:rgba(255,255,255,.07);--tx:#e8ecf4;--mu:#8b93a5;--acc:#7c8cff;--in:#5ad48a;--out:#ffd166}
*{box-sizing:border-box}html,body{margin:0;height:100%;background:var(--bg);color:var(--tx);font:14px "Segoe UI","Leelawadee UI",system-ui,sans-serif}
button,input{font:inherit;color:inherit}a{color:inherit}
#app{display:grid;grid-template-columns:220px 1fr;height:100vh}
nav{border-right:1px solid var(--ln);padding:18px 12px;display:flex;flex-direction:column;gap:4px;background:#0d1016}
.logo{display:flex;align-items:center;gap:10px;padding:2px 8px 18px}.logo i{width:30px;height:30px;border-radius:9px;background:radial-gradient(circle at 35% 30%,#b7c2ff,#7c8cff 45%,#4b3fd1);box-shadow:0 0 18px rgba(124,140,255,.45)}
.logo b{font-size:15px}.logo small{display:block;color:var(--mu);font-size:11px;font-weight:400}
.nv{display:flex;align-items:center;gap:11px;padding:9px 11px;border-radius:10px;color:#aab1c0;cursor:pointer;border:0;background:none;text-align:left;width:100%}
.nv:hover{background:rgba(255,255,255,.04);color:var(--tx)}.nv.on{background:rgba(124,140,255,.14);color:#fff}.nv svg{flex:none;opacity:.9}
.sep{height:1px;background:var(--ln);margin:12px 6px}.nv .ext{margin-left:auto;font-size:11px;color:var(--mu)}
.thinker{margin-top:auto;padding:10px 11px;border:1px solid var(--ln);border-radius:12px;font-size:12px;color:var(--mu);line-height:1.5;transition:border-color .3s,background .3s,box-shadow .3s}
.thinker .th-h{display:flex;align-items:center}.thinker .th-t{margin-left:auto;font-variant-numeric:tabular-nums;color:var(--mu)}
.thinker .th-x{max-height:0;overflow:hidden;opacity:0;transition:max-height .45s ease,opacity .35s ease,margin .35s}
.thinker.on{border-color:rgba(255,159,90,.45);background:rgba(255,159,90,.06);box-shadow:0 0 24px -10px rgba(255,159,90,.6)}
.thinker.on .th-x{max-height:260px;opacity:1;margin-top:8px}.thinker.on #tdo{color:#f1d9c6}
.th-bar{height:3px;border-radius:2px;background:rgba(255,255,255,.07);overflow:hidden;position:relative;margin-bottom:9px}.th-bar i{position:absolute;inset:0;width:40%;background:linear-gradient(90deg,transparent,#ff9f5a,transparent);animation:thb 1.4s ease-in-out infinite}
@keyframes thb{from{transform:translateX(-100%)}to{transform:translateX(260%)}}
.th-l{font-size:10.5px;text-transform:uppercase;letter-spacing:.05em;color:var(--mu);margin-bottom:4px}
#tfound div{font-size:11.5px;color:#c9cfdb;padding:2px 0;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;animation:inn .4s ease}
#tfound .th-e{color:var(--mu)}.th-f{margin-top:7px;font-size:11px;color:var(--mu);border-top:1px solid var(--ln);padding-top:6px}
.th-p{position:relative;margin-top:8px}.pz{width:100%;background:rgba(255,255,255,.04);border:1px solid var(--ln);border-radius:8px;color:#cfd4df;padding:5px 8px;font-size:12px;cursor:pointer}
.pz:hover{border-color:rgba(124,140,255,.5)}.pzm{display:none;position:absolute;bottom:34px;left:0;right:0;background:#161a24;border:1px solid var(--ln);border-radius:10px;padding:4px;box-shadow:0 10px 30px rgba(0,0,0,.5);z-index:5}
.pzm.on{display:block}.pzm button{display:block;width:100%;text-align:left;background:none;border:0;color:#d5dbe8;padding:7px 9px;border-radius:7px;cursor:pointer;font-size:12.5px}.pzm button:hover{background:rgba(255,255,255,.06)}
.thinker.paused{border-color:rgba(122,162,255,.4);background:rgba(122,162,255,.06)}.thinker.paused .dot{background:#7aa2ff}.thinker.paused .pz{background:#3b5bdb;border-color:#3b5bdb;color:#fff}
.thinker b{color:var(--tx);font-weight:600}.dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:#5c6476;margin-right:6px}.dot.on{background:#ff9f5a;box-shadow:0 0 8px #ff9f5a;animation:bl 1.2s infinite}@keyframes bl{50%{opacity:.35}}
main{overflow:auto;position:relative}
.view{display:none;min-height:100%}.view.on{display:block}
iframe.full{border:0;width:100%;height:100vh;display:block;background:#07080c}
.top{position:sticky;top:0;z-index:5;display:flex;gap:10px;align-items:center;padding:16px 26px;background:rgba(11,13,18,.88);backdrop-filter:blur(10px);border-bottom:1px solid var(--ln)}
.search{flex:1;display:flex;align-items:center;gap:9px;background:var(--pn);border:1px solid var(--ln);border-radius:12px;padding:0 12px;max-width:640px}
.search input{flex:1;background:none;border:0;outline:0;padding:11px 0}.search kbd{font-size:11px;color:var(--mu);border:1px solid var(--ln);border-radius:5px;padding:1px 6px}
.btn{display:inline-flex;align-items:center;gap:7px;background:var(--pn);border:1px solid var(--ln);border-radius:10px;padding:9px 13px;cursor:pointer;white-space:nowrap}
.btn:hover{border-color:rgba(124,140,255,.5)}.btn.pri{background:var(--acc);border-color:var(--acc);color:#fff}
.wrap{padding:22px 26px 40px;max-width:1500px}
h2{font-size:20px;margin:0 0 4px}.sub{color:var(--mu);font-size:13px;margin-bottom:18px}
.kpis{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:12px;margin-bottom:16px}
.kpi{background:var(--pn);border:1px solid var(--ln);border-radius:14px;padding:14px 16px;cursor:pointer;transition:.15s}.kpi:hover{border-color:rgba(124,140,255,.4)}
.kpi .v{font-size:26px;font-weight:650;letter-spacing:-.5px}.kpi .l{color:var(--mu);font-size:12px;margin-top:2px}.kpi .v small{font-size:12px;color:var(--mu);font-weight:400;margin-left:4px}
.chips{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:16px}.chip{border:1px solid var(--ln);background:var(--pn);border-radius:99px;padding:5px 12px;font-size:12px;cursor:pointer;color:#c3c9d6}
.chip.on{background:rgba(124,140,255,.16);border-color:rgba(124,140,255,.55);color:#fff}
.grid{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr) minmax(0,1fr);gap:14px}
.card{background:var(--pn);border:1px solid var(--ln);border-radius:16px;padding:16px;min-width:0;display:flex;flex-direction:column}
.card h3{font-size:13px;margin:0 0 12px;display:flex;align-items:center;gap:8px;color:#cfd5e2;font-weight:600}.card h3 .n{color:var(--mu);font-weight:400}.card h3 .more{margin-left:auto;color:var(--acc);font-weight:400;font-size:12px;cursor:pointer}
.span2{grid-column:span 2}.tall{grid-row:span 2}
.list{display:flex;flex-direction:column;gap:2px;overflow:auto;max-height:340px}.tall .list{max-height:none}
.it{display:flex;gap:10px;padding:8px 8px;border-radius:9px;cursor:pointer;align-items:flex-start}.it:hover{background:rgba(255,255,255,.035)}
.it .d{width:8px;height:8px;border-radius:50%;margin-top:6px;flex:none}.it .t{line-height:1.45;overflow:hidden;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical}
.it .m{color:var(--mu);font-size:11.5px;margin-top:2px}.empty{color:var(--mu);font-size:13px;padding:14px 8px}
.bar{height:4px;background:#232838;border-radius:3px;overflow:hidden;margin-top:6px;width:120px}.bar i{display:block;height:100%;background:linear-gradient(90deg,#22d3ee,#7c8cff)}
.tag{display:inline-block;font-size:11px;padding:1px 7px;border-radius:99px;background:rgba(255,255,255,.06);color:#b9c0ce;margin-right:5px}
#flow{width:100%;height:150px;display:block;border-radius:12px;background:radial-gradient(ellipse at center,rgba(124,140,255,.08),transparent 70%)}
.feed{display:flex;flex-direction:column;gap:6px;margin-top:10px;overflow:auto;max-height:420px}
.ev{display:flex;gap:10px;padding:8px 10px;border-radius:10px;background:rgba(255,255,255,.025);border:1px solid transparent;animation:inn .45s ease}
.ev.fresh{border-color:var(--c);box-shadow:0 0 0 1px var(--c) inset,0 0 18px -6px var(--c)}
@keyframes inn{from{opacity:0;transform:translateY(-6px)}to{opacity:1;transform:none}}
.ev .ic{width:26px;height:26px;border-radius:8px;display:grid;place-items:center;flex:none;font-size:13px}.ev .t{font-size:12.5px;line-height:1.45}.ev .m{font-size:11px;color:var(--mu)}
.dir{font-size:10px;font-weight:700;padding:1px 6px;border-radius:5px;margin-right:5px}.dir.i{background:rgba(90,212,138,.14);color:var(--in)}.dir.o{background:rgba(255,209,102,.14);color:var(--out)}
/* timeline */
.tl-day{margin:22px 0 8px;font-size:13px;color:var(--mu);font-weight:600;display:flex;align-items:center;gap:10px}.tl-day:after{content:"";flex:1;height:1px;background:var(--ln)}
.tl{position:relative;padding-left:26px}.tl:before{content:"";position:absolute;left:8px;top:6px;bottom:6px;width:2px;background:var(--ln)}
.tli{position:relative;padding:10px 14px;background:var(--pn);border:1px solid var(--ln);border-radius:12px;margin-bottom:8px;cursor:pointer}
.tli:hover{border-color:rgba(124,140,255,.4)}.tli:before{content:"";position:absolute;left:-23px;top:15px;width:10px;height:10px;border-radius:50%;background:var(--c);box-shadow:0 0 0 3px var(--bg)}
.tli .h{display:flex;gap:8px;align-items:baseline}.tli .h b{font-weight:600}.tli .h span{color:var(--mu);font-size:12px;margin-left:auto;white-space:nowrap}
.tli .s{color:#aeb5c3;font-size:12.5px;margin-top:4px;line-height:1.5}.kids{display:flex;flex-direction:column;gap:3px;margin-top:8px}.kids div{font-size:12px;color:#c9cfdb}
.seg{display:inline-flex;border:1px solid var(--ln);border-radius:10px;overflow:hidden}.seg button{background:var(--pn);border:0;padding:7px 12px;cursor:pointer;color:#aab1c0}.seg button.on{background:rgba(124,140,255,.18);color:#fff}
/* drawer */
#dr{position:fixed;top:0;right:0;width:420px;max-width:92vw;height:100vh;background:#12151d;border-left:1px solid var(--ln);transform:translateX(100%);transition:.25s;z-index:20;padding:22px;overflow:auto;box-shadow:-20px 0 40px rgba(0,0,0,.4)}
#dr.on{transform:none}#dr .x{position:absolute;right:16px;top:14px;cursor:pointer;color:var(--mu);font-size:18px}
#dr h4{margin:4px 0 14px;font-size:16px}#dr .box{background:var(--pn2);border:1px solid var(--ln);border-radius:12px;padding:13px;line-height:1.6;white-space:pre-wrap;font-size:13.5px}
#dr .kv{display:grid;grid-template-columns:110px 1fr;gap:6px 10px;font-size:12.5px;margin:14px 0}#dr .kv div:nth-child(odd){color:var(--mu)}
#dr .acts{display:flex;gap:8px;margin-top:16px;flex-wrap:wrap}
#sr{display:none}#sr.on{display:block}
@media (max-width:1150px){.kpis{grid-template-columns:repeat(3,1fr)}.grid{grid-template-columns:1fr 1fr}.span2{grid-column:span 2}}
@media (max-width:760px){#app{grid-template-columns:64px 1fr}.nv span,.logo div,.thinker,.nv .ext{display:none}.grid{grid-template-columns:1fr}.span2{grid-column:auto}.kpis{grid-template-columns:repeat(2,1fr)}}
.sugg{margin:-2px 0 8px 18px;padding:8px 10px;border-radius:9px;background:rgba(90,212,138,.08);border:1px solid rgba(90,212,138,.25);font-size:12.5px;line-height:1.5}.sugg b{color:#5ad48a}.sugg .m{color:var(--mu)}.sugg button{margin:6px 6px 0 0;background:var(--pn);border:1px solid var(--ln);border-radius:7px;padding:3px 9px;font-size:12px;cursor:pointer;color:inherit}.sugg button:first-child{background:#2f9e6a;border-color:#2f9e6a;color:#fff}
</style></head><body><div id="app">
<nav>
 <div class="logo"><i></i><div><b>Shared Brain</b><small>Shared memory for AI</small></div></div>
 <button class="nv" data-v="brain"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 4a3 3 0 0 0-3 3 3 3 0 0 0-2 5 3 3 0 0 0 2 5 3 3 0 0 0 6 1V5a2 2 0 0 0-3-1zM15 4a3 3 0 0 1 3 3 3 3 0 0 1 2 5 3 3 0 0 1-2 5 3 3 0 0 1-6 1"/></svg><span>Brain 3D</span></button>
 <button class="nv" data-v="home"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="7" height="9" rx="1.5"/><rect x="14" y="3" width="7" height="5" rx="1.5"/><rect x="14" y="12" width="7" height="9" rx="1.5"/><rect x="3" y="16" width="7" height="5" rx="1.5"/></svg><span>Overview</span></button>
 <button class="nv" data-v="time"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 7v5l3 2"/><circle cx="12" cy="12" r="9"/></svg><span>Timeline</span></button>
 <div class="sep"></div>
 <button class="nv" id="nAgent"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/></svg><span>Ask Agent</span><em class="ext">↗</em></button>
 <button class="nv" id="nUp"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 15V3M7 8l5-5 5 5"/><path d="M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/></svg><span>Add files</span></button>
 <div class="thinker" id="thk"><div class="th-h"><span class="dot" id="tdot"></span><b id="tst">Local model</b><span class="th-t" id="ttm"></span></div><div id="tdo">–</div>
  <div class="th-x"><div class="th-bar"><i></i></div><div class="th-l">Recently learned</div><div id="tfound"><div class="th-e">Nothing yet…</div></div><div class="th-f" id="tft"></div></div>
  <div class="th-p" id="tpz"><button class="pz" id="pzb" title="Free the GPU and RAM, e.g. while gaming">⏸ Pause</button><div class="pzm" id="pzm"><button data-m="60">1 hour</button><button data-m="180">3 hours</button><button data-m="0">Until I resume</button></div></div></div>
</nav>
<main>
 <section class="view on" id="v-home">
  <div class="top"><label class="search"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#8b93a5" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg><input id="q" placeholder="Search knowledge, tasks, past chats or files..." autocomplete="off"><kbd>/</kbd></label>
   <button class="btn" onclick="openAgent(q.value)">💬 Ask Agent</button><button class="btn pri" onclick="brainUpload()">📥 Add files</button></div>
  <div class="wrap">
   <div id="sr"><div style="display:flex;align-items:center;gap:10px;margin-bottom:12px"><h2 style="margin:0">Search results</h2><span class="sub" style="margin:0" id="srn"></span><button class="btn" style="margin-left:auto" onclick="clearSearch()">✕ Close</button></div>
    <div class="grid" style="grid-template-columns:1fr 1fr"><div class="card"><h3>Knowledge</h3><div class="list" id="srm"></div></div><div class="card"><h3>Chats / files</h3><div class="list" id="src"></div></div></div><div style="height:22px"></div></div>
   <div id="home">
   <h2 id="hello">Overview</h2><div class="sub" id="upd">Loading…</div>
   <div class="kpis" id="kpis"></div>
   <div class="chips" id="proj"></div>
   <div class="grid">
    <div class="card tall"><h3>⚡ Live activity <span class="n">data in & out</span></h3><canvas id="flow"></canvas><div class="feed" id="feed"><div class="empty">Waiting for activity… when AI reads or saves knowledge, it shows up here</div></div></div>
    <div class="card"><h3>📌 Open tasks <span class="n" id="ntodo"></span></h3><div class="list" id="ltodo"></div></div>
    <div class="card"><h3>✨ Latest knowledge</h3><div class="list" id="lnew"></div></div>
    <div class="card"><h3>💬 Recent chats <span class="more" onclick="go('time')">View timeline →</span></h3><div class="list" id="lconv"></div></div>
    <div class="card"><h3>🎓 Lessons that AI Learned</h3><div class="list" id="llesson"></div></div>
   </div>
   <div class="grid" style="margin-top:14px;grid-template-columns:1fr 1fr">
    <div class="card"><h3>📄 Added files <span class="more" onclick="brainUpload()">+ Add files</span></h3><div class="list" id="lfile"></div></div>
    <div class="card"><h3>📚 All knowledge by category</h3><div class="list" id="ltype"></div></div>
   </div></div>
  </div>
 </section>
 <section class="view" id="v-net"></section>
 <section class="view" id="v-brain"></section>
 <section class="view" id="v-time">
  <div class="top"><h2 style="margin:0;font-size:17px">Timeline</h2><div class="seg" id="tdays" style="margin-left:14px"><button data-d="7">7 days</button><button data-d="30" class="on">30 days</button><button data-d="90">90 days</button></div>
   <div class="seg" id="tkind" style="margin-left:6px"><button data-k="all" class="on">All</button><button data-k="conv">Chats</button><button data-k="file">Files</button><button data-k="mem">Knowledge</button></div></div>
  <div class="wrap" id="tlw"><div class="empty">Loading…</div></div>
 </section>
</main></div>
<div id="dr"><span class="x" onclick="dr.classList.remove('on')">✕</span><div id="drc"></div></div>
<script>
const $=id=>document.getElementById(id);const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const TY={todo:["#5ad48a","Open tasks"],decision:["#e9c46a","Decision"],fact:["#6aa9f5","Fact"],lesson:["#22d3ee","Lessons"],preference:["#e98bb8","Preference"],convention:["#a98bf0","Rule"],howto:["#4cc3b5","How-to"],bug:["#ef6b6b","Bug"],note:["#b8f05a","Short-term note"],episode:["#8d96a9","Work log"],person:["#f0a070","Person"]};
const AG={codex:"Codex","claude-code":"Claude Code",claude:"Claude",chat:"Claude",chatgpt:"ChatGPT","claude-chat":"Claude Chat",file:"Files","local-agent":"Brain Agent"};
const AGC={codex:"#ff5d8f","claude-code":"#ff9f5a",claude:"#ff9f5a",chat:"#ff9f5a",chatgpt:"#10a37f","claude-chat":"#ff9f5a",file:"#4fc3f7","local-agent":"#8b9bff"};
const NAMES=__BRAIN_PROJECT_LABELS_APP__;
const pj=s=>!s||s==='global'?'General':(NAMES[s.replace('project:','')]||s.replace('project:','').replace(/[-_]+/g,' '));
const when=d=>{if(!d)return'';const t=new Date(d.replace(' ','T'));const s=(Date.now()-t)/1000;if(s<60)return'just now';if(s<3600)return Math.floor(s/60)+' min ago';if(s<86400)return Math.floor(s/3600)+' h ago';if(s<86400*7)return Math.floor(s/86400)+' d ago';return d.slice(8,10)+'/'+d.slice(5,7)};
let D={mem:[],conv:[]},FILES=[],ST={},proj='';
/* ---------- navigation ---------- */
const views={home:'v-home',net:'v-net',time:'v-time',brain:'v-brain'};
function go(v){if(v==='net')v='brain';{const f=$('v-brain').querySelector('iframe');if(f&&f.contentWindow)f.contentWindow.postMessage({sbPause:v!=='brain'||!!TH.wasPaused},'*')}document.querySelectorAll('.nv[data-v]').forEach(b=>b.classList.toggle('on',b.dataset.v===v));Object.entries(views).forEach(([k,id])=>$(id).classList.toggle('on',k===v));
 if(v==='net'&&!$('v-net').firstChild)$('v-net').innerHTML='<iframe class="full" src="/graph?mode=network&inapp=1"></iframe>';
 if(v==='brain'&&!$('v-brain').firstChild)$('v-brain').innerHTML='<iframe class="full" src="/graph?inapp=1"></iframe>';
 if(v==='time')loadTime();if(location.hash!=='#'+v)history.replaceState(null,'','#'+v)}
document.querySelectorAll('.nv[data-v]').forEach(b=>b.onclick=()=>go(b.dataset.v));
const openAgent=q=>window.open('/agent'+(q?'?q='+encodeURIComponent(q):''),'brainagent','width=560,height=820');
$('nAgent').onclick=()=>openAgent();$('nUp').onclick=()=>brainUpload();
function openNet(id){go('brain');const f=$('v-brain').querySelector('iframe');f.src='/graph?inapp=1&focus='+encodeURIComponent(id)}
/* ---------- dashboard ---------- */
async function load(){try{const [m,inb,st]=await Promise.all([fetch('/api/map',{cache:'no-store'}).then(r=>r.json()),fetch('/api/inbox',{cache:'no-store'}).then(r=>r.json()),fetch('/api/stats',{cache:'no-store'}).then(r=>r.json())]);
 D=m;FILES=inb.files||[];ST=st;render();thinker(m.thinker)}catch(e){$('upd').textContent='Cannot reach the brain — run restart-brain-ui.cmd';setTimeout(load,3000)}}
const act=x=>x.status==='active';const inP=x=>!proj||x.scope===proj;
function itemMem(x){const t=TY[x.type]||["#8b93a5",x.type];return `<div class="it" onclick="showMem(${x.id})"><span class="d" style="background:${t[0]}"></span><div style="min-width:0"><div class="t">${esc(x.content)}</div><div class="m">${t[1]} · ${esc(pj(x.scope))} · ${when(x.updated)}</div></div></div>`}
function render(){const mem=D.mem.filter(act),hr=new Date().getHours();
 $('hello').textContent=(hr<12?'Good morning':hr<17?'Good afternoon':'Good evening')+' 👋';
 $('upd').textContent=`Updated ${D.now} · search: ${ST.semantic_search?'semantic':'keyword'} · ${Object.entries(ST.conversations_by_agent||{}).map(([a,n])=>(AG[a]||a)+' '+n).join(' · ')}`;
 const K=[['Total knowledge',mem.length,'','home'],['Open tasks',mem.filter(x=>x.type==='todo').length,'','todo'],['Lessons',mem.filter(x=>x.type==='lesson').length,'','lesson'],
  ['Chats stored',ST.conversations||0,`${ST.conversation_turns||0} messages`,'time'],['Files',FILES.filter(f=>f.status==='ok').length,'','file'],['Waiting to digest',D.undigested||0,'','time']];
 $('kpis').innerHTML=K.map(([l,v,s,k])=>`<div class="kpi" data-k="${k}"><div class="v">${v}${s?`<small>${s}</small>`:''}</div><div class="l">${l}</div></div>`).join('');
 document.querySelectorAll('.kpi').forEach(e=>e.onclick=()=>{const k=e.dataset.k;if(k==='time')go('time');else if(k==='file')$('lfile').scrollIntoView({behavior:'smooth'});else if(k!=='home')$(k==='todo'?'ltodo':'llesson').scrollIntoView({behavior:'smooth',block:'center'})});
 const ps={};mem.forEach(x=>{if(x.scope!=='global')ps[x.scope]=(ps[x.scope]||0)+1});
 $('proj').innerHTML=`<span class="chip ${proj?'':'on'}" data-p="">All projects</span>`+Object.entries(ps).sort((a,b)=>b[1]-a[1]).map(([p,n])=>`<span class="chip ${proj===p?'on':''}" data-p="${esc(p)}">${esc(pj(p))} · ${n}</span>`).join('');
 document.querySelectorAll('#proj .chip').forEach(c=>c.onclick=()=>{proj=c.dataset.p;render()});
 const todo=mem.filter(x=>x.type==='todo'&&inP(x)).sort((a,b)=>b.imp-a.imp||b.updated.localeCompare(a.updated));$('ntodo').textContent=todo.length;
 const SUGG={};(D.todo_done||[]).forEach(x=>SUGG[x.id]=x);
 $('ltodo').innerHTML=todo.map(x=>{const g=SUGG[x.id];return itemMem(x)+(g?`<div class="sugg"><b>Looks done?</b> “${esc(g.quote)}” <span class="m">— ${esc(g.conv||'')}</span><div><button onclick="todoDone(${x.id},'close')">✓ Close it</button><button onclick="todoDone(${x.id},'keep')">Keep open</button></div></div>`:'')}).join('')||'<div class="empty">No open tasks 🎉</div>';
 $('lnew').innerHTML=mem.filter(x=>x.type!=='todo'&&x.type!=='lesson'&&inP(x)).sort((a,b)=>b.updated.localeCompare(a.updated)).slice(0,12).map(itemMem).join('')||'<div class="empty">Nothing yet</div>';
 $('llesson').innerHTML=mem.filter(x=>x.type==='lesson'&&inP(x)).sort((a,b)=>(b.conf||.5)-(a.conf||.5)).map(x=>`<div class="it" onclick="showMem(${x.id})"><span class="d" style="background:#22d3ee"></span><div style="min-width:0"><div class="t">${esc(x.content)}</div><div class="m">Confirmed ${x.times} times · ${esc(pj(x.scope))}</div><div class="bar"><i style="width:${Math.round((x.conf||.5)*100)}%"></i></div></div></div>`).join('')||'<div class="empty">No lessons yet</div>';
 $('lconv').innerHTML=(D.conv||[]).filter(c=>!proj||('project:'+c.project)===proj).map(c=>`<div class="it" onclick="openNet('c:${esc(c.agent)}:${esc(c.session_id)}')"><span class="d" style="background:${AGC[c.agent]||'#8b93a5'}"></span><div style="min-width:0"><div class="t">${esc(c.title||'(untitled)')}</div><div class="m">${AG[c.agent]||c.agent} · ${c.turns} ${c.agent==='file'?'parts':'messages'} · ${when(c.date)} · ${c.digested?'<span style="color:#5ad48a">Digested</span>':'<span style="color:#e98b5a">To digest</span>'}</div></div></div>`).join('')||'<div class="empty">No chats yet</div>';
 $('lfile').innerHTML=FILES.map(f=>`<div class="it" ${f.session_id?`onclick="openNet('c:file:${esc(f.session_id)}')"`:''}><span class="d" style="background:${f.status==='ok'?'#4fc3f7':f.status==='skipped'?'#8b93a5':'#ef6b6b'}"></span><div style="min-width:0"><div class="t">${esc(f.name)}</div><div class="m">${{ok:'Read',skipped:'Not supported yet',failed:'Unreadable',duplicate:'Duplicate'}[f.status]||f.status} · ${f.kind==='chats'?'Imported chats':'Document'} · ${when(f.date)}</div></div></div>`).join('')||'<div class="empty">No files yet — Drop files anywhere on this page</div>';
 const bt={};mem.filter(inP).forEach(x=>bt[x.type]=(bt[x.type]||0)+1);const mx=Math.max(1,...Object.values(bt));
 $('ltype').innerHTML=Object.entries(bt).sort((a,b)=>b[1]-a[1]).map(([t,n])=>`<div class="it" style="align-items:center" onclick="openType('${t}')"><span class="d" style="margin:0;background:${(TY[t]||['#888'])[0]}"></span><div style="flex:1">${(TY[t]||[0,t])[1]}</div><div style="width:45%;height:6px;background:#1d2230;border-radius:4px;overflow:hidden"><i style="display:block;height:100%;width:${n/mx*100}%;background:${(TY[t]||['#888'])[0]}"></i></div><div style="width:34px;text-align:right;color:var(--mu)">${n}</div></div>`).join('')}
async function todoDone(id,action){await fetch('/api/todo-done',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id,action})});load()}
function openType(t){const xs=D.mem.filter(act).filter(x=>x.type===t&&inP(x));drawer(`<div class="m" style="color:var(--mu);font-size:12px">${proj?esc(pj(proj)):'All projects'}</div><h4>${(TY[t]||[0,t])[1]} · ${xs.length}</h4><div class="list" style="max-height:none">${xs.map(itemMem).join('')}</div>`)}
function drawer(h){$('drc').innerHTML=h;$('dr').classList.add('on')}
function showMem(id){const x=D.mem.find(m=>m.id===id);if(!x)return;const t=TY[x.type]||["#888",x.type];
 drawer(`<span class="tag" style="background:${t[0]}22;color:${t[0]}">${t[1]}</span><span class="tag">#${x.id}</span><h4>${esc(pj(x.scope))}</h4><div class="box">${esc(x.content)}</div>
 <div class="kv"><div>Saved by</div><div>${esc((x.src||'').replace('digest:','digested by ').replace('local:','Local model '))}</div><div>Updated</div><div>${esc(x.updated)}</div><div>Memory tiers</div><div>${{short:'Short-term',long:'Long-term',learned:'Learned'}[x.tier]||x.tier}</div>${x.type==='lesson'?`<div>Confidence</div><div>${Math.round((x.conf||.5)*100)}% · Confirm ${x.times} times</div>`:''}${x.expires?`<div>Expires</div><div>${x.expires}</div>`:''}</div>
 <div class="acts"><button class="btn" onclick="openNet('m${x.id}');dr.classList.remove('on')">🕸 View in 3D</button><button class="btn" onclick="openAgent('${esc(x.content.slice(0,60)).replace(/'/g,'')}')">💬 Ask Agent more</button><button class="btn" style="margin-left:auto;color:#ef6b6b" onclick="forgetMem(${x.id})">Forget this</button></div>`)}
async function forgetMem(id){if(!confirm('Forget knowledge #'+id+' ?'))return;await fetch('/api/forget?id='+id,{method:'POST'});$('dr').classList.remove('on');load()}
/* ---------- search ---------- */
async function search(){const v=$('q').value.trim();if(!v)return clearSearch();$('sr').classList.add('on');$('srm').innerHTML=$('src').innerHTML='<div class="empty">Searching…</div>';
 const r=await fetch('/api/search?q='+encodeURIComponent(v)).then(r=>r.json());$('srn').textContent=r.length+' knowledge items';
 r.forEach(x=>{if(!D.mem.find(m=>m.id===x.id))D.mem.push({...x,src:x.source,imp:x.importance,tier:x.tier||'long',times:1})});
 $('srm').innerHTML=r.map(x=>itemMem({...x,updated:x.updated||''})).join('')||'<div class="empty">No matching knowledge</div>';
 const c=await fetch('/api/conv?q='+encodeURIComponent(v)).then(r=>r.ok?r.json():[]).catch(()=>[]);
 $('src').innerHTML=c.map(x=>`<div class="it" onclick="openNet('c:${esc(x.agent)}:${esc(x.session_id)}')"><span class="d" style="background:${AGC[x.agent]||'#888'}"></span><div style="min-width:0"><div class="t">${esc(x.conversation)}</div><div class="m">${AG[x.agent]||x.agent} · ${when(x.date)}</div><div class="m" style="color:#aeb5c3">${esc((x.agent==='file'?x.answer:x.user).slice(0,160))}</div></div></div>`).join('')||'<div class="empty">Not found</div>'}
function clearSearch(){$('sr').classList.remove('on');$('q').value=''}
$('q').addEventListener('keydown',e=>{if(e.key==='Enter')search();if(e.key==='Escape')clearSearch()});
addEventListener('keydown',e=>{if(e.key==='/'&&document.activeElement.tagName!=='INPUT'){e.preventDefault();go('home');$('q').focus()}if(e.key==='Escape')$('dr').classList.remove('on')});
/* ---------- thinker ---------- */
/* the card expands while the local model works and says what it is doing */
const TH_TR=[[/^ย่อยแชตและตรวจหลักฐาน:\s*/,'Digesting chat & checking evidence: '],[/^อ่านไฟล์และตรวจหลักฐาน:\s*/,'Reading file & checking evidence: '],[/^ย่อยแชต:\s*/,'Digesting chat: '],[/^อ่านไฟล์:\s*/,'Reading file: '],
 [/^ตรวจบทเรียนที่รอยืนยัน/,'Reviewing pending lessons'],[/^กำลังเริ่มระบบ/,'Starting up'],[/^ค้นหลักฐาน/,'Looking for evidence']];
const thTr=x=>{x=String(x||'');for(const [r,v] of TH_TR)x=x.replace(r,v);return x};
let TH={t:{},off:0,found:[],t0:0};
const mmss=x=>{x=Math.max(0,Math.round(x));return Math.floor(x/60)+':'+String(x%60).padStart(2,'0')};
function thinker(t){t=t||{};TH.t=t;if(t.now)TH.off=Date.now()/1000-t.now;if(t.t0)TH.t0=t.t0;thDraw()}
function thDraw(){const t=TH.t,pu=+t.paused_until||0,paused=pu===-1||pu>0,on=!paused&&t.state==='thinking',nowS=Date.now()/1000-TH.off;
 $('thk').classList.toggle('on',on);$('thk').classList.toggle('paused',paused);$('tdot').classList.toggle('on',on);
 $('tst').textContent=paused?'Paused · game mode':!t.model?'No local model yet':on?'Thinking…':t.state==='resting'?'Taking a short break':'Model idle';
 $('ttm').textContent=paused?(pu>0?mmss(pu-nowS)+' left':''):on&&t.t0?mmss(nowS-t.t0):t.state==='resting'&&t.next?'next '+mmss(t.next-nowS):'';
 $('pzb').textContent=paused?'▶ Resume':'⏸ Pause';
 if(paused!==TH.wasPaused){TH.wasPaused=paused;const f=$('v-brain').querySelector('iframe');   /* game mode: stop drawing the 3D view too (it keeps the GPU busy) */
  if(f&&f.contentWindow)f.contentWindow.postMessage({sbPause:paused||!$('v-brain').classList.contains('on')},'*')}
 $('tdo').textContent=paused?'GPU and RAM are free. Background learning waits; search still works.':on?(thTr(t.doing)||'Preparing the next chat to digest…'):(t.model?t.model+(t.last?' · last thought '+t.last+(t.last_secs?' ('+t.last_secs+'s)':''):''):'–');
 const bk=t.backup;$('tft').textContent=(t.model||'')+' · '+(D.undigested||0)+' waiting'+(t.digested?' · '+t.digested+' done this session':'')+(bk?' · backup '+bk.at+(bk.ok?' ✓':' ⚠ check failed'):' · no backup yet')}
function drawFound(){$('tfound').innerHTML=TH.found.length?TH.found.map(f=>`<div>${f}</div>`).join(''):'<div class="th-e">Nothing yet…</div>'}
function thFound(e){const a=e.agent||'';if(!(a.startsWith('local')||a.startsWith('guarded')||a.startsWith('grounded')||a.startsWith('digest')))return;
 const k=EK[e.kind];if(!k||e.kind==='thinking')return;TH.found.unshift(`${k[0]} <b style="color:${k[1]}">${k[2]}</b> ${esc(String(e.text||'').slice(0,110))}`);TH.found=TH.found.slice(0,4);drawFound()}
setInterval(thDraw,1000);
$('pzb').onclick=async e=>{e.stopPropagation();const pu=+TH.t.paused_until||0;
 if(pu===-1||pu>0){await fetch('/api/resume',{method:'POST'});TH.t.paused_until=0;thDraw();return}$('pzm').classList.toggle('on')};
document.querySelectorAll('#pzm button').forEach(b=>b.onclick=async e=>{e.stopPropagation();$('pzm').classList.remove('on');
 const r=await fetch('/api/pause',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({minutes:+b.dataset.m})}).then(r=>r.json());
 TH.t.paused_until=r.paused_until;TH.t.state='paused';thDraw()});
addEventListener('click',()=>$('pzm').classList.remove('on'));
/* ---------- live flow: data IN and OUT ---------- */
const cv=$('flow'),cx=cv.getContext('2d');let W=0,H=0,DPR=devicePixelRatio||1;
function rs(){W=cv.clientWidth;H=cv.clientHeight;cv.width=W*DPR;cv.height=H*DPR}addEventListener('resize',rs);
const SRC={file:{n:'Files',c:'#4fc3f7',x:.1,y:.3},codex:{n:'Codex',c:'#ff5d8f',x:.1,y:.72},claude:{n:'Claude',c:'#ff9f5a',x:.9,y:.3},agent:{n:'Brain Agent',c:'#8b9bff',x:.9,y:.72},local:{n:'Local model',c:'#b8f05a',x:.5,y:.9}};
const sk=a=>{a=(a||'').toLowerCase();if(a==='file'||a==='chatgpt'||a==='claude-chat')return'file';if(a.includes('codex'))return'codex';if(a==='local-agent')return'agent';if(a.startsWith('local:')||a.startsWith('digest'))return'local';if(a.includes('claude')||a==='chat')return'claude';return'agent'};
let parts=[],pulse={},corePulse=0;
function emitFlow(src,out,c,n=4){for(let i=0;i<n;i++)setTimeout(()=>parts.push({s:src,out,c,t:0,j:(Math.random()-.5)*.25}),i*110);pulse[src]=performance.now()}
function frame(t){if(!W)rs();cx.setTransform(DPR,0,0,DPR,0,0);cx.clearRect(0,0,W,H);const C={x:W/2,y:H*.46};
 for(const k in SRC){const s=SRC[k],x=s.x*W,y=s.y*H,pk=Math.max(0,1-(t-(pulse[k]||0))/900);
  cx.strokeStyle='rgba(140,150,190,.13)';cx.lineWidth=1;cx.setLineDash([3,5]);cx.beginPath();cx.moveTo(x,y);cx.quadraticCurveTo((x+C.x)/2,(y+C.y)/2-18,C.x,C.y);cx.stroke();cx.setLineDash([]);
  cx.fillStyle=s.c;cx.globalAlpha=.25+pk*.6;cx.beginPath();cx.arc(x,y,9+pk*7,0,7);cx.fill();cx.globalAlpha=1;cx.beginPath();cx.arc(x,y,4.5,0,7);cx.fill();
  cx.fillStyle=pk>0?'#fff':'#9aa3b5';cx.font='11px "Segoe UI","Leelawadee UI",sans-serif';cx.textAlign=s.x<.5?'left':s.x>.5?'right':'center';cx.fillText(s.n,s.x<.5?x+15:s.x>.5?x-15:x,s.x===.5?y-12:y+4)}
 const cp=Math.max(0,1-(t-corePulse)/900),g=cx.createRadialGradient(C.x,C.y,0,C.x,C.y,34+cp*16);g.addColorStop(0,'rgba(183,194,255,.95)');g.addColorStop(.45,'rgba(124,140,255,.5)');g.addColorStop(1,'rgba(124,140,255,0)');
 cx.fillStyle=g;cx.beginPath();cx.arc(C.x,C.y,34+cp*16,0,7);cx.fill();cx.fillStyle='#fff';cx.font='600 11px "Segoe UI","Leelawadee UI",sans-serif';cx.textAlign='center';cx.fillText('Shared Brain',C.x,C.y+4);
 parts=parts.filter(p=>{p.t+=.018;const k=Math.min(1,p.t),e=k<.5?2*k*k:1-Math.pow(-2*k+2,2)/2,s=SRC[p.s],a={x:s.x*W,y:s.y*H},m={x:(a.x+C.x)/2,y:(a.y+C.y)/2-18+p.j*60},u=p.out?e:1-e;
  const x=(1-u)*(1-u)*C.x+2*(1-u)*u*m.x+u*u*a.x,y=(1-u)*(1-u)*C.y+2*(1-u)*u*m.y+u*u*a.y;
  cx.fillStyle=p.c;cx.shadowColor=p.c;cx.shadowBlur=12;cx.beginPath();cx.arc(x,y,3.2,0,7);cx.fill();cx.shadowBlur=0;
  if(k>=1){if(p.out)pulse[p.s]=performance.now();else corePulse=performance.now();return false}return true});
 requestAnimationFrame(frame)}requestAnimationFrame(frame);
window.onBrainDrop=files=>emitFlow('file',false,'#4fc3f7',Math.min(8,files.length*3));
const EK={todo_done:["☑️","#5ad48a","Task looks done"],pause:["⏸","#7aa2ff","Paused"],resume:["▶","#7aa2ff","Resumed"],recall:["🔍","#ffd166","Recalled",1],read:["📖","#ffd166","Opened",1],context:["🧭","#ffd166","Read overview",1],new_fact:["✨","#6aa9f5","New knowledge"],new_decision:["⚖️","#e9c46a","New decision"],new_todo:["📌","#5ad48a","New task"],new_lesson:["🎓","#22d3ee","New lesson"],new_preference:["💗","#e98bb8","Learned about you"],new_convention:["📏","#a98bf0","New rule"],new_howto:["🛠️","#4cc3b5","New how-to"],new_bug:["🐞","#ef6b6b","Bug"],new_note:["⚡","#b8f05a","Note"],reinforce:["🔁","#22d3ee","Lesson reinforced"],confirm:["✅","#22d3ee","Lesson confirmed"],digest:["🧩","#ff5d8f","Chat digested"],thinking:["🧠","#ff9f5a","Thinking"],file_in:["📥","#4fc3f7","New file read"],import_chats:["💬","#10a37f","Chats imported"],file_fail:["⚠️","#ef6b6b","Could not read file"],forget:["🗑️","#ef6b6b","Forget"],refresh:["♻️","#8a92a4","Memory refreshed"]};
let since=-1,need=false;
function evCard(e,fresh){const k=EK[e.kind];if(!k)return null;const out=k[3]===1,inn=!out&&e.kind!=='thinking'&&e.kind!=='forget'&&e.kind!=='file_fail';const d=document.createElement('div');d.className='ev'+(fresh?' fresh':'');d.style.setProperty('--c',k[1]);
 const who=AG[e.agent]||(e.agent||'').replace('local:','Local model ').replace('digest:','');
 d.innerHTML=`<div class="ic" style="background:${k[1]}22">${k[0]}</div><div style="min-width:0"><div class="t">${out?'<span class="dir o">OUT ↑</span>':inn?'<span class="dir i">IN ↓</span>':''}<b style="color:${k[1]}">${k[2]}</b> ${esc(e.text)}</div><div class="m">${e.ts} · ${esc(who)}</div></div>`;
 if(fresh)setTimeout(()=>d.classList.remove('fresh'),2500);
 d.onclick=()=>{if(e.memory_id)showMem(e.memory_id);else if(e.conv&&!e.conv.includes(','))openNet(e.conv)};return d}
async function poll(){try{const r=await fetch('/api/events?since='+Math.max(since,0),{cache:'no-store'}).then(r=>r.json());thinker(r.thinker);const feed=$('feed');
 const first=since<0;if(first)since=0;const fr=r.events.filter(e=>e.id>since);fr.forEach(e=>since=Math.max(since,e.id));
 if(fr.length&&feed.querySelector('.empty'))feed.innerHTML='';
 fr.forEach(e=>{if(!first)thFound(e);const d=evCard(e,!first);if(!d)return;feed.prepend(d);if(first)return;const k=EK[e.kind],s=sk(e.agent);
  if(k[3]===1)emitFlow(s,true,k[1],Math.min(8,Math.max(2,(e.conv||'').split(',').filter(Boolean).length)));
  else if(e.kind!=='thinking'&&e.kind!=='forget')emitFlow(s,false,k[1],e.kind==='file_in'||e.kind==='import_chats'?6:3);
  if(e.kind.startsWith('new_')||e.kind==='file_in'||e.kind==='digest'||e.kind==='import_chats'||e.kind==='forget')need=true});
 while(feed.children.length>60)feed.lastChild.remove();if(need){need=false;load()}}catch(e){}}
/* ---------- timeline ---------- */
let TD=30,TK='all',TL=null;
document.querySelectorAll('#tdays button').forEach(b=>b.onclick=()=>{TD=+b.dataset.d;document.querySelectorAll('#tdays button').forEach(x=>x.classList.toggle('on',x===b));loadTime(true)});
document.querySelectorAll('#tkind button').forEach(b=>b.onclick=()=>{TK=b.dataset.k;document.querySelectorAll('#tkind button').forEach(x=>x.classList.toggle('on',x===b));drawTime()});
async function loadTime(force){if(TL&&!force)return drawTime();TL=await fetch('/api/timeline?days='+TD,{cache:'no-store'}).then(r=>r.json());drawTime()}
function drawTime(){if(!TL)return;const items=[],kids={};
 TL.memories.forEach(m=>{if(m.origin){(kids[m.origin]=kids[m.origin]||[]).push(m)}});
 if(TK==='all'||TK==='conv')TL.convs.filter(c=>c.agent!=='file').forEach(c=>items.push({ts:c.date,k:'conv',c}));
 if(TK==='all'||TK==='file')TL.files.forEach(f=>items.push({ts:f.ts,k:'file',f}));
 if(TK==='mem'||TK==='all')TL.memories.filter(m=>TK==='mem'||!m.origin).forEach(m=>items.push({ts:m.ts,k:'mem',m}));
 items.sort((a,b)=>b.ts.localeCompare(a.ts));let html='',day='';const today=new Date().toISOString().slice(0,10),yd=new Date(Date.now()-864e5).toISOString().slice(0,10);
 items.slice(0,400).forEach(it=>{const d=it.ts.slice(0,10);if(d!==day){if(day)html+='</div>';day=d;html+=`<div class="tl-day">${d===today?'Today':d===yd?'Yesterday':new Date(d).toLocaleDateString('th-TH',{weekday:'long',day:'numeric',month:'short'})}</div><div class="tl">`}
  if(it.k==='conv'){const c=it.c,ks=kids[c.agent+':'+c.session_id]||[];html+=`<div class="tli" style="--c:${AGC[c.agent]||'#888'}" onclick="openNet('c:${esc(c.agent)}:${esc(c.session_id)}')"><div class="h"><b>💬 ${esc(c.title||'(untitled)')}</b><span>${AG[c.agent]||c.agent} · ${c.turns} messages · ${it.ts.slice(11)}</span></div>${c.summary?`<div class="s">${esc(c.summary)}</div>`:''}${ks.length?`<div class="kids">${ks.slice(0,6).map(m=>`<div><span style="color:${(TY[m.type]||['#888'])[0]}">● ${(TY[m.type]||[0,m.type])[1]}</span> ${esc(m.content.slice(0,140))}</div>`).join('')}${ks.length>6?`<div style="color:var(--mu)">+ more ${ks.length-6} items</div>`:''}</div>`:''}</div>`}
  else if(it.k==='file'){const f=it.f;html+=`<div class="tli" style="--c:#4fc3f7" ${f.session_id?`onclick="openNet('c:file:${esc(f.session_id)}')"`:''}><div class="h"><b>📥 ${esc(f.name)}</b><span>${f.kind==='chats'?'Chats imported':'Files'} · ${it.ts.slice(11)}</span></div></div>`}
  else{const m=it.m,t=TY[m.type]||['#888',m.type];html+=`<div class="tli" style="--c:${t[0]}" onclick="showMemT(${m.id})"><div class="h"><b style="font-weight:500">${esc(m.content.slice(0,180))}</b><span>${t[1]} · ${it.ts.slice(11)}</span></div></div>`}});
 $('tlw').innerHTML=(html?html+'</div>':'<div class="empty">No activity in this period</div>')}
function showMemT(id){if(D.mem.find(m=>m.id===id))showMem(id);else openNet('m'+id)}
/* ---------- start ---------- */
load();poll();setInterval(poll,2500);setInterval(load,60000);go((location.hash||'#brain').slice(1) in views?(location.hash||'#brain').slice(1):'brain');
</script></body></html>
"""


def _inline_json(value):
    return json.dumps(value).replace("<", r"\u003c")


DROP_JS = r"""(()=>{const st=document.createElement('style');st.textContent=`
#bdrop{position:fixed;inset:0;z-index:9999;display:none;align-items:center;justify-content:center;background:rgba(7,8,12,.8);backdrop-filter:blur(8px);font-family:"Segoe UI","Leelawadee UI",sans-serif}
#bdrop.on{display:flex}#bdrop .bx{border:2px dashed #7c8cff;border-radius:24px;padding:44px 60px;text-align:center;color:#e8ecf4;background:rgba(124,140,255,.08);animation:bpulse 1.6s ease-in-out infinite}
#bdrop .bx b{display:block;font-size:22px;margin:12px 0 8px}#bdrop .bx span{color:#9aa3b5;font-size:13px;line-height:1.7}
@keyframes bpulse{50%{border-color:#22d3ee;box-shadow:0 0 60px rgba(34,211,238,.18)}}
#bup{position:fixed;left:50%;bottom:104px;transform:translateX(-50%);z-index:9998;display:flex;flex-direction:column;gap:6px;font:13px "Segoe UI","Leelawadee UI",sans-serif}
#bup .it{background:rgba(18,21,30,.94);border:1px solid rgba(255,255,255,.09);color:#e8ecf4;padding:9px 14px;border-radius:12px;min-width:280px;max-width:440px;box-shadow:0 10px 34px rgba(0,0,0,.45)}
#bup .it span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;display:inline-block;max-width:400px;vertical-align:bottom}
#bup .bar{height:3px;background:#262b3a;border-radius:2px;margin-top:7px;overflow:hidden}#bup .bar i{display:block;height:100%;width:0;background:linear-gradient(90deg,#7c8cff,#22d3ee);transition:width .2s}`;
document.head.appendChild(st);
const ov=document.createElement('div');ov.id='bdrop';ov.innerHTML='<div class="bx"><div style="font-size:46px">📥</div><b>Drop files for the brain to learn</b><span>PDF · Word · Excel · PowerPoint · Text / code / CSV<br>Files Export chats from ChatGPT or Claude (.zip)</span></div>';document.body.appendChild(ov);
const up=document.createElement('div');up.id='bup';document.body.appendChild(up);
let dc=0;const hasF=e=>[...((e.dataTransfer&&e.dataTransfer.types)||[])].includes('Files');
addEventListener('dragenter',e=>{if(!hasF(e))return;e.preventDefault();dc++;ov.classList.add('on')});
addEventListener('dragover',e=>{if(hasF(e))e.preventDefault()});
addEventListener('dragleave',e=>{if(!hasF(e))return;dc=Math.max(0,dc-1);if(!dc)ov.classList.remove('on')});
addEventListener('drop',e=>{if(!hasF(e))return;e.preventDefault();dc=0;ov.classList.remove('on');send([...e.dataTransfer.files])});
function send(files){try{window.onBrainDrop&&files.length&&window.onBrainDrop(files)}catch(_){}files.forEach(f=>{const it=document.createElement('div');it.className='it';it.innerHTML='📄 <span></span><div class="bar"><i></i></div>';
 const sp=it.querySelector('span'),bar=it.querySelector('i');sp.textContent=f.name+' — uploading…';up.appendChild(it);
 if(f.size>300*1024*1024){sp.textContent=f.name+' — too large 300 MB';setTimeout(()=>it.remove(),8000);return}
 const x=new XMLHttpRequest();x.open('POST','/api/upload?name='+encodeURIComponent(f.name));
 x.upload.onprogress=p=>{if(p.lengthComputable)bar.style.width=(p.loaded/p.total*100)+'%'};
 x.onload=()=>{let r={};try{r=JSON.parse(x.responseText)}catch(_){}bar.style.width='100%';
  sp.textContent=f.name+(r.ok?' — sent — the brain is reading it…':' — upload failed: '+(r.error||x.status));setTimeout(()=>it.remove(),r.ok?6000:10000)};
 x.onerror=()=>{sp.textContent=f.name+' — Cannot reach the brain';setTimeout(()=>it.remove(),10000)};x.send(f)})}
window.brainUpload=()=>{const i=document.createElement('input');i.type='file';i.multiple=true;i.onchange=()=>send([...i.files]);i.click()};
})();
"""


def serve_ui(port: int = 8765, open_browser: bool = True):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype="application/json"):
            if ctype == "text/html" and isinstance(body, str) and body is not LIVE_HTML:
                for page in ("widget", "graph", "graph3d", "home", "lib", "app"):
                    labels = PROJECTS.get("labels", {}).get(page, {})
                    if page == "widget":
                        labels = {"global": "You & Rule", **labels}
                    body = body.replace(f"__BRAIN_PROJECT_LABELS_{page.upper()}__", _inline_json(labels))
                suggestions = PROJECTS.get("agent_suggestions", [
                    "What are my open tasks?", "What key lessons should the AI remember?",
                    "What did I discuss with Codex yesterday?",
                ])
                body = body.replace("__BRAIN_AGENT_SUGGESTIONS__", _inline_json(suggestions))
                body = body.replace("</body>", '<script src="/drop.js"></script></body>', 1)
            data = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(200)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.end_headers()
            self.wfile.write(data)

        def _trusted(self) -> bool:
            """Only this PC's own brain pages and local tools may talk to the brain.
            Host check stops DNS-rebinding; Origin check stops other websites in your browser from
            deleting memories or uploading files (simple cross-site POSTs skip CORS)."""
            allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
            host = (self.headers.get("Host") or "").lower()
            if host and host not in allowed:
                return False
            origin = (self.headers.get("Origin") or "").lower()
            if origin and origin not in {"http://" + a for a in allowed}:
                return False
            site = (self.headers.get("Sec-Fetch-Site") or "").lower()
            if self.command == "POST" and site in ("cross-site",):
                return False
            return True

        def _deny(self):
            self.send_response(403)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"forbidden: only the Shared Brain pages on this PC may call this")

        def do_OPTIONS(self):
            return self._deny()

        def do_GET(self):
            if not self._trusted():
                return self._deny()
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            scope = q.get("scope") or ""
            proj = scope[8:] if scope.startswith("project:") else None
            if u.path == "/":
                return self._send(APP_HTML, "text/html")
            if u.path == "/simple":
                return self._send(HOME_HTML, "text/html")
            if u.path == "/library":
                return self._send(LIB_HTML, "text/html")
            if u.path in ("/dashboard", "/app"):
                return self._send(APP_HTML, "text/html")
            if u.path == "/api/library":
                return self._send(json.dumps(library_data(), ensure_ascii=False))
            if u.path == "/classic":
                return self._send(UI_HTML, "text/html")
            if u.path == "/api/conv":
                return self._send(json.dumps(search_conversations(q.get("q", ""), k=12), ensure_ascii=False))
            if u.path == "/api/timeline":
                return self._send(json.dumps(timeline_data(int(q.get("days", 30) or 30)), ensure_ascii=False))
            if u.path == "/api/events":
                return self._send(json.dumps({"events": events_since(int(q.get("since", 0) or 0)), "thinker": {**THINKER, "now": now(), "paused_until": pause_until() if is_paused() else 0}}, ensure_ascii=False))
            if u.path == "/agent":
                return self._send(AGENT_HTML, "text/html")
            if u.path == "/live":
                return self._send(LIVE_HTML, "text/html")
            if u.path == "/drop.js":
                return self._send(DROP_JS, "application/javascript")
            if u.path == "/api/inbox":
                return self._send(json.dumps({"files": inbox_list(40), "state": INBOX_STATE, "folder": str(INBOX)}, ensure_ascii=False))
            if u.path == "/api/thinker":
                return self._send(json.dumps(THINKER, ensure_ascii=False))
            if u.path == "/api/embed-info":
                return self._send(json.dumps({"model": MODEL_NAME, "ready": EMB.serving and EMB.model is not None and EMB.model != "remote",
                                              "error": EMB.error}))
            if u.path in ("/graph", "/graph3d"):
                assets = ("three.min.js", "three-spritetext.min.js", "3d-force-graph.min.js")
                graph = GRAPH3D_HTML if all((HOME / "static" / f).is_file() for f in assets) else GRAPH_HTML
                return self._send(graph, "text/html")
            if u.path == "/graph2d":
                return self._send(GRAPH_HTML, "text/html")
            if u.path.startswith("/static/"):
                name = u.path[8:]
                f = HOME / "static" / name
                if re.fullmatch(r"[\w.\-]+\.js", name) and f.is_file():
                    data = f.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/javascript")
                    self.send_header("Cache-Control", "max-age=86400")
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_response(404)
                self.end_headers()
                return
            if u.path == "/api/graph":
                return self._send(json.dumps(graph_data(), ensure_ascii=False))
            if u.path in ("/map", "/widget"):
                return self._send(WIDGET_HTML, "text/html")
            if u.path == "/api/map":
                return self._send(json.dumps(map_data(), ensure_ascii=False))
            if u.path == "/api/stats":
                with _DB_LOCK:
                    return self._send(json.dumps(stats(), ensure_ascii=False))
            if u.path == "/api/search":
                res = recall(q.get("q", ""), proj, k=30, all_projects=not scope,
                             include_global=scope != "" and scope != "global" or not scope)
                if scope == "global":
                    res = [r for r in res if r["scope"] == "global"]
                return self._send(json.dumps(res, ensure_ascii=False))
            if u.path == "/api/list":
                rows = list_memories(proj, None, 200, all_scopes=not scope)
                return self._send(json.dumps(rows, ensure_ascii=False))
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            if not self._trusted():
                return self._deny()
            u = urlparse(self.path)
            if u.path == "/api/agent":
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n).decode() or "{}")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                def send(o):
                    self.wfile.write((json.dumps(o, ensure_ascii=False) + "\n").encode()); self.wfile.flush()
                try:
                    agent_chat(body.get("messages") or [], send)
                except Exception as e:
                    send({"type": "answer", "text": f"Error: {e}"})
                return
            if u.path == "/api/ask":
                n = int(self.headers.get("Content-Length") or 0)
                q_ = (json.loads(self.rfile.read(n).decode() or "{}").get("q") or "").strip()
                return self._send(json.dumps(ask_brain(q_) if q_ else {"answer": None, "hits": []}, ensure_ascii=False))
            if u.path == "/api/embed":
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n).decode() or "{}")
                if not (EMB.serving and EMB.available(wait=600)) or EMB.model == "remote":
                    self.send_response(503); self.end_headers(); return
                vecs = EMB.embed(body.get("texts", []), body.get("kind", "passage"))
                return self._send(json.dumps({"vectors": [[round(float(x), 6) for x in v] for v in vecs]}))
            if u.path == "/api/todo-done":
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n).decode() or "{}")
                return self._send(json.dumps(answer_todo_suggestion(int(body.get("id")), body.get("action") == "close"), ensure_ascii=False))
            if u.path in ("/api/pause", "/api/resume"):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n).decode() or "{}") if n else {}
                res = pause_brain(float(body.get("minutes") or 0)) if u.path == "/api/pause" else resume_brain()
                return self._send(json.dumps(res))
            if u.path == "/api/upload":
                n = int(self.headers.get("Content-Length") or 0)
                if n <= 0 or n > 300 * 1024 * 1024:
                    return self._send(json.dumps({"ok": False, "error": "ไฟล์ว่างหรือใหญ่เกิน 300 MB"}))
                name = parse_qs(u.query).get("name", ["file"])[0]
                data, left = bytearray(), n
                while left > 0:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    data += chunk; left -= len(chunk)
                return self._send(json.dumps(save_upload(name, bytes(data)), ensure_ascii=False))
            if u.path == "/api/forget":
                qs_ = parse_qs(u.query)
                mid = int(qs_.get("id", ["0"])[0])
                return self._send(json.dumps(forget(mid, "done (ticked in UI)" if qs_.get("reason", [""])[0] == "done" else "via UI")))
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    if sys.stdout:
        try:
            print(f"Shared Brain UI: http://127.0.0.1:{port}  (Ctrl+C to stop)")
        except Exception:
            pass
    if open_browser:
        try:
            import webbrowser
            webbrowser.open(f"http://127.0.0.1:{port}")
        except Exception:
            pass
    srv.serve_forever()


# ----------------------------------------------------------------- CLI
def _hook_cwd() -> str | None:
    """Claude Code / Codex hooks send JSON on stdin containing 'cwd'."""
    try:
        if not sys.stdin.isatty():
            data = sys.stdin.read()
            if data.strip():
                return json.loads(data).get("cwd")
    except Exception:
        pass
    return None


def _load_guard():
    """Codex's evidence guard (brain_guard_runtime.py) wraps this core. Load it whichever way the brain was
    started (Startup shortcut, MCP server in Codex/Claude, CLI), not only via brain_guard_service.py."""
    me = sys.modules[__name__]
    if getattr(me, "_guard_runtime_installed", False) or os.environ.get("BRAIN_NO_GUARD") == "1":
        return
    here = Path(__file__).resolve().parent
    if not (here / "brain_guard_runtime.py").exists():
        return
    try:
        if str(here) not in sys.path:
            sys.path.insert(0, str(here))
        sys.modules.setdefault("brain", me)       # the guard and its helpers import the core as 'brain'
        import brain_guard_runtime
        brain_guard_runtime.install(me)
    except Exception as e:
        log("evidence guard failed to load:", e)


def main(argv: list[str]):
    for stream in (sys.stdout, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    _load_guard()
    if not argv:
        EMB.start(background=True)
        auto_backup()
        import_seed_lessons()
        if os.environ.get("BRAIN_DISABLE_INGEST") != "1":
            threading.Thread(target=ingest_loop, daemon=True).start()
        build_server().run()
        return
    cmd, rest = argv[0], argv[1:]

    def opt(name, default=None):
        if name in rest:
            i = rest.index(name)
            return rest[i + 1] if i + 1 < len(rest) else default
        return default

    if cmd == "context":
        proj = opt("--project")
        if not proj:
            cwd = opt("--cwd") or _hook_cwd() or os.getcwd()
            proj = project_from_dir(cwd)
        print(context_briefing(proj))
    elif cmd == "search":
        EMB.start(background=False)
        q = " ".join(x for x in rest if not x.startswith("--") and x != opt("--project"))
        for r in recall(q, opt("--project"), k=int(opt("--k", 10)), all_projects=opt("--project") is None):
            print(f"#{r['id']:<5} {r['similarity']:.2f} [{r['scope']}|{r['type']}] {r['content']}")
    elif cmd == "remember":
        EMB.start(background=False)
        print(json.dumps(remember(" ".join(x for x in rest if not x.startswith("--") and x not in (opt("--project"), opt("--type"))),
                                  opt("--type", "fact"), opt("--project"), source="cli"), ensure_ascii=False))
    elif cmd == "ingest":
        EMB.start(background=False)
        print(json.dumps(ingest(force="--force" in rest), ensure_ascii=False))
    elif cmd == "conv":
        EMB.start(background=False)
        for r in search_conversations(" ".join(x for x in rest if not x.startswith("--")), k=int(opt("--k", 8))):
            print(f"[{r['date']}|{r['agent']}] {r['conversation']}\n  Q: {r['user'][:200]}\n  A: {r['answer'][:300]}\n")
    elif cmd == "think":
        EMB.start(background=False)
        print("ollama ok" if ollama_ok() else "ollama/model not available", llm_model())
        n = int(opt("--n", 1))
        for _ in range(n):
            print("digested" if think_digest_one() else ("reviewed" if think_review_candidate() else "nothing to do"))
    elif cmd == "inbox":
        EMB.start(background=False)
        for r in scan_inbox():
            print(json.dumps(r, ensure_ascii=False))
        print(json.dumps(ingest(), ensure_ascii=False))
    elif cmd == "import":
        EMB.start(background=False)
        for f in rest:
            print(json.dumps(process_inbox_file(Path(f)), ensure_ascii=False))
        print(json.dumps(ingest(), ensure_ascii=False))
    elif cmd == "consolidate":
        print(json.dumps(consolidate(), ensure_ascii=False))
    elif cmd == "stats":
        print(json.dumps(stats(), ensure_ascii=False, indent=2))
    elif cmd == "export":
        export_markdown(rest[0] if rest else str(HOME / "brain-export.md"))
        print("exported")
    elif cmd == "backup":
        print(backup())
    elif cmd == "archive":
        print(json.dumps(archive_old(float(opt("--hours", ARCHIVE_HOURS))), ensure_ascii=False))
    elif cmd == "unarchive":
        print(f"restored {unarchive([int(x) for x in rest if x.isdigit()] or None)} memories")
    elif cmd == "check-backups":
        for f in sorted((HOME / "backups").glob("brain-*.db"), reverse=True):
            print(json.dumps(check_backup(f), ensure_ascii=False))
    elif cmd == "warmup":
        try:
            from mcp.server.fastmcp import FastMCP  # noqa: F401  (checks MCP + pydantic DLLs load)
        except Exception as e:
            print(f"MCP library failed to load: {type(e).__name__}: {e}")
            sys.exit(1)
        db()
        EMB.start(background=False, serve=True)
        print("semantic search ready" if EMB.model else f"keyword-only ({EMB.error})")
    elif cmd == "ui":
        if "--service" in rest:           # the one process that holds the embedding model for every agent
            import socket
            with socket.socket() as so_:
                so_.settimeout(1)
                if so_.connect_ex(("127.0.0.1", int(opt("--port", 8765)))) == 0:
                    print("brain service already running"); return
            EMB.start(background=True, serve=True)
            if os.environ.get("BRAIN_DISABLE_INGEST") != "1":
                threading.Thread(target=ingest_loop, daemon=True).start()
            threading.Thread(target=thinker_loop, daemon=True).start()
            threading.Thread(target=inbox_loop, daemon=True).start()
            threading.Thread(target=backup_loop, daemon=True).start()
        elif "--lite" not in rest:        # --lite: keyword search only, low RAM
            EMB.start(background=True)
        else:
            EMB.error = "lite"; EMB.ready.set()
        import_seed_lessons()
        serve_ui(int(opt("--port", 8765)), open_browser="--no-browser" not in rest)
    elif cmd == "reindex":
        EMB.start(background=True)  # uses the brain service if running
        print(f"re-embedded {reindex()} memories")
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
