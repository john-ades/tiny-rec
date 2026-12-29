"""The event ledger and all serving snapshots share one transactional SQLite store."""

import hashlib
import json
import sqlite3
import zlib
from pathlib import Path


def packed(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def loads(raw):
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return json.loads(zlib.decompress(raw))
    return json.loads(raw)


def digest(obj):
    return hashlib.sha256(packed(obj).encode()).hexdigest()


class Connection(sqlite3.Connection):
    """Allow weak references for connection-local, uncommitted catalog reads."""

    __slots__ = ("__weakref__",)


def connect(path):
    db = sqlite3.connect(path, timeout=30, factory=Connection)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA busy_timeout=30000")
    db.execute("PRAGMA synchronous=NORMAL")
    return db


def initialize(path):
    from .learning import init_learning

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = connect(path)
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
        CREATE TABLE IF NOT EXISTS documents (
          app TEXT, id TEXT, revision INTEGER, fingerprint TEXT, body TEXT,
          vectors BLOB, length INTEGER, PRIMARY KEY(app,id));
        CREATE TABLE IF NOT EXISTS embedding_spaces (
          app TEXT, space TEXT, kind TEXT NOT NULL, width INTEGER NOT NULL,
          PRIMARY KEY(app,space));
        CREATE TABLE IF NOT EXISTS catalogs (app TEXT PRIMARY KEY, generation INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS catalog_changes (
          app TEXT NOT NULL, generation INTEGER NOT NULL, id TEXT NOT NULL,
          PRIMARY KEY(app,generation));
        CREATE TABLE IF NOT EXISTS graph_edges (
          app TEXT NOT NULL, space TEXT NOT NULL, source_id TEXT NOT NULL,
          relation TEXT NOT NULL, target_id TEXT NOT NULL,
          revision INTEGER NOT NULL, fingerprint TEXT NOT NULL,
          weight REAL NOT NULL, reverse_weight REAL NOT NULL,
          alive INTEGER NOT NULL, origin TEXT NOT NULL DEFAULT 'edge', deleted_at REAL,
          PRIMARY KEY(app,space,source_id,relation,target_id));
        CREATE INDEX IF NOT EXISTS idx_graph_edges_app_space
          ON graph_edges(app,space) WHERE alive=1;
        CREATE INDEX IF NOT EXISTS idx_graph_edges_src
          ON graph_edges(app,source_id,target_id,space);
        CREATE INDEX IF NOT EXISTS idx_graph_edges_dst
          ON graph_edges(app,target_id,space);
        CREATE TABLE IF NOT EXISTS graph_changes (
          app TEXT NOT NULL, generation INTEGER NOT NULL, space TEXT NOT NULL,
          source_id TEXT NOT NULL, relation TEXT NOT NULL, target_id TEXT NOT NULL,
          PRIMARY KEY(app,generation,space,source_id,relation,target_id));
        CREATE TABLE IF NOT EXISTS policies (
          app TEXT, surface TEXT, revision INTEGER, body TEXT NOT NULL,
          PRIMARY KEY(app,surface,revision));
        CREATE TABLE IF NOT EXISTS dense_defaults (
          app TEXT, surface TEXT, PRIMARY KEY(app,surface));
        CREATE TABLE IF NOT EXISTS adaptive_state (
          app TEXT, surface TEXT, policy_revision INTEGER,
          frozen INTEGER DEFAULT 0, last_fit REAL, last_count INTEGER DEFAULT 0,
          lease TEXT, expires REAL, report TEXT DEFAULT '{}',
          PRIMARY KEY(app,surface,policy_revision));
        CREATE TABLE IF NOT EXISTS adaptive_trials (
          app TEXT, surface TEXT, policy_revision INTEGER, version INTEGER,
          parent INTEGER, logistic INTEGER, started REAL, ends REAL, horizon REAL,
          status TEXT, result TEXT DEFAULT '{}',
          PRIMARY KEY(app,surface,policy_revision,version));
        CREATE UNIQUE INDEX IF NOT EXISTS one_adaptive_trial
          ON adaptive_trials(app,surface,policy_revision) WHERE status='running';
        CREATE TABLE IF NOT EXISTS adaptive_actors (
          app TEXT, surface TEXT, policy_revision INTEGER, version INTEGER,
          actor TEXT, enrolled REAL, treatment INTEGER,
          PRIMARY KEY(app,surface,policy_revision,version,actor));
        CREATE TABLE IF NOT EXISTS personal_readers (
          app TEXT, surface TEXT, policy_revision INTEGER, version INTEGER,
          actor TEXT, PRIMARY KEY(app,surface,policy_revision,version,actor));
        CREATE TABLE IF NOT EXISTS profiles (
          app TEXT, actor TEXT, revision INTEGER, PRIMARY KEY(app,actor));
        CREATE TABLE IF NOT EXISTS erasures (
          app TEXT PRIMARY KEY, generation INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS decisions (
          app TEXT, request_id TEXT, actor TEXT, surface TEXT, policy_revision INTEGER,
          created REAL, fingerprint TEXT, response TEXT, audit TEXT, vw_version INTEGER,
          PRIMARY KEY(app,request_id));
        CREATE INDEX IF NOT EXISTS decisions_scope ON decisions(app,surface,policy_revision,created);
        CREATE INDEX IF NOT EXISTS decisions_actor ON decisions(app,actor,surface);
        CREATE TABLE IF NOT EXISTS feed_inventories (
          id TEXT PRIMARY KEY, app TEXT NOT NULL, payload BLOB NOT NULL);
        CREATE TABLE IF NOT EXISTS published (
          app TEXT, id TEXT, created REAL, PRIMARY KEY(app,id));
        CREATE TABLE IF NOT EXISTS experiment_coverage (
          app TEXT,surface TEXT,revision INTEGER,start REAL,end REAL, CHECK(end>=start),
          PRIMARY KEY(app,surface,revision,start,end));
        CREATE TABLE IF NOT EXISTS delivery_counts (
          app TEXT,surface TEXT,policy_revision INTEGER,hour INTEGER,status TEXT,code TEXT,n INTEGER,
          PRIMARY KEY(app,surface,policy_revision,hour,status,code));
        CREATE TABLE IF NOT EXISTS impressions (
          token TEXT PRIMARY KEY, app TEXT, request_id TEXT, actor TEXT, surface TEXT,
          policy_revision INTEGER, document_id TEXT, context TEXT, doc_length INTEGER);
        CREATE INDEX IF NOT EXISTS imp_request ON impressions(app,request_id);
        CREATE TABLE IF NOT EXISTS events (
          app TEXT, actor TEXT, surface TEXT, policy_revision INTEGER, event_id TEXT,
          document_id TEXT, occurred REAL, received REAL, body TEXT, decision_context TEXT,
          doc_length INTEGER, effective INTEGER, fingerprint TEXT, token TEXT,
          PRIMARY KEY(app,event_id));
        CREATE INDEX IF NOT EXISTS events_token ON events(app,token,occurred);
        CREATE INDEX IF NOT EXISTS events_scope ON events(app,surface,policy_revision,occurred);
        CREATE INDEX IF NOT EXISTS events_actor ON events(app,actor,surface,policy_revision,document_id,occurred);
        CREATE TABLE IF NOT EXISTS states (
          app TEXT, actor TEXT, document_id TEXT, key TEXT, revision INTEGER,
          value INTEGER, weight REAL, hide INTEGER, PRIMARY KEY(app,actor,document_id,key));
        CREATE TABLE IF NOT EXISTS occurrences (
          app TEXT, action TEXT, id TEXT, actor TEXT, document_id TEXT, revision INTEGER,
          status TEXT, weight REAL, PRIMARY KEY(app,action,id));
        CREATE INDEX IF NOT EXISTS occurrences_actor ON occurrences(app,actor);
        CREATE TABLE IF NOT EXISTS evidence (
          app TEXT, actor TEXT, surface TEXT, document_id TEXT, action TEXT, origin REAL,
          peak REAL, weight REAL, visit_id TEXT, policy_revision INTEGER,
          PRIMARY KEY(app,actor,surface,document_id,action));
        CREATE TABLE IF NOT EXISTS coverage (
          app TEXT, surface TEXT, start REAL, end REAL, CHECK(end>=start),
          PRIMARY KEY(app,surface,start,end));
        CREATE TABLE IF NOT EXISTS vw_versions (
          app TEXT, surface TEXT, policy_revision INTEGER, version INTEGER, model BLOB,
          diagnostics TEXT, created REAL, PRIMARY KEY(app,surface,policy_revision,version));
        CREATE TABLE IF NOT EXISTS vw_active (
          app TEXT, surface TEXT, policy_revision INTEGER, version INTEGER,
          PRIMARY KEY(app,surface,policy_revision));
        """)
        db.execute("BEGIN IMMEDIATE")
        if not any(
            row[1] == "vector_layout"
            for row in db.execute("PRAGMA table_info(documents)")
        ):
            db.execute("ALTER TABLE documents ADD COLUMN vector_layout TEXT")
        if not any(
            row[1] == "deleted_at"
            for row in db.execute("PRAGMA table_info(graph_edges)")
        ):
            # Older catalogs recorded no deletion time. Mark those tombstones
            # as eligible for the next cleanup without changing live rows.
            db.execute("ALTER TABLE graph_edges ADD COLUMN deleted_at REAL")
            db.execute(
                "UPDATE graph_edges SET deleted_at=0.0 WHERE alive=0 AND deleted_at IS NULL"
            )
        db.execute(
            """CREATE INDEX IF NOT EXISTS idx_graph_edges_tombstones
               ON graph_edges(app,deleted_at) WHERE alive=0"""
        )
        init_learning(db)
        db.commit()
    finally:
        db.close()
