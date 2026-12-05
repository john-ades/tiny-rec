"""Content retrieval and full-slate VW selection. Inputs are already access-filtered."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from vowpalwabbit import Workspace

GRANITE = "ibm-granite/granite-embedding-97m-multilingual-r2"
REVISION = "d0638e6c9b1f30388df3fd3187951b547c422883"
PRIOR_VERSION = "ccb-content-prior-v1"
MAX_CANDIDATES = 64
VW_ARGS = "--ccb_explore_adf --epsilon 0.15 --quiet --random_seed 17 -b 16 -q sm"
_workspace_lock = threading.RLock()


class GraniteEncoder:
    dimensions = 384
    space_id = f"{GRANITE}@{REVISION}/cls-l2-512"

    def __init__(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        from tokenizers import Tokenizer

        def artifact(name):
            # A pinned local model must remain usable with no network.
            try:
                return hf_hub_download(
                    GRANITE, name, revision=REVISION, local_files_only=True
                )
            except LocalEntryNotFoundError:
                return hf_hub_download(GRANITE, name, revision=REVISION)

        self.tokenizer = Tokenizer.from_file(artifact("tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            artifact("onnx/model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts) -> np.ndarray:
        result = []
        for start in range(0, len(texts), 8):
            batch = self.tokenizer.encode_batch(texts[start : start + 8])
            feed = {
                "input_ids": np.asarray([x.ids for x in batch], dtype=np.int64),
                "attention_mask": np.asarray(
                    [x.attention_mask for x in batch], dtype=np.int64
                ),
            }
            hidden = self.session.run(["last_hidden_state"], feed)[0]
            cls = hidden[:, 0, :]
            result.append(cls / np.linalg.norm(cls, axis=1, keepdims=True))
        return (
            np.concatenate(result) if result else np.empty((0, 384), dtype=np.float32)
        )


def _stable_seed(value):
    return int.from_bytes(hashlib.sha256(str(value).encode()).digest()[:8], "little")


def _feature(name, value):
    data = json.dumps([name, value], ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.blake2s(data, digest_size=8).hexdigest()


def _unit_rows(values):
    rows = np.asarray(values, dtype=np.float32)
    if rows.ndim != 2 or rows.shape[0] == 0:
        raise ValueError("Expected at least one vector per document")
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Vectors must be finite and nonzero")
    return rows / norms


def _context_score(metadata, context, matches):
    score = 0.0
    for key, rule in matches.items():
        label = context.get(key)
        tags = metadata.get(rule["document_field"])
        if isinstance(label, str) and (
            label == tags or isinstance(tags, list) and label in tags
        ):
            score += rule["boost"]
    return score


def _metadata_features(metadata):
    # Short categorical attributes only. Free text, IDs and arrays of vectors are
    # inappropriate shared-policy features; full text is carried by Granite.
    result = []
    for key in sorted(metadata):
        value = metadata[key]
        for tag in value if isinstance(value, list) else [value]:
            if isinstance(tag, str) and len(tag) <= 64:
                result.append(_feature(key, tag))
    return sorted(set(result))[:24]


def _diverse(indices, centers, count, rng):
    """Farthest-first coverage within a bounded uniform sample of the eligible tail."""
    if not count or len(indices) == 0:
        return []
    indices = rng.permutation(indices)[: max(count * 4, count)]
    sample = centers[indices]
    similarity = np.full(len(indices), -np.inf, dtype=np.float32)
    used = np.zeros(len(indices), dtype=bool)
    selected = []
    best = 0
    for _ in range(min(count, len(indices))):
        selected.append(int(indices[best]))
        used[best] = True
        similarity = np.maximum(similarity, sample @ sample[best])
        best = int(np.argmin(np.where(used, np.inf, similarity)))
    return selected


def _pool(documents, interests, seeds, context, matches, limit, rng):
    documents = sorted(documents, key=lambda d: d["id"])
    if not documents:
        return []
    parts = [_unit_rows(d["vectors"]) for d in documents]
    centers = np.stack([v.mean(axis=0) for v in parts])
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
    seed_ids = set(seeds)
    # Averaging antipodal facets can erase a direction entirely. Treat such a
    # profile component as missing evidence and keep the document facets intact.
    references = [(v, w) for v, w in interests if w and np.linalg.norm(v) > 1e-12]
    for d, center, vectors in zip(documents, centers, parts):
        if d["id"] in seed_ids:
            direction = center if np.linalg.norm(center) > 1e-12 else vectors[0]
            references.append((direction, 1.0))

    scores = np.zeros(len(documents))
    if references:
        directions = _unit_rows([v for v, _ in references])
        weights = np.asarray([w for _, w in references])
        # Max over a document's parts, separately for every signed interest.
        starts = np.cumsum([0] + [len(v) for v in parts[:-1]])
        sims = np.maximum.reduceat(np.concatenate(parts) @ directions.T, starts, axis=0)
        evidence = np.maximum(sims, 0) * weights
        pos = weights > 0
        neg = weights < 0
        if np.any(pos):
            scores += 0.6 * evidence[:, pos].max(axis=1)
            scores += 0.4 * evidence[:, pos].sum(axis=1) / max(1, weights[pos].sum())
        if np.any(neg):
            scores += evidence[:, neg].min(axis=1)
    scores += [_context_score(d["metadata"], context, matches) for d in documents]
    budget = min(len(documents), max(MAX_CANDIDATES, limit))
    order = rng.permutation(len(documents))
    if np.ptp(scores) < 1e-9:
        pool = _diverse(order, centers, budget, rng)
        # A varied slate is useful even when every relevance score is identical.
        scores[pool] += np.linspace(0.18, 0.0, len(pool))
    else:
        order = order[np.argsort(-scores[order], kind="stable")]
        if len(order) > budget:
            top = max(1, int(budget * 0.75))
            pool = list(order[:top]) + _diverse(order[top:], centers, budget - top, rng)
        else:
            pool = list(order)
    return [
        {
            "document_id": documents[i]["id"],
            "document_revision": documents[i]["revision"],
            "prior": float(scores[i]),
            "features": _metadata_features(documents[i]["metadata"]),
        }
        for i in pool
    ]


def _feature_lines(candidates, shared):
    lines = ["ccb shared |s " + " ".join(shared)]
    for candidate in candidates:
        lines.append(
            f"ccb action |a prior:{candidate['prior']:.8g} |m "
            + " ".join(candidate["features"])
        )
    return lines


@lru_cache(maxsize=1)
def _bootstrap_bytes():
    """Train an action-utility prior from generated feature values, independent of users."""
    ws = Workspace(VW_ARGS)
    rng = np.random.default_rng(701)
    try:
        for _ in range(180):
            scores = rng.uniform(-1, 2, size=6)
            candidates = [{"prior": float(v), "features": []} for v in scores]
            lines = _feature_lines(candidates, [])
            for pos, action in enumerate(rng.permutation(len(scores))[:4]):
                cost = (2 - scores[action]) / 3
                lines.append(
                    f"ccb slot {action}:{cost:.8g}:{1 / (len(scores) - pos):.8g} |"
                )
            ws.learn("\n".join(lines))
        return _save(ws)
    finally:
        ws.finish()


def _save(workspace):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "policy.vw")
        workspace.save(str(path))
        return path.read_bytes()


def _load(model):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "policy.vw")
        path.write_bytes(model if model is not None else _bootstrap_bytes())
        return Workspace(arg_list=["--quiet", "-i", str(path)])


@lru_cache(maxsize=4)
def _serving_workspace(model):
    return _load(model)


def rank(documents, interests, seeds, context, matches, limit, seed, model=None):
    """Return VW's sampled ordering and its exact decision-time training record."""
    request_seed = _stable_seed(seed)
    pool = _pool(
        documents,
        interests,
        seeds,
        context,
        matches,
        limit,
        np.random.default_rng(request_seed),
    )
    shared = sorted(
        _feature(k, v)
        for k, v in context.items()
        if k in matches and isinstance(v, str)
    )
    audit = {
        "model_version": hashlib.sha256(model).hexdigest() if model else PRIOR_VERSION,
        "seed": str(request_seed),
        "candidates": pool,
        "shared": shared,
        "slots": [],
    }
    items = []
    if not pool or limit <= 0:
        return items, audit
    lines = _feature_lines(pool, shared)
    for slot in range(min(limit, len(pool))):
        lines.append(f"ccb slot 'seed={request_seed}-{slot} |")
    with _workspace_lock:
        draws = _serving_workspace(model).predict("\n".join(lines))
    for distribution in draws:
        action, probability = distribution[0]
        chosen = pool[action]
        items.append(
            {
                "document_id": chosen["document_id"],
                "document_revision": chosen["document_revision"],
            }
        )
        audit["slots"].append(
            {
                "document_id": chosen["document_id"],
                "action_index": int(action),
                "probability": float(probability),
            }
        )
    return items, audit


def _train_record(ws, record):
    audit = record["audit"]
    lines = _feature_lines(audit["candidates"], audit["shared"])
    for choice, reward in zip(audit["slots"], record["rewards"], strict=True):
        action = choice["action_index"]
        if reward is None:
            # Preserve the actual prefix for later slot updates. Constraining an
            # unlabeled slot to its recorded action supplies no reward.
            lines.append(f"ccb slot {action} |")
        else:
            cost = (1.0 - reward) / 2
            lines.append(f"ccb slot {action}:{cost:.8g}:{choice['probability']:.10g} |")
    ws.learn("\n".join(lines))


def _logged_slate_weight(ws, record):
    audit = record["audit"]
    prefix = _feature_lines(audit["candidates"], audit["shared"])
    log_weight = 0.0
    for pos, choice in enumerate(audit["slots"]):
        # Estimate the target's probability conditional on each logged prefix.
        last = f"ccb slot 'seed=eval-{pos} |"
        conditional = dict(ws.predict("\n".join([*prefix, last]))[-1])
        action = choice["action_index"]
        log_weight += math.log(conditional[action]) - math.log(choice["probability"])
        prefix.append(f"ccb slot {action} |")
    return log_weight


def validated_vw_update(records, model=None, seed=42, *, evaluation_after=None):
    """Fit a separate CCB workspace; only release a statistically supported improvement.

    Evaluation uses complete slates and self-normalized full-slate importance
    weights. The result concerns this logged candidate generator and population.
    """
    rows = sorted(records, key=lambda x: x["decided_at"])
    report = {
        "method": "held-out full-slate SNIPS, paired actor bootstrap",
        "rows": len(rows),
    }
    for row in rows:
        slots = row["audit"]["slots"]
        if len(slots) != len(row["rewards"]) or any(
            r is not None and (not np.isfinite(r) or abs(r) > 1) for r in row["rewards"]
        ):
            raise ValueError(
                "Expected one observed signed reward or null per displayed slot"
            )
    if len(rows) < 40:
        return None, dict(report, status="insufficient_data")
    boundary = rows[int(len(rows) * 0.70)]["decided_at"]
    if evaluation_after is not None:
        boundary = max(boundary, math.nextafter(evaluation_after, math.inf))
    train = [
        r
        for r in rows
        if r["decided_at"] < boundary
        and r["matured_at"] < boundary
        and any(v is not None for v in r["rewards"])
    ]
    test = [
        r
        for r in rows
        if r["decided_at"] >= boundary
        and r["rewards"]
        and all(v is not None for v in r["rewards"])
    ]
    report.update(train=len(train), test=len(test))
    actors = sorted({r["actor"] for r in test})
    if len(train) < 20 or len(actors) < 10:
        return None, dict(report, status="insufficient_data")
    # Rebuild from the published prior on each corrected ledger. An old example
    # can never be applied twice to the incumbent’s learned state.
    challenger = _load(None)
    incumbent = _load(model)
    try:
        # Limit the contribution of a single actor to the batch model.
        counts = {}
        retained = []
        for r in reversed(train):
            n = counts.get(r["actor"], 0)
            if n < 20:
                retained.append(r)
                counts[r["actor"]] = n + 1
        if len(counts) < 10:
            return None, dict(report, status="insufficient_data")
        for r in reversed(retained):
            _train_record(challenger, r)
        report["trained_slates"] = len(retained)
        weights = np.array(
            [
                [_logged_slate_weight(ws, r) for ws in (incumbent, challenger)]
                for r in test
            ]
        )
        weights = np.exp(weights - weights.max(axis=0))
        rewards = np.asarray([np.mean(r["rewards"]) for r in test])
        actor_index = {name: i for i, name in enumerate(actors)}
        groups = np.array([actor_index[r["actor"]] for r in test])
        totals = np.zeros((len(actors), 2))
        returns = np.zeros_like(totals)
        np.add.at(totals, groups, weights)
        np.add.at(returns, groups, weights * rewards[:, None])
        ess = totals.sum(axis=0) ** 2 / (totals**2).sum(axis=0)
        values = returns.sum(axis=0) / totals.sum(axis=0)
        report.update(
            effective_actors=ess.tolist(),
            incumbent=float(values[0]),
            candidate=float(values[1]),
        )
        if ess.min() < 8:
            return None, dict(report, status="insufficient_support")
        rng = np.random.default_rng(seed)
        gains = []
        for _ in range(500):
            sample = rng.integers(0, len(actors), size=len(actors))
            den = totals[sample].sum(axis=0)
            if den.min() > 0:
                gain = returns[sample].sum(axis=0) / den
                gains.append(gain[1] - gain[0])
        if not gains:
            return None, dict(report, status="insufficient_support")
        low, high = np.quantile(gains, [0.025, 0.975]).tolist()
        report.update(gain_ci=[low, high])
        if low <= 0.001:
            return None, dict(report, status="keep_incumbent")
        return _save(challenger), dict(report, status="promoted")
    finally:
        challenger.finish()
        incumbent.finish()
