"""Compare graph propagation to a small, independent scalar implementation."""

from collections import defaultdict

import numpy as np
import pytest

from tiny_rec.graph_walk import NO_VIA, walk


class Graph:
    """Mapping-based fixture with incompatible vertex orders for the same graph."""

    def __init__(self, links, *, signed=False):
        names = sorted(set(links).union(*(row.keys() for row in links.values())))
        if signed:
            # Mixed base and delta codes, with lexical order deliberately scrambled.
            names = names[::-1]
        self.codes = {
            key: (~(i // 2) if signed and i % 2 else i) for i, key in enumerate(names)
        }
        self.names = {code: key for key, code in self.codes.items()}
        self.links = {
            self.codes[src]: [(self.codes[dst], w) for dst, w in targets.items()]
            for src, targets in links.items()
        }
        self.incoming = defaultdict(float)
        for row in self.links.values():
            for code, weight in row:
                self.incoming[code] += weight
        self.expanded = set()

    def vertex(self, name):
        return self.codes.get(name)

    def identifier(self, code):
        return self.names[code]

    def out_degree(self, codes):
        return np.array(
            [sum(w for _, w in self.links.get(i, ())) for i in codes], np.float32
        )

    def in_degree(self, codes):
        return np.array([self.incoming[i] for i in codes], np.float32)

    def out_count(self, codes):
        return np.array([len(self.links.get(i, ())) for i in codes], np.int32)

    def expand(self, codes):
        self.expanded.update(self.names[i] for i in codes)
        rows = [
            (i, dst, w) for i, src in enumerate(codes) for dst, w in self.links[src]
        ]
        parents, targets, weights = zip(*rows, strict=True)
        return (
            np.array(parents, np.int32),
            np.array(targets, np.int32),
            np.array(weights, np.float16),
        )


def _result(graph, refs, positive=True):
    codes, score, via = walk(graph, refs, positive=positive)
    assert codes.dtype == np.int32 and score.dtype == np.float64
    assert (codes[:-1] < codes[1:]).all()
    if positive:
        assert via is not None and via.dtype == np.int32 and len(via) == len(codes)
    else:
        assert via is None
    scores = dict(zip(map(graph.identifier, codes), score, strict=True))
    attribution = (
        {
            graph.identifier(i): graph.identifier(j)
            for i, j in zip(codes, via, strict=True)
            if j != NO_VIA
        }
        if via is not None
        else {}
    )
    return scores, attribution


def _reference(links, refs, positive):
    seeds = defaultdict(float)
    for (_, name), weight in refs:
        if (weight > 0) == positive:
            seeds[name] += abs(weight)
    residual = {name: w / sum(seeds.values()) for name, w in seeds.items()}
    incoming = defaultdict(float)
    for row in links.values():
        for name, weight in row.items():
            incoming[name] += weight
    reserve = defaultdict(float)
    direct, bridges = {}, {}
    for hop in range(6):
        next_mass = defaultdict(float)
        incoming_bridges = bridges.copy()
        for name, mass in residual.items():
            if hop:
                reserve[name] += 0.3 * mass
            neighbors = links.get(name, {})
            degree = sum(neighbors.values())
            if degree == 0 or mass / degree < 0.00015:
                continue
            tag = name if hop < 2 else incoming_bridges.get(name, (0, None))[1]
            for target, weight in neighbors.items():
                delivery = 0.7 * mass / degree * weight
                next_mass[target] += delivery
                if (
                    positive
                    and tag
                    and tag != target
                    and (hop == 0 or tag not in seeds)
                ):
                    dest = direct if hop == 0 else bridges
                    dest[target] = min(dest.get(target, (0, "")), (-delivery, tag))
        residual = next_mass
    for name, mass in residual.items():
        reserve[name] += 0.3 * mass
    return (
        {key: value / incoming[key] ** 0.35 for key, value in reserve.items()},
        {key: tag for key, (_, tag) in (direct | bridges).items()},
    )


@pytest.mark.parametrize("positive", [True, False])
def test_weighted_cycles_match_reference_after_renumbering(positive):
    rng = np.random.default_rng(80)
    names = [f"item:{i}" for i in range(100)]
    links = {
        name: {
            target: int(rng.integers(1, 41)) / 2
            for target in rng.choice(names, 5, replace=False)
            if target != name
        }
        for name in names
    }
    refs = [
        (("vertex", names[i % 8]), (2 if i % 2 else -3) * (1 + i)) for i in range(10)
    ]
    expected = _reference(links, refs, positive)
    result = _result(Graph(links), refs, positive)
    assert result[0] == pytest.approx(expected[0], rel=1e-12, abs=1e-15)
    assert result[1] == expected[1]
    assert result == _result(Graph(links, signed=True), refs, positive)


def test_no_hop_zero_absorption_and_tail_flush():
    graph = Graph({str(i): {str(i + 1): 1} for i in range(7)})
    values, via = _result(graph, [(("vertex", "0"), 1)])
    assert values == pytest.approx({str(i): 0.3 * 0.7**i for i in range(1, 7)})
    assert via == {"1": "0", **{str(i): "1" for i in range(2, 7)}}
    for refs in ([], [(("vertex", "0"), -1)], [(("vertex", "missing"), 1)]):
        assert _result(graph, refs) == ({}, {})


def test_convergence_precedes_degree_test_and_halted_hub_absorbs():
    # Each delivery is too small to cross the 4,000-degree bridge alone.
    graph = Graph(
        {
            "a": {"bridge": 1},
            "z": {"bridge": 1},
            "bridge": {f"hub:{i}": 100 for i in range(40)},
            "hub:0": {f"leaf:{i}": 1 for i in range(500)},
        }
    )
    values, via = _result(graph, [(("vertex", "a"), 1), (("vertex", "z"), 1)])
    assert graph.expanded == {"a", "z", "bridge"}
    assert values["hub:0"] == pytest.approx(0.3 * 0.7**2 / 40 / 100**0.35)
    assert via["bridge"] == "a" and via["hub:0"] == "bridge"
    assert len(values) == 41


@pytest.mark.parametrize("signed", [False, True])
def test_bridge_ties_and_direct_fallback(signed):
    graph = Graph(
        {
            "start": {"a": 1, "z": 1, "goal": 10, "seed": 1},
            "a": {"goal": 1},
            "z": {"goal": 1},
            "seed": {"side": 1},
            "goal": {"deep": 1},
        },
        signed=signed,
    )
    _, via = _result(graph, [(("vertex", "start"), 1), (("vertex", "seed"), 1)])
    assert via["goal"] == "a"  # A bridge beats a stronger direct attribution.
    assert via["side"] == "seed"  # Another seed cannot count as a bridge.
    assert via["deep"] == "goal"


def test_ephemeral_anchors_and_seeds_share_channel_mass():
    graph = Graph({"a": {"b": 1}, "b": {"c": 1}, "zero": {}}, signed=True)
    # No graph in-degree at zero, so its ephemeral contribution is unscaled.
    ephemeral = ({"zero": 1, "b": 3, "missing": 1}, 3)
    scores, via = _result(graph, [ephemeral])
    assert scores == pytest.approx({"zero": 0.0525, "b": 0.1575, "c": 0.11025})
    assert via == {"c": "b"}
    scores, via = _result(graph, [ephemeral, (("vertex", "a"), 1)])
    assert scores["b"] == pytest.approx(0.21 * (0.25 + 0.75**2))
    assert via == {"b": "a", "c": "b"}


def test_budget_skips_oversized_hubs_and_spends_remainder(monkeypatch):
    from tiny_rec import graph_walk

    monkeypatch.setattr(graph_walk, "MAX_WALK_EDGES", 8)
    # Three first-hop edges leave five slots. The highest mass per slot
    # expands first, then a smaller neighborhood fills the two remaining slots.
    links = {
        "seed": {"first": 9, "skip": 6, "last": 1},
        "first": {"a": 1, "b": 1, "c": 1},
        "skip": {"d": 1, "e": 1, "f": 1},
        "last": {"x": 1, "y": 1},
        "a": {"out_of_budget": 1},
    }
    for signed in (False, True):
        graph = Graph(links, signed=signed)
        values, via = _result(graph, [(("vertex", "seed"), 1)])
        assert graph.expanded == {"seed", "first", "last"}
        assert values["skip"] == pytest.approx(0.3 * 0.7 * 6 / 16 / 6**0.35)
        assert via["skip"] == "seed"
        assert not {"d", "e", "f", "out_of_budget"}.intersection(values)


def test_budget_halt_does_not_discard_ephemeral_anchor(monkeypatch):
    from tiny_rec import graph_walk

    monkeypatch.setattr(graph_walk, "MAX_WALK_EDGES", 1)
    graph = Graph({"large": {"a": 1, "b": 1}, "small": {"c": 1}})
    scores, via = _result(graph, [(("vertex", "large"), 1), ({"small": 1}, 1)])
    assert graph.expanded == {"small"}
    assert scores == pytest.approx({"small": 0.3 * 0.7 / 2, "c": 0.3 * 0.7**2 / 2})
    assert via == {"c": "small"}
