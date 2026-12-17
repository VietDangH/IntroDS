"""Recommendation code. No surveys or assessment labels are read here."""

from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from research_roadmap.selection import normalize_nonnegative
from literature_map.search import Settings, _Search

PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text())
K = PROTOCOL["primary"]
MAX = max(PROTOCOL["k"])
SETTINGS = Settings(**PROTOCOL["search"], display=K)


def greedy(ids, modular, k, coverage=None, coefficient=0.0, facility=None, demand=None):
    """Exact marginals of a nonnegative modular plus coverage objective."""
    n = len(ids)
    order = np.argsort(ids, kind="stable")
    covered = np.zeros(coverage.shape[1]) if coverage is not None else None
    served = np.zeros(n)
    chosen = []
    for _ in range(min(k, n)):
        scores = modular.copy()
        if coverage is not None:
            scores += coefficient * np.minimum(coverage, 1 - covered).sum(axis=1)
        if facility is not None:
            scores += PROTOCOL["facility_multiplier"] * (
                demand @ np.maximum(0.0, facility - served[:, None])
            )
        i = int(order[np.argmax(scores[order])])
        chosen.append(i)
        order = order[order != i]
        if coverage is not None:
            covered = np.minimum(1, covered + coverage[i])
        if facility is not None:
            served = np.maximum(served, facility[:, i])
    return chosen


def memberships(pool, groups):
    # A bridge can add at most one unit of fresh coverage in any one step.
    c = np.zeros((len(pool), len(groups)))
    for j, g in enumerate(groups):
        denominator = max(g.scores[i] for i in g.members)
        c[:, j] = [g.scores[i] / denominator if i in g.members else 0 for i in pool]
    return c / np.maximum(1, (c > 0).sum(axis=1, keepdims=True))


def variants(state, pool, graph, groups=None):
    n = len(pool)
    names = ["Light", "FacilityR"] if groups is None else ["NoGraph", "Combined"]
    if not n:
        return {m: [] for m in names}, dict.fromkeys(names, 0.0)
    ids = state.keys(pool)
    r = normalize_nonnegative(state.rrf[pool])
    picks = {}
    times = {}
    for name in names:
        t = perf_counter()
        modular = r if name in ("NoGraph", "FacilityR") else r + PROTOCOL["graph_bonus"] * graph
        if name == "FacilityR":
            x = state.db.matrix[pool].astype(float)
            sim = np.clip(x @ x.T, 0, 1)
            order = greedy(ids, modular, MAX, facility=sim, demand=r / max(1e-12, r.sum()))
        elif name == "Light":
            order = greedy(ids, modular, MAX)
        else:
            order = greedy(ids, modular, MAX, memberships(pool, groups), PROTOCOL["coverage_bonus"])
        picks[name] = [pool[j] for j in order]
        times[name] = perf_counter() - t
    return picks, times


class Always(_Search):
    """The only intervention is whether future turns remain available."""

    def test(self, g, groups, unseen, a):
        turn = super().test(g, groups, unseen, a)
        g.closed = False
        return turn


def active(state):
    keep = set(state.builds[-1]["retained"])
    return [g for g in state.registry.values() if g.number in keep]


def sizes(state, groups, ks):
    old = state.cfg
    try:
        out = {}
        for k in ks:
            state.cfg = replace(old, display=k)
            out[k] = state.select(groups)[0]
        return out
    finally:
        state.cfg = old


def from_order(shared, cls=_Search):
    """Start with a fresh registry and reuse the exact topic-order arrays."""

    class Cached(cls):
        def continue_order(self, eligible):
            for key in ("order", "rank", "valid", "lex", "cos", "rrf", "eligible"):
                setattr(self, key, getattr(shared, key))

    return Cached(shared.db, shared.q, shared.cfg, None)


def ordinary(state, legacy):
    pool = state.order[: state.cfg.budget]
    picks, graph, times = legacy.run(pool, state.cos, state.rrf, MAX)
    extra, elapsed = variants(state, pool, graph)
    picks.update(extra)
    times.update(elapsed)
    return pool, picks, graph, times


def fixed(state, pool, graph):
    t = perf_counter()
    tmp = from_order(state)
    tmp.inspect(pool, "initial")
    groups = tmp.build()
    fixed_time = perf_counter() - t
    picks, elapsed = variants(state, pool, graph, groups)
    return tmp, groups, picks, dict(build=fixed_time, **elapsed)


def pool_diagnostic(state, groups):
    directed = [t for t in state.history if "gain" in t]
    return dict(
        groups=len(groups),
        probes=len(directed),
        positive=sum(t["gain"] > 0 for t in directed),
        duplicates=sum(len(t["overlap"]) for t in directed),
        scans=1 + len(directed),
        charged=len(state.pool) + sum(len(t["overlap"]) for t in directed),
        suppressed=sum(len(b["conflicts"]) for b in state.builds),
    )


def predict(db, legacy, query, final=None):
    """Single topic. With final=None, only run the eight predeclared old options."""
    t = perf_counter()
    state = _Search(db, query, SETTINGS, None)
    times = {"retrieval": perf_counter() - t}
    pool, old, graph, times["ordinary"] = ordinary(state, legacy)
    sizes_wanted = PROTOCOL["k"] if final else [K]
    outputs = {k: {m: v[:k] for m, v in old.items()} for k in sizes_wanted}
    screens = {"eligible": db.n, "screen": len(state.order), "ordinary": state.keys(pool)}
    if final:
        fx, fg, fp, times["fixed"] = fixed(state, pool, graph)
        t = perf_counter()
        fs = sizes(fx, fg, sizes_wanted)
        times["fixed_display"] = perf_counter() - t
        t = perf_counter()
        actual = state.run()
        times["paired"] = perf_counter() - t
        pg = active(state)
        ps = sizes(state, pg, sizes_wanted)
        assert list(actual["papers"]) == state.keys(ps[K])
        pp = sorted(state.pool, key=state.rank.get)
        screens.update(paired=state.keys(pp), fixed_groups=len(fg), **pool_diagnostic(state, pg))
        screens["turns"] = [
            {
                k: v
                for k, v in tr.items()
                if k in ("cost", "direction", "gain", "closed", "ordinary", "directed")
            }
            for tr in state.history
        ]
        # Same IDs imply identical graph seeds and features.
        if pp == pool:
            po, ig = old, graph
            times["paired_features"] = dict(times["ordinary"], reused=True)
        else:
            po, ig, tm = legacy.run(pp, state.cos, state.rrf, MAX)
            more, elapsed = variants(state, pp, ig)
            po.update(more)
            times["paired_features"] = dict(tm, **elapsed, reused=False)
        pv, times["combined"] = variants(state, pp, ig, pg)

        t = perf_counter()
        if any(h.get("closed") for h in state.history[:-1]):
            alt = from_order(state, Always)
            alt.run()
            alt_sizes = sizes(alt, active(alt), sizes_wanted)
            screens["alternative"] = alt.keys(sorted(alt.pool, key=alt.rank.get))
        else:
            alt_sizes = ps
            screens["alternative"] = screens["paired"]
        times["always_incremental"] = perf_counter() - t

        t = perf_counter()
        noscreen = _Search(db, query, replace(SETTINGS, floor=-1.0), None)
        times["ungated"] = perf_counter() - t
        up, uo, ug, times["ungated_features"] = ordinary(noscreen, legacy)
        _, _, uf, times["ungated_fixed"] = fixed(noscreen, up, ug)
        screens["open"] = state.keys(up)

        def top(scores, mask):
            idx = np.flatnonzero(mask)
            return idx[np.argsort(-scores[idx], kind="stable")[:MAX]].tolist()

        bm = top(state.lex, state.lex > 0)
        dense = top(state.cos, state.valid)
        for k, d in outputs.items():
            d.update(
                OldFinal=old[final][:k],
                Current=ps[k],
                Combined=pv["Combined"][:k],
                FixedCurrent=fs[k],
                FixedCombined=fp["Combined"][:k],
                NoCoverage=po["Light"][:k],
                NoGraph=pv["NoGraph"][:k],
                PairedE1=pp[:k],
                AlwaysOpen=alt_sizes[k],
                PairedOld=po[final][:k],
                BM25=bm[:k],
                Dense=dense[:k],
                Hybrid=up[:k],
            )
            if k == K:
                d.update(OpenOld=uo[final][:k], OpenCombined=uf["Combined"][:k])
    for k, d in outputs.items():
        for m, x in d.items():
            assert len(x) == len(set(x)) <= k and all(0 <= i < db.n for i in x)
            if m not in ("BM25", "Dense", "Hybrid", "OpenOld", "OpenCombined"):
                assert all(i in state.rank for i in x)
    return outputs, screens, times
