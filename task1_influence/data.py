"""Data loading, ID reconciliation, G_cite construction, and G_flow DAG filtering."""

import ast
import json
import os
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from task1_influence.config import log, section

ALIASES = {
    "paper_id": "paperId",
    "paperid": "paperId",
    "id": "paperId",
    "ref_ids": "references",
    "refs": "references",
    "reference_ids": "references",
    "mergedids": "merged_ids",
}


def _id_of(x):
    if isinstance(x, dict):
        return x.get("paperId") or x.get("id") or x.get("paper_id")
    return x


def parse_list(s):
    """Parse a list-like reference or merged_ids field from JSON/CSV string or sequence."""
    if isinstance(s, (list, tuple)):
        return [i for i in (_id_of(x) for x in s) if i]
    if isinstance(s, np.ndarray):
        return parse_list(s.tolist())
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return []
    s = str(s).strip()
    if not s or s == "[]":
        return []
    try:
        v = ast.literal_eval(s)
        return parse_list(list(v)) if isinstance(v, (list, tuple, set)) else []
    except Exception:
        return re.findall(r"[0-9a-f]{40}|OA:W\d+", s)


def read_table(path, kind):
    """Read .csv / .json / .jsonl into a normalized DataFrame."""
    ext = os.path.splitext(path)[1].lower()
    if not os.path.exists(path):
        raise SystemExit(f"Khong thay file {kind}: {path}  (sua CONFIG o dau file hoac truyen --{kind})")
    if ext == ".csv":
        df = pd.read_csv(path, dtype=str)
    elif ext in (".jsonl", ".ndjson"):
        df = pd.read_json(path, lines=True, dtype=False)
    elif ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if (
            isinstance(obj, dict)
            and len(obj) <= 5
            and all(isinstance(v, list) for v in obj.values())
            and any(len(v) and isinstance(v[0], dict) for v in obj.values())
        ):
            obj = max(obj.values(), key=len)
        if isinstance(obj, list):
            df = pd.DataFrame(obj)
        elif isinstance(obj, dict):
            vals = list(obj.values())
            if vals and all(isinstance(v, dict) for v in vals):
                df = pd.DataFrame.from_dict(obj, orient="index")
                if "paperId" not in df.columns:
                    df.insert(0, "paperId", df.index.astype(str))
                df = df.reset_index(drop=True)
            elif vals and all(isinstance(v, (list, str)) or v is None for v in vals):
                df = pd.DataFrame({"paperId": list(obj.keys()), "references": vals})
            else:
                df = pd.DataFrame(obj)
        else:
            raise SystemExit(f"{path}: cau truc JSON khong nhan ra")
    else:
        raise SystemExit(f"{path}: dinh dang '{ext}' khong ho tro (dung .csv/.json/.jsonl)")

    df = df.rename(columns={c: ALIASES.get(str(c).lower(), c) for c in df.columns})
    need = {
        "papers": ["paperId", "title", "year"],
        "refs": ["paperId", "references"],
        "outside": ["paperId", "title", "year"],
    }[kind]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise SystemExit(f"{path} ({kind}) thieu cot {miss}. Cac cot hien co: {list(df.columns)[:25]}")
    if df["paperId"].isna().any():
        raise ValueError(f"{path}: missing paper identifier")
    df["paperId"] = df["paperId"].astype(str)
    log.info(
        f"  doc {kind}: {path} -> {len(df)} dong, cot: {list(df.columns)[:12]}"
        f"{' ...' if df.shape[1] > 12 else ''}"
    )
    for c in ("abstract", "title"):
        if c in df.columns:
            df[c] = df[c].where(df[c].notna(), "").astype(str)
    return df


def _log_split_stats(label, sub_df):
    yr_ok = sub_df["year"].notna()
    abs_len = sub_df["abstract"].astype(str).str.len()
    log.info(
        f"  [{label}] n={len(sub_df)} | co_year={int(yr_ok.sum())} | thieu_year={int((~yr_ok).sum())} "
        f"| abs>=20={int((abs_len >= 20).sum())} | abs>=50={int((abs_len >= 50).sum())} "
        f"| abs>200={int((abs_len > 200).sum())} | thieu_abs(<20)={int((abs_len < 20).sum())}"
    )


def load_data(args):
    """Load corpus papers, references, and outside papers and build deduplicated G_cite edges."""
    section("1. NAP DU LIEU & DUNG DO THI TRICH DAN")
    P = read_table(args.papers, "papers")
    R = read_table(args.refs, "refs")
    O = (read_table(args.outside, "outside") if args.outside
         else pd.DataFrame(columns=["paperId", "title", "abstract", "year"]))
    P = P.drop_duplicates("paperId")
    dup = O.paperId.isin(P.paperId)
    O = O[~dup].drop_duplicates("paperId")
    log.info(
        f"  papers_final: {len(P)} | references_final: {len(R)} | outside_papers: {len(O)} "
        f"(bo {int(dup.sum())} dong trung voi corpus)"
    )

    pn = pd.DataFrame(
        {
            "paperId": P.paperId.values,
            "title": P.title.fillna("").values,
            "abstract": P.abstract.fillna("").values if "abstract" in P else [""] * len(P),
            "year": pd.to_numeric(P.year, errors="coerce").values,
            "venue": (P["conference"].fillna("").values if "conference" in P else [""] * len(P)),
            "in_corpus": True,
            "cited_by_in_set": np.nan,
            "merged": [[] for _ in range(len(P))],
        }
    )
    on = pd.DataFrame(
        {
            "paperId": O.paperId.values,
            "title": O.title.fillna("").values,
            "abstract": O.abstract.fillna("").values if "abstract" in O else [""] * len(O),
            "year": pd.to_numeric(O.year, errors="coerce").values,
            "venue": (O["venue"].fillna("").values if "venue" in O else [""] * len(O)),
            "in_corpus": False,
            "cited_by_in_set": (O["cited_by_in_set"].values if "cited_by_in_set" in O else np.nan),
            "merged": [parse_list(x) for x in (O["merged_ids"] if "merged_ids" in O else [None] * len(O))],
        }
    )
    nodes = pd.concat([pn, on], ignore_index=True)
    n = len(nodes)

    id2idx = dict(zip(nodes.paperId.values, range(n)))
    n_alias = 0
    for i, ms in enumerate(nodes["merged"].values):
        for a in ms:
            a = str(a)
            if a not in id2idx:
                id2idx[a] = i
                n_alias += 1
    in_corpus = nodes.in_corpus.values
    log.info(
        f"  node = {n} ({int(in_corpus.sum())} trong corpus, {int((~in_corpus).sum())} ngoai corpus); "
        f"alias id (merged_ids) = {n_alias}"
    )
    _log_split_stats("corpus", nodes[in_corpus])
    _log_split_stats("outside", nodes[~in_corpus])
    log.info(
        f"  thieu year (tong): {int(nodes.year.isna().sum())} | thieu abstract (<20 ky tu, tong): "
        f"{int((nodes.abstract.str.len() < 20).sum())} (title-only van duoc embedding)"
    )

    c_list, d_list = [], []
    tot = unk = self_loops = 0
    for pid, refs in zip(R.paperId.values, R.references.values):
        ci = id2idx.get(pid)
        if ci is None or not in_corpus[ci]:
            continue
        for r in parse_list(refs):
            tot += 1
            di = id2idx.get(str(r))
            if di is None:
                unk += 1
            elif di == ci:
                self_loops += 1
            else:
                c_list.append(ci)
                d_list.append(di)
    c_raw = np.asarray(c_list, dtype=np.int64)
    d_raw = np.asarray(d_list, dtype=np.int64)
    key = np.unique(c_raw * n + d_raw)
    c, d = key // n, key % n
    n_dup_edges = len(c_raw) - len(c)
    log.info(
        f"  tong so reference: {tot} | khop duoc node: {tot - unk} ({100 * (tot - unk) / max(tot, 1):.1f}%)"
        f" | khong khop: {unk} | self-loop: {self_loops} | trung lap: {n_dup_edges}"
    )
    log.info(
        f"  canh trich dan sau khi bo trung/self-loop: {len(c)} "
        f"(corpus->corpus {int(in_corpus[d].sum())}, corpus->outside {int((~in_corpus[d]).sum())})"
    )
    yr = nodes.year.values
    has_year = ~np.isnan(yr)
    missing_yr = ~(has_year[c] & has_year[d])
    bad = has_year[c] & has_year[d] & (yr[d] > yr[c])
    log.info(
        f"  canh nguoc thoi gian (cited moi hon citing): {int(bad.sum())} ({100 * bad.mean():.2f}%) "
        f"-> bi loai khoi G_flow; canh thieu nam: {int(missing_yr.sum())}"
    )
    outdeg0 = int(in_corpus.sum() - len(np.unique(c)))
    log.info(f"  bai trong corpus khong co canh di (thieu danh sach reference): {outdeg0}")
    return nodes, c, d


def build_g_flow(c, d, yr, n):
    """Filter G_cite to time-consistent edges and remove same-year strongly connected cycles."""
    section("3b. DO THI DONG CHAY TRI THUC G_flow (DAG)")
    has_year = ~np.isnan(yr)
    missing_yr = ~(has_year[c] & has_year[d])
    reverse_yr = has_year[c] & has_year[d] & (yr[d] > yr[c])
    ok = has_year[c] & has_year[d] & (yr[d] <= yr[c])
    cf, df_ = c[ok], d[ok]
    same = yr[cf] == yr[df_]
    B = sp.csr_matrix((np.ones(same.sum()), (cf[same], df_[same])), shape=(n, n))
    _, lab = connected_components(B, directed=True, connection="strong")
    sz = np.bincount(lab)
    cyc = np.zeros(len(cf), dtype=bool)
    cyc[np.where(same)[0]] = (lab[cf[same]] == lab[df_[same]]) & (sz[lab[cf[same]]] > 1)
    log.info(
        f"  canh G_cite={len(c)} | loai thieu nam={int(missing_yr.sum())} "
        f"| loai nguoc nam={int(reverse_yr.sum())} "
        f"| time-consistent={int(ok.sum())}/{len(c)} "
        f"| canh trong chu trinh cung-nam bi loai={int(cyc.sum())}"
    )
    keep = ~cyc
    cf, df_ = cf[keep], df_[keep]
    log.info(f"  G_flow: {len(cf)} canh (cited -> citing), DAG theo nam")
    return cf, df_, {
        "n_g_cite": int(len(c)),
        "n_missing_year": int(missing_yr.sum()),
        "n_reverse_year": int(reverse_yr.sum()),
        "n_time_consistent": int(ok.sum()),
        "n_same_year_cycle": int(cyc.sum()),
        "n_g_flow": int(len(cf)),
    }
