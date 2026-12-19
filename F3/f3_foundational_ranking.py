#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
F3 - Explainable Foundational Paper Ranking (graph-based, khong du doan tuong lai)
===================================================================================

Entrypoint tuong thich nguoc voi f3_foundational_ranking.py goc.
Cac module chi tiet nam trong package `f3/`:
    - f3/config.py     : CONFIG, parser, kiem tra khoa CONFIG nghiem ngat, logging
    - f3/data.py       : nap du lieu corpus/outside, tao G_cite va G_flow (DAG)
    - f3/clustering.py : embedding (ho tro emb_cache + recluster_from), fit KMeans chi tren corpus
    - f3/metrics.py    : Authority, bang chung canh (s1/s2/s3), Foundation (longevity bo cung nam)
    - f3/scoring.py    : tinh diem S_seminal / cohort / window, kiem tra thien kien tuoi, smoke gold, audit
    - f3/pipeline.py   : dieu phoi 11 buoc tu dau den cuoi

Vi du chay lai phan cum nhanh tu cluster_state.npz cu (khong ton 89 phut SPECTER):
    python f3_foundational_ranking.py --recluster_from C:/Users/admin/Downloads/cluster_state.npz
"""

from f3.pipeline import run_pipeline

# =============================================================================================
# CAU HINH KHI BAM "RUN" (khong can tham so dong lenh). Sua duong dan o day roi chay file.
# Tham so dong lenh (neu co) van duoc uu tien hon CONFIG. Chap nhan .csv / .json / .jsonl.
# Ten khoa PHAI trung dung ten tham so (sai se bao loi ngay thay vi bo qua im lang).
# =============================================================================================
CONFIG = dict(
    papers="papers_final.jsonl",
    refs="references_final.jsonl",
    outside="outside_papers.jsonl",
    out_dir="f3_final",
    k=20,
    obs_year=2025,                 # 2026 chua du nam (thieu NeurIPS 2026)
    embed_backend="st",            # bao loi thay vi lang le chuyen sang TF-IDF
    st_model="allenai-specter",
    # emb_cache="emb_cache.npz",          # dung lai emb_cache.npz tu thu muc khac
    # recluster_from="f3_final/cluster_state.npz",        # lay E da giam chieu tu cluster_state.npz cu de fit lai KMeans
    cluster_state="cluster_state.npz",                        # KHONG dat khi can phan cum lai; dien duong dan khi da co cum chot
    cluster_names="f3_final/f3_clusters.csv",                        # duong dan f3_clusters.csv da dien final_name
    # gold_titles=None,                          # smoke test nhanh (file .txt, moi dong 1 tieu de)
)


def main():
    return run_pipeline(config=CONFIG)


if __name__ == "__main__":
    main()
