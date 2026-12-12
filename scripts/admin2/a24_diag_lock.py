# [admin2] 120.1-1 원인 진단 2단(2026-12-12, 126.2): 단계별 재생. 상위 5 비교는 igraph PPR 잡음(한 스레드에서도 1e-16 수준) 때문에 기준이 없으므로 쓰지 않는다.
"""comp + 검색 조정 구성, admin2_full 앞 50문항. 한 스레드에서 각 문항의 입력(질문 벡터, 출발 엔티티)을 정해 두고,
세 단계를 (가) 한 스레드로 3번, (나) 4스레드로 동시에 3번 불러 출력의 최대 절댓값 차이를 견준다.
  activate : rag._activate(qv, seed, score)           → 엔티티 가중 벡터(넘파이 행렬·벡터 곱 semb @ qv 포함)
  pweights : rag._passage_weights(qv, actived)         → 문단 가중 벡터(pemb @ qv, fast_pw 의 등장 횟수 캐시)
  ppr      : g.personalized_pagerank(reset)            → PPR 점수(igraph prpack)
한 스레드 반복 사이의 차이가 그 단계의 잡음 기준이다. 4스레드에서 그보다 큰 차이가 나는 단계를 원인 후보로 적는다.
출력: logs/a24_diag_stage.json
실행: python scripts/admin2/a24_diag_lock.py"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "4")
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts/law"))
import numpy as np
import torch
torch.set_num_threads(4)
import src.track_02.linearrag.engine as E                       # noqa: E402
import fast_pw                                                  # noqa: E402
fast_pw.install()
from src.track_02.common.datasets import load_dataset           # noqa: E402
P, Q = load_dataset("admin2_full"); Q = Q[:50]
rag = E.LinearRAG("admin2_full", "comp", pnw=0.5, prf_beta=0.6, prf_sent=True); rag.index(P)
INP = []
for q in Q:
    qv = np.asarray(rag.emb.encode(q["question"], batch_size=1), dtype=np.float32)
    si, ss = rag._seed_entities(q["question"])
    ew, act = rag._activate(qv, si, ss)
    nw = ew + rag._passage_weights(qv, act); reset = np.where((np.isnan(nw)) | (nw < 0), 0, nw)
    INP.append((qv, si, ss, act, reset))
STAGE = {"activate": lambda x: rag._activate(x[0], x[1], x[2])[0],
         "pweights": lambda x: rag._passage_weights(x[0], x[3]),
         "ppr": lambda x: np.array(rag.g.personalized_pagerank(damping=E.DAMPING, directed=False, weights="weight", reset=x[4], implementation="prpack"))}
out = {}
for name, f in STAGE.items():
    ref = [f(x) for x in INP]
    seq_d, thr_d = 0.0, 0.0
    for _ in range(3):
        seq_d = max(seq_d, max(float(np.max(np.abs(f(x) - r))) for x, r in zip(INP, ref)))
        with ThreadPoolExecutor(max_workers=4) as ex:
            res = list(ex.map(f, INP * 4))          # 같은 문항을 4번씩 섞어 동시에
        thr_d = max(thr_d, max(float(np.max(np.abs(o - ref[k % len(INP)]))) for k, o in enumerate(res)))
    out[name] = {"한 스레드 반복 최대 차이": seq_d, "4스레드 동시 최대 차이": thr_d}
    print(f"[a24] {name}: 한 스레드 반복 {seq_d:.3e}, 4스레드 동시 {thr_d:.3e}", flush=True)
json.dump(out, open(ROOT / "logs/a24_diag_stage.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
