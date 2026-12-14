"""compsp 보완안 ① (2026-12-14, 사용자와 논의한 탐색): 질문에서 띄어쓰기로 나눈 조각은 부모 몫을 나눠 갖는다.
compsp 는 질문의 이어진 명사 덩어리(예: '청소년 발달장애학생 방과후활동서비스 수급자 선정 결과')를 붙인 엔티티 하나와
띄어쓰기 조각 k 개로 함께 쓴다. 엔진은 질문 엔티티마다 출발점을 두고 그 점수(유사도)를 출발 무게로 쓰므로, 조각이 많을수록
다른 엔티티(예: 문서 B 로 가는 '복지대상자')의 몫이 줄어든다. 이 판은 조각 하나의 출발 점수에 1/k 를 곱한다(조각 k 개를 합쳐 1).
붙인 엔티티와 쪼개지지 않은 엔티티는 그대로(1). 엔진의 확산 문턱(ITER_THRESH 0.5) 때문에 1/k < 0.5 인 조각은 이웃 문장으로 퍼지지 않는다.
나머지는 고친 compsp 와 같다: 완전 일치 규칙(link_exact), 문단 가중 계수 0.05, PRF 없음, 질문 하나씩(작업자 1).
재현 확인: 무게를 모두 1로 두면 results/track_02/linkfix_exact/compsp_{집합}.json 의 상위 5와 같아야 한다(앞 30문항, 2문항 이상 다르면 멈춤).
LLM 호출·새 색인 없음. 엔진(engine.py)은 고치지 않고 이 실행의 객체에서만 _seed_entities 를 바꾼다.
출력: results/track_02/linkfix_exact/explore_piecewt/compsp-piecewt_{집합}.json 과 같은 내용의 results/track_02/linkfix_exact/compsp-piecewt_{집합}.json(31B 답 입력), logs/linkfix_piecewt.json
실행: python scripts/linkfix/run_piecewt.py [admin2_full admin_single finlaw_single finlaw_full law_single law_multi wiki]
(12-14 11시: 일곱 코퍼스로 넓힘, 사용자 요청 "모든 데이터셋 gpt 정확도까지")"""
import json, math, os, sys, time
from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "2"
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts/law", ROOT / "scripts/pnw_sweep", ROOT / "scripts/linkfix"):
    sys.path.insert(0, str(p))
import numpy as np  # noqa: E402
import torch  # noqa: E402
torch.set_num_threads(2)
import pnw_sweep as S                                            # noqa: E402  (메모리 감시, CompSpNER)
import src.track_02.linearrag.engine as E                        # noqa: E402
import fast_pw                                                   # noqa: E402
import link_exact as L                                           # noqa: E402
from l1_index_nollm_ner import CompSpNER as CompSpNER_a10        # noqa: E402
from src.track_02.common.datasets import load_dataset            # noqa: E402
fast_pw.install()

EX = ROOT / "results/track_02/linkfix_exact"; OUT = EX / "explore_piecewt"; OUT.mkdir(parents=True, exist_ok=True)
LOG = ROOT / "logs/linkfix_piecewt.json"
GATE_N = 30


def piece_weights(ner, q):
    """질문의 이어진 명사 덩어리마다: 붙인 엔티티 1, 띄어쓰기 조각 각 1/k (CompSpNER 와 같은 나눔)."""
    w = {}
    for s in ner.kiwi.split_into_sents(q, return_tokens=True):
        run = []

        def flush():
            if not run:
                return
            w[''.join(t.form for t in run)] = 1.0                 # 붙인 엔티티
            segs = [[run[0]]]
            for a, b in zip(run, run[1:]):
                if b.start > a.start + a.len: segs.append([b])
                else: segs[-1].append(b)
            if len(segs) > 1:
                for sg in segs:
                    f = ''.join(t.form for t in sg)
                    w[f] = max(w.get(f, 0.0), 1.0 / len(segs))      # 다른 곳에서 온전한 엔티티면 큰 쪽
        for t in s.tokens:
            if t.tag in ner.NOUN: run.append(t)
            else: flush(); run.clear()
        flush()
    return w


def install_piecewt(rag, on):
    orig = E.LinearRAG._seed_entities

    def seed(q):
        idxs, scores = orig(rag, q)
        if not on or not idxs:
            return idxs, scores
        qents = rag.ner.question(q); w = piece_weights(rag.ner, q)
        assert len(qents) == len(idxs)
        return idxs, [sc * w.get(e, 1.0) for e, sc in zip(qents, scores)]
    rag._seed_entities = seed


def mcn(a, b):
    x = sum(1 for i, j in zip(a, b) if i and not j); y = sum(1 for i, j in zip(a, b) if j and not i); m = x + y
    p = 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, k) for k in range(min(x, y) + 1)) / 2 ** m)
    return x, y, p


def stored(name, ds):
    return {str(x["id"]): [str(y) for y in x["retrieved"][:5]] for x in json.load(open(EX / f"{name}_{ds}.json", encoding="utf-8"))["items"]}


# 코퍼스 → (색인 데이터셋, 질문 데이터셋) — scripts/linkfix/run_all.py 의 CFG 와 같다
CFG = {"admin2_full": ("admin2_full", "admin2_full"), "admin_single": ("admin_single", "admin_single"),
       "finlaw_single": ("finlaw_single", "finlaw_single"), "finlaw_full": ("finlaw_full", "finlaw_full"),
       "law_single": ("law_full", "law_single"), "law_multi": ("law_full", "law_multi"), "wiki": ("wiki_ko_v2", "wiki_ko_v2")}
report = json.load(open(LOG, encoding="utf-8")) if LOG.exists() else {}
for corpus in (sys.argv[1:] or ["admin2_full", "admin_single"]):
    ragds, qds = CFG[corpus]
    P, _ = load_dataset(ragds); _, Q = load_dataset(qds)
    subs = [(corpus, [str(q["id"]) for q in Q])]
    if corpus == "admin2_full":
        h = {str(q["id"]) for q in load_dataset("admin2_hard")[1]}; subs.append(("admin2_hard", [str(q["id"]) for q in Q if str(q["id"]) in h]))
    if corpus == "finlaw_full":
        h = {str(q["id"]) for q in load_dataset("finlaw_hard")[1]}; subs.append(("finlaw_hard", [str(q["id"]) for q in Q if str(q["id"]) in h]))
    if corpus == "law_multi":
        h = set(map(str, json.load(open(ROOT / "nongraphRAG-ko/data/law_ko/questions_law_hard_ids.json", encoding="utf-8"))))
        assert len(h) == 260
        subs.append(("law_hard", [str(q["id"]) for q in Q if str(q["id"]) in h]))
    assert not (OUT / f"compsp-piecewt_{subs[0][0]}.json").exists(), "이미 있다"
    L.STATS.clear(); L.install()
    t0 = time.time()
    rag = E.LinearRAG(ragds, "comp", pnw=0.05)
    rag.ner, rag.extract = (CompSpNER_a10() if corpus == "admin2_full" else S.CompSpNER()), "compsp"
    rag.cdir = E.CACHE / f"linrag_compsp_{ragds}"
    assert (rag.cdir / "ner.json").exists() and (rag.cdir / "ent_emb.npy").exists(), f"색인이 없다: {rag.cdir}"
    rag.index(P)
    ref = stored("compsp", corpus)
    install_piecewt(rag, on=False)
    gate = [str(q["id"]) for q in Q[:GATE_N] if [str(x) for x in rag.retrieve_one(q["question"])][:5] != ref[str(q["id"])]]
    print(f"[piecewt] {corpus}: 재현 확인(무게 모두 1) 앞 {GATE_N}문항 중 고친 compsp 와 다른 문항 {len(gate)} {gate} ({time.time() - t0:.0f}s)", flush=True)
    if len(gate) > 1:
        report[corpus] = {"재현확인_다른문항": gate, "상태": "멈춤"}; json.dump(report, open(LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        sys.exit(5)
    install_piecewt(rag, on=True)
    t1 = time.time(); rets = {}
    for k, q in enumerate(Q):
        rets[str(q["id"])] = [str(x) for x in rag.retrieve_one(q["question"])][:5]
        if (k + 1) % 100 == 0:
            print(f"  {corpus} {k + 1}/{len(Q)} ({time.time() - t1:.0f}s)", flush=True)
    sup = {str(q["id"]): set(map(str, q.get("supporting") or [])) for q in Q}
    summ = {"재현확인_다른문항": gate, "검색초": round(time.time() - t1, 1)}
    for ds, ids in subs:
        if corpus == "wiki":                                     # 위키는 R@5 없음(근거가 문서 ID가 아님)
            ref_c = stored("compsp", ds)
            line = {"상위5_고친compsp와_다른문항": sum(rets[i] != ref_c[i] for i in ids)}
            print(f"[piecewt] {ds}: 고친 compsp 와 상위 5가 다른 문항 {line['상위5_고친compsp와_다른문항']}/{len(ids)} (R@5 없음)", flush=True)
            body = {"system": "compsp-piecewt", "dataset": ds, "n": len(ids), **line, "items": [{"id": i, "retrieved": rets[i]} for i in ids]}
            for f in (OUT / f"compsp-piecewt_{ds}.json", EX / f"compsp-piecewt_{ds}.json"):
                json.dump(body, open(f, "w", encoding="utf-8"), ensure_ascii=False)
            summ[ds] = line; continue
        cmp_ = {n: stored(n, ds) for n in ("comp", "compsp")}
        r = {i: int(sup[i] <= set(rets[i])) for i in ids}
        line = {"r5": round(sum(r.values()) / len(ids), 4)}
        msg = f"[piecewt] {ds}: 조각 몫 나눔 R@5 {line['r5']:.3f}"
        for n, R in cmp_.items():
            o = {i: int(sup[i] <= set(R[i])) for i in ids}
            x, y, p = mcn([r[i] for i in ids], [o[i] for i in ids])
            line[f"대_{n}"] = {"r5": round(sum(o.values()) / len(ids), 4), "이김": x, "짐": y, "p": round(p, 5)}
            msg += f" | 고친 {n} {sum(o.values()) / len(ids):.3f} (이김 {x} / 짐 {y}, p={p:.4f})"
        print(msg, flush=True)
        body = {"system": "compsp-piecewt", "dataset": ds, "n": len(ids), **line, "items": [{"id": i, "retrieved": rets[i], "r5": r[i]} for i in ids]}
        for f in (OUT / f"compsp-piecewt_{ds}.json", EX / f"compsp-piecewt_{ds}.json"):   # EX 쪽은 31B 답(answers.py)이 읽는 자리
            json.dump(body, open(f, "w", encoding="utf-8"), ensure_ascii=False)
        summ[ds] = line
    report[corpus] = summ; json.dump(report, open(LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    del rag
print("[piecewt] 끝", flush=True)
