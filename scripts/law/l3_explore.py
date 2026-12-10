"""법률 탐색 분석 A·B (공유 문서 76절, 2026-12-08 18:10 방법 고정, 판정에 쓰지 않음). engine.py 는 고치지 않는다.
A. comp_idf : LinearRAG comp 색인 그대로, 출발점 점수 × w(e), w(e) = log(N/df(e)) / log(N), df = 색인에서 그 엔티티와 이어진 문서 수.
B. compcase : comp 추출 + 정규식 사건번호(공백 제거 뒤 숫자 2~4 + 사건 부호 + 숫자 1~7, 사건 부호는 원천 민사 판례의 사건번호 필드에 쓰인 51가지)를 문장마다 엔티티로 더한 색인(linrag_compcase_law_full).
검색은 scripts/law/l2_retrieve_nollm.py 와 같은 방법(같은 속도 개선 fast_pw, 스레드 4). 출력 results/track_02/p1_retrieval/law_linearrag-explore-{comp_idf,compcase}_{set}.json
실행: python scripts/law/l3_explore.py A B [--multi [--with-single]]   (인자 없음: 단일 도약, --multi: 다중 도약. 12-09 이름 바꿈: --v2 → --multi, 처음 만든 다중 도약 424문항 분기는 뺌, 공유 문서 84절)"""
import json, math, os, re, shutil, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts/law"))
import numpy as np
import torch
torch.set_num_threads(4)


def guard():
    while True:
        avail = int([l for l in open('/proc/meminfo') if l.startswith('MemAvailable')][0].split()[1]) // 1024
        if avail < 6000:
            print(f'[중단] 여유 메모리 {avail}MB', flush=True); os._exit(3)
        time.sleep(2)


threading.Thread(target=guard, daemon=True).start()
import src.track_02.linearrag.engine as E          # noqa: E402
import fast_pw                                     # noqa: E402
fast_pw.install()
from src.track_02.common.datasets import load_dataset   # noqa: E402
_real, _inst = E.Embedder, {}
E.Embedder = lambda *a, **k: _inst.setdefault("e", _real(*a, **k))
OUT = ROOT / "results/track_02/p1_retrieval"
_CODES = json.load(open(ROOT / "data/law_ko/case_codes.json", encoding="utf-8"))   # 원천 민사 판례 사건번호 필드에 쓰인 사건 부호 51가지
CASE = re.compile(r"\d{2,4}(?:" + "|".join(sorted(_CODES, key=len, reverse=True)) + r")\d{1,7}")
MULTI = "--multi" in sys.argv   # 다중 도약(공유 문서 79절): law_multi 를 검색하고 law_multi_hard 로 잘라 쓴다. 방법은 그대로
FULL, HARD = "law_multi", "law_multi_hard"
P, QF = load_dataset(FULL); _, QS = load_dataset("law_single"); _, QH = load_dataset(HARD); hard = {q["id"] for q in QH}
SETS = ((FULL, QF),) if MULTI else (("law_single", QS),)
if MULTI and "--with-single" in sys.argv:   # 다중 도약 + 단일 도약(D처럼 단일 도약 결과도 새로 필요한 탐색)
    SETS = SETS + (("law_single", QS),)


class CompCaseNER(E.KiwiNER):
    """comp 추출 + 정규식 사건번호(B)."""
    def __init__(self):
        super().__init__("comp")

    def passage(self, text):
        return [(s, E._dedup(es + CASE.findall(re.sub(r"\s", "", s)))) for s, es in super().passage(text)]

    def question(self, q):
        return E._dedup(super().question(q) + CASE.findall(re.sub(r"\s", "", q)))


def run(rag, name):
    for dset, qs in SETS:
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=4) as ex:
            rets = list(ex.map(lambda q: [str(x) for x in rag.retrieve_one(q["question"])], qs))
        for ds2, sub in ((dset, list(zip(qs, rets))),) + (((HARD, [(q, r) for q, r in zip(qs, rets) if q["id"] in hard]),) if dset == FULL else ()):
            items = [{"id": q["id"], "retrieved": r[:5], "r5": int(set(map(str, q["supporting"])) <= set(r[:5]))} for q, r in sub]
            r5 = sum(x["r5"] for x in items) / len(items)
            json.dump({"system": f"linearrag-explore-{name}", "dataset": ds2, "n": len(items), "r5": round(r5, 4), "explore": True, "items": items},
                      open(OUT / f"law_linearrag-explore-{name}_{ds2}.json", "w", encoding="utf-8"), ensure_ascii=False)
            print(f"[explore] {name} {ds2}: R@5 {r5:.3f} ({time.time() - t0:.0f}s)", flush=True)


for which in [x for x in sys.argv[1:] if x not in ("--multi", "--with-single")]:
    if which == "D":
        # D(2026-12-08 23:05 사용자 요청 "1.0으로 한번 해보는거 어때?", 다중 도약 결과를 본 뒤): comp + 검색 조정에서 문서 점수 비중만 0.5 → 1.0.
        # 질문 확장(PRF β 0.6, 문장 단위)과 나머지는 l2_retrieve_nollm.py 의 linearrag-new-comp-pnw0.5-prf0.6sent 와 같다.
        rag = E.LinearRAG("law_full", "comp", pnw=1.0, prf_beta=0.6, prf_sent=True); rag.index(P)
        run(rag, "comp-pnw1.0-prf0.6sent"); del rag
        continue
    if which == "A":
        rag = E.LinearRAG("law_full", "comp"); rag.index(P)
        N = len(P); df = {}
        for es in rag.p2e.values():
            for e in set(es):
                df[e] = df.get(e, 0) + 1
        w = np.array([math.log(N / max(df.get(e, 1), 1)) / math.log(N) for e in rag.entities])
        orig = rag._seed_entities

        def seeded(q, orig=orig, w=w):
            idx, sc = orig(q)
            return idx, [s * float(w[i]) for i, s in zip(idx, sc)]
        rag._seed_entities = seeded
        print(f"[explore] A: w(판결)={w[rag.eidx['판결']]:.3f} w(경우)={w[rag.eidx['경우']]:.3f}" if '판결' in rag.eidx and '경우' in rag.eidx else "[explore] A 시작", flush=True)
        run(rag, "comp_idf"); del rag
    elif which == "C":
        # C(2026-12-08 19:15 사용자 요청, A·B 결과를 본 뒤의 조합): B 색인(linrag_compcase_law_full) + A의 출발 무게 w(e). 정의는 A·B 그대로.
        rag = E.LinearRAG("law_full", "comp")
        rag.ner, rag.extract = CompCaseNER(), "compcase"
        rag.cdir = E.CACHE / "linrag_compcase_law_full"
        assert (rag.cdir / "ner.json").exists(), "B 색인이 없다"
        rag.index(P)
        N = len(P); df = {}
        for es in rag.p2e.values():
            for e in set(es):
                df[e] = df.get(e, 0) + 1
        w = np.array([math.log(N / max(df.get(e, 1), 1)) / math.log(N) for e in rag.entities])
        orig = rag._seed_entities

        def seeded(q, orig=orig, w=w):
            idx, sc = orig(q)
            return idx, [s * float(w[i]) for i, s in zip(idx, sc)]
        rag._seed_entities = seeded
        run(rag, "compcase_idf"); del rag
    elif which == "B":
        rag = E.LinearRAG("law_full", "comp")
        rag.ner, rag.extract = CompCaseNER(), "compcase"
        rag.cdir = E.CACHE / "linrag_compcase_law_full"; rag.cdir.mkdir(parents=True, exist_ok=True)
        if not (rag.cdir / "sent_emb.npy").exists():
            shutil.copy(E.CACHE / "linrag_comp_law_full" / "sent_emb.npy", rag.cdir / "sent_emb.npy")
        t0 = time.time(); rag.index(P)
        comp_s = [s for s, _ in json.load(open(E.CACHE / "linrag_comp_law_full" / "ner.json", encoding="utf-8"))["s2e"]]
        assert rag.sentences == comp_s, "문장 목록이 comp와 다름"
        nc = sum(1 for e in rag.entities if CASE.fullmatch(e))
        print(f"[explore] B 색인 {time.time() - t0:.0f}s: 엔티티 {len(rag.entities):,}(사건번호 {nc:,}), 그래프 E={rag.g.ecount():,}", flush=True)
        run(rag, "compcase"); del rag
