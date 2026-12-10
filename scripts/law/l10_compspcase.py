"""법률 탐색 분석 E: compsp + 사건번호 규칙(compspcase), 검색까지만 (2026-12-10 사용자 요청, 판정에 쓰지 않음). engine.py 는 고치지 않는다.
- 추출: compsp(scripts/law/l1_index_nollm_ner.py 의 CompSpNER) 결과에, 76절 탐색 B와 같은 정규식으로 뽑은 사건번호를 문장마다 엔티티로 더한다
  (공백 제거 뒤 숫자 2~4 + 사건 부호 + 숫자 1~7, 사건 부호는 data/law_ko/case_codes.json 의 51가지). 질문 쪽도 같은 규칙. 그 밖의 설정은 compsp 와 같다(pnw 0.05, PRF 없음).
- 색인: cache/track_02/linrag_compspcase_law_full (새 폴더, 기존 캐시는 읽기만 함).
  문장 임베딩은 compsp 것을 복사(문장 목록이 같은지 먼저 확인). 엔티티 임베딩은 compsp 색인과 B 색인(linrag_compcase_law_full)에 이미 있는 같은 문자열의 벡터를 모아 쓴다
  (같은 bge-m3, 같은 문자열. 두 색인 어디에도 없는 엔티티만 새로 임베딩하고 개수를 출력). compsp 와의 차이가 사건번호 규칙에서만 나오게 하려는 것.
- 확인: 새 색인을 만들기 전에 같은 코드로 compsp 를 단일 도약 앞 40문항에 다시 검색해 저장된 compsp 상위 5개와 같은지 본다.
- 검색: l2_retrieve_nollm.py·l3_explore.py 와 같은 방법(fast_pw, 스레드 4). law_multi 를 검색하고 law_multi_hard 로 잘라 쓴다.
- 출력: results/track_02/p1_retrieval/law_linearrag-explore-compspcase_{law_single,law_multi,law_multi_hard}.json
        logs/l10_compspcase.md (compsp 대비 정확 McNemar, 참고로 B 대비·comp 대비)
실행: OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python scripts/law/l10_compspcase.py        (--report: 검색 없이 표만 다시)"""
import json, math, os, re, shutil, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from math import comb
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
from l1_index_nollm_ner import CompSpNER                 # noqa: E402  (import 해도 아무것도 실행하지 않는 파일)
_real, _inst = E.Embedder, {}
E.Embedder = lambda *a, **k: _inst.setdefault("e", _real(*a, **k))
OUT = ROOT / "results/track_02/p1_retrieval"
NAME = "compspcase"
_CODES = json.load(open(ROOT / "data/law_ko/case_codes.json", encoding="utf-8"))
CASE = re.compile(r"\d{2,4}(?:" + "|".join(sorted(_CODES, key=len, reverse=True)) + r")\d{1,7}")   # l3_explore.py 의 B와 글자 그대로 같음
FULL, HARD = "law_multi", "law_multi_hard"
P, QF = load_dataset(FULL); _, QS = load_dataset("law_single"); _, QH = load_dataset(HARD); hard = {q["id"] for q in QH}
CDIR = E.CACHE / f"linrag_{NAME}_law_full"
SP, CC = E.CACHE / "linrag_compsp_law_full", E.CACHE / "linrag_compcase_law_full"


class CompSpCaseNER(CompSpNER):
    """compsp 추출 + 정규식 사건번호(l3_explore.py CompCaseNER 와 같은 덧붙임)."""
    def passage(self, text):
        return [(s, E._dedup(es + CASE.findall(re.sub(r"\s", "", s)))) for s, es in super().passage(text)]

    def question(self, q):
        return E._dedup(super().question(q) + CASE.findall(re.sub(r"\s", "", q)))


def ents_and_sents(cdir):
    d = json.load(open(cdir / "ner.json", encoding="utf-8"))
    return sorted({e for es in d["p2e"].values() for e in es}), [s for s, _ in d["s2e"]]


def retrieve(rag, qs):
    with ThreadPoolExecutor(max_workers=4) as ex:
        return list(ex.map(lambda q: [str(x) for x in rag.retrieve_one(q["question"])], qs))


def stored(system, dset):
    return {x["id"]: x for x in json.load(open(OUT / f"law_{system}_{dset}.json", encoding="utf-8"))["items"]}


def mcnemar(x, y):
    n = len(x); b = sum(a and not c for a, c in zip(x, y)); c = sum(c and not a for a, c in zip(x, y))
    m = b + c
    p = 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, k) for k in range(min(b, c) + 1)) / 2 ** m)
    d = (b - c) / n; se = math.sqrt(max(b + c - (b - c) ** 2 / n, 0)) / n
    return b, c, d, se, p


def fp(p):
    return "< .001" if p < 0.001 else ("1" if p >= 0.9995 else f"{p:.3f}".lstrip("0"))


def report():
    L = ["# 법률 탐색 E: compsp + 사건번호 규칙(compspcase), 검색 정확도(R@5)와 정확 McNemar", "",
         "탐색 분석이며 판정에 쓰지 않는다. 짝 검정은 같은 문항의 R@5(정답 판례를 상위 5에 모두 찾았는지)로 한다. 이긴/진 = 앞 시스템만 맞힌 문항 / 뒤 시스템만 맞힌 문항.", "",
         "| 집합 | n | compsp | compsp + 사건번호 | 차이 %p (95% CI) | 이긴/진 | p |", "|:--|--:|--:|--:|--:|--:|--:|"]
    rows = {}
    for dset, lab in (("law_single", "단일 도약"), (FULL, "다중 도약 full"), (HARD, "다중 도약 hard")):
        new, sp = stored(f"linearrag-explore-{NAME}", dset), stored("linearrag-new-compsp", dset)
        assert set(new) == set(sp)
        ids = sorted(new); x = [new[i]["r5"] for i in ids]; y = [sp[i]["r5"] for i in ids]
        b, c, d, se, p = mcnemar(x, y); rows[dset] = (lab, ids, x)
        L.append(f"| {lab} | {len(ids)} | {sum(y) / len(ids):.3f} | {sum(x) / len(ids):.3f} | {100 * d:+.1f} ({100 * (d - 1.96 * se):+.1f} ~ {100 * (d + 1.96 * se):+.1f}) | {b}/{c} | {fp(p)} |")
    L += ["", "참고(같은 문항, 같은 검정): 사건번호 규칙을 comp에 더한 76절 탐색 B와, 이번 조건을 comp·B와 견준 값", "",
          "| 집합 | B − comp %p (이긴/진, p) | 이번 − comp %p (이긴/진, p) | 이번 − B %p (이긴/진, p) |", "|:--|--:|--:|--:|"]
    for dset, (lab, ids, x) in rows.items():
        comp, cc = stored("linearrag-new-comp", dset), stored("linearrag-explore-compcase", dset)
        yc = [comp[i]["r5"] for i in ids]; yb = [cc[i]["r5"] for i in ids]
        cells = []
        for u, v in ((yb, yc), (x, yc), (x, yb)):
            b, c, d, se, p = mcnemar(u, v); cells.append(f"{100 * d:+.1f} ({b}/{c}, {fp(p)})")
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    txt = "\n".join(L) + "\n"
    open(ROOT / "logs/l10_compspcase.md", "w", encoding="utf-8").write(txt); print(txt, flush=True)


if "--report" in sys.argv:
    report(); sys.exit(0)
for dset in ("law_single", FULL, HARD):
    assert not (OUT / f"law_linearrag-explore-{NAME}_{dset}.json").exists(), "이미 있음(덮어쓰지 않음)"
qcase = {dset: sum(bool(CASE.findall(re.sub(r"\s", "", q["question"]))) for q in qs) for dset, qs in (("law_single", QS), (FULL, QF))}
print(f"[E] 질문에 사건번호가 든 문항: 단일 도약 {qcase['law_single']}/{len(QS)}, 다중 도약 {qcase[FULL]}/{len(QF)}", flush=True)

# 0) 확인: 같은 코드로 compsp 를 다시 검색해 저장된 결과와 대조(단일 도약 앞 40문항)
t0 = time.time()
rag = E.LinearRAG("law_full", "comp"); rag.ner, rag.extract, rag.cdir = CompSpNER(), "compsp", SP
rag.index(P)
sp = stored("linearrag-new-compsp", "law_single"); chk = retrieve(rag, QS[:40])
same = sum(r[:5] == sp[q["id"]]["retrieved"] for q, r in zip(QS[:40], chk))
print(f"[E] compsp 재검색 확인: 저장된 상위 5개와 같은 문항 {same}/40 ({time.time() - t0:.0f}s)", flush=True)
assert same >= 39, "compsp 재검색이 저장 결과와 다름 — 중단"
del rag

# 1) 색인
sp_e, sp_s = ents_and_sents(SP); cc_e, _ = ents_and_sents(CC)
sp_v, cc_v = np.load(SP / "ent_emb.npy"), np.load(CC / "ent_emb.npy")
assert len(sp_e) == len(sp_v) and len(cc_e) == len(cc_v)
vec = {e: sp_v[i] for i, e in enumerate(sp_e)}
for i, e in enumerate(cc_e):
    vec.setdefault(e, cc_v[i])
CDIR.mkdir(parents=True, exist_ok=True)
rag = E.LinearRAG("law_full", "comp"); rag.ner, rag.extract, rag.cdir = CompSpCaseNER(), NAME, CDIR
_orig = rag._cached_emb


def cached_emb(name, texts):
    f = CDIR / name
    if not f.exists() and name == "sent_emb.npy":
        assert texts == sp_s, "문장 목록이 compsp와 다름 — 문장 임베딩을 복사하지 않음"
        shutil.copy(SP / name, f)
    elif not f.exists() and name == "ent_emb.npy":
        miss = [e for e in texts if e not in vec]
        print(f"[E] 엔티티 {len(texts):,}개 중 compsp·B 색인에 없는 것 {len(miss)}개 → 새로 임베딩", flush=True)
        if miss:
            mv = np.asarray(rag.emb.encode(miss, batch_size=64), dtype=np.float32).astype(np.float16)
            vec.update(zip(miss, mv))
        np.save(f, np.stack([vec[e] for e in texts]).astype(np.float16))
    return _orig(name, texts)


rag._cached_emb = cached_emb
t0 = time.time(); rag.index(P)
nc = sum(1 for e in rag.entities if CASE.fullmatch(e)); added = len(set(rag.entities) - set(sp_e))
print(f"[E] 색인 {time.time() - t0:.0f}s: 엔티티 {len(rag.entities):,}(사건번호 {nc:,}, compsp에 없던 것 {added:,}), 그래프 E={rag.g.ecount():,}", flush=True)
del vec, sp_v, cc_v

# 2) 검색
for dset, qs in ((FULL, QF), ("law_single", QS)):
    t0 = time.time(); rets = retrieve(rag, qs)
    for ds2, sub in ((dset, list(zip(qs, rets))),) + (((HARD, [(q, r) for q, r in zip(qs, rets) if q["id"] in hard]),) if dset == FULL else ()):
        items = [{"id": q["id"], "retrieved": r[:5], "r5": int(set(map(str, q["supporting"])) <= set(r[:5]))} for q, r in sub]
        r5 = sum(x["r5"] for x in items) / len(items)
        json.dump({"system": f"linearrag-explore-{NAME}", "dataset": ds2, "n": len(items), "r5": round(r5, 4), "explore": True,
                   "seconds": round(time.time() - t0, 1), "items": items},
                  open(OUT / f"law_linearrag-explore-{NAME}_{ds2}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[E] {NAME} {ds2}: R@5 {r5:.3f} ({time.time() - t0:.0f}s)", flush=True)
del rag
report()
print("[E] 끝", flush=True)
