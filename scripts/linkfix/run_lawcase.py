"""완전 일치 규칙(link_exact, 공유 문서 137.5)으로 판례의 사건번호 엔티티 행(제4장 <표 31>)을 다시 검색한다 (2026-12-14, 139.3-1). 검색까지만(LLM 없음).
  compcase   : comp + 정규식 사건번호 (scripts/law/l3_explore.py 의 B, 색인 linrag_compcase_law_full)
  compspcase : compsp + 정규식 사건번호 (scripts/law/l10_compspcase.py, 색인 linrag_compspcase_law_full)
두 원래 실행은 질문 4개를 동시에 처리했으므로(ThreadPoolExecutor 4) 한 스레드 재현이 맞지 않을 수 있다. 그래서 고치기 전 동작도 한 스레드로
모든 문항을 다시 계산해 "고치기 전" 값으로 쓰고, 원래 저장값(results/track_02/p1_retrieval/law_linearrag-explore-*)과 상위 5가 다른 문항 수를 함께 적는다.
추출기 클래스는 두 원래 파일을 import 하면 실험이 실행되므로 글자 그대로 옮겨 적었다(CompSpNER 는 scripts/law/l1_index_nollm_ner.py 를 그대로 import).
집합: law_single 300, law_multi 422, law_hard 260(law_multi 에서 자름, nongraphRAG-ko/data/law_ko/questions_law_hard_ids.json — 원래 저장값의 hard 는 옛 280).
출력: results/track_02/linkfix_exact/{compcase|compspcase}_{law_single|law_multi|law_hard}.json, logs/linkfix_exact_lawcase.json
실행: python scripts/linkfix/run_lawcase.py"""
import json, math, os, re, sys, threading, time
from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "4")
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts/law", ROOT / "scripts/linkfix"):
    sys.path.insert(0, str(p))
import torch
torch.set_num_threads(4)


def guard():
    while True:
        avail = int([l for l in open('/proc/meminfo') if l.startswith('MemAvailable')][0].split()[1]) // 1024
        if avail < 6000:
            print(f'[중단] 여유 메모리 {avail}MB', flush=True); os._exit(3)
        time.sleep(2)


threading.Thread(target=guard, daemon=True).start()
import src.track_02.linearrag.engine as E                        # noqa: E402
import fast_pw                                                   # noqa: E402
import link_exact as L                                           # noqa: E402
from l1_index_nollm_ner import CompSpNER                         # noqa: E402
from src.track_02.common.datasets import load_dataset            # noqa: E402
fast_pw.install()
_real, _inst = E.Embedder, {}
E.Embedder = lambda *a, **k: _inst.setdefault("e", _real(*a, **k))
_CODES = json.load(open(ROOT / "data/law_ko/case_codes.json", encoding="utf-8"))
CASE = re.compile(r"\d{2,4}(?:" + "|".join(sorted(_CODES, key=len, reverse=True)) + r")\d{1,7}")   # l3_explore.py·l10_compspcase.py 와 글자 그대로 같음


class CompCaseNER(E.KiwiNER):
    """comp 추출 + 정규식 사건번호(B). l3_explore.py 와 글자 그대로 같음."""
    def __init__(self):
        super().__init__("comp")

    def passage(self, text):
        return [(s, E._dedup(es + CASE.findall(re.sub(r"\s", "", s)))) for s, es in super().passage(text)]

    def question(self, q):
        return E._dedup(super().question(q) + CASE.findall(re.sub(r"\s", "", q)))


class CompSpCaseNER(CompSpNER):
    """compsp 추출 + 정규식 사건번호. l10_compspcase.py 와 글자 그대로 같음."""
    def passage(self, text):
        return [(s, E._dedup(es + CASE.findall(re.sub(r"\s", "", s)))) for s, es in super().passage(text)]

    def question(self, q):
        return E._dedup(super().question(q) + CASE.findall(re.sub(r"\s", "", q)))


RES = ROOT / "results/track_02"; STORED = RES / "p1_retrieval"
OUT = RES / "linkfix_exact"; OUT.mkdir(parents=True, exist_ok=True)
LOG = ROOT / "logs/linkfix_exact_lawcase.json"
P, QS = load_dataset("law_full")[0], load_dataset("law_single")[1]
QM = load_dataset("law_multi")[1]
HARD = set(map(str, json.load(open(ROOT / "nongraphRAG-ko/data/law_ko/questions_law_hard_ids.json", encoding="utf-8"))))
assert len(HARD) == 260


def mcn(a, b):
    x = sum(1 for i, j in zip(a, b) if i and not j); y = sum(1 for i, j in zip(a, b) if j and not i); m = x + y
    p = 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, k) for k in range(min(x, y) + 1)) / 2 ** m)
    return x, y, p


def build(name):
    rag = E.LinearRAG("law_full", "comp")
    rag.ner, rag.extract = (CompCaseNER(), "compcase") if name == "compcase" else (CompSpCaseNER(), "compspcase")
    rag.cdir = E.CACHE / f"linrag_{name}_law_full"
    assert (rag.cdir / "ner.json").exists() and (rag.cdir / "ent_emb.npy").exists(), f"색인이 없다(새로 만들지 않는다): {rag.cdir}"
    rag.index(P)
    return rag


report = json.load(open(LOG, encoding="utf-8")) if LOG.exists() else {}
for name in ("compcase", "compspcase"):
    if (OUT / f"{name}_law_single.json").exists():
        print(f"[exact-lawcase] {name}: 이미 있음, 건너뜀", flush=True); continue
    L.uninstall(); fast_pw.install()
    t0 = time.time(); rag = build(name); e_before = rag.g.ecount()
    before = {}
    for qs in (QS, QM):
        for q in qs:
            before[str(q["id"])] = [str(x) for x in rag.retrieve_one(q["question"])][:5]
    t1 = time.time()
    L.STATS.clear(); L.install(); rag._build_graph(); e_after = rag.g.ecount()
    after = {}
    for qs in (QS, QM):
        for q in qs:
            after[str(q["id"])] = [str(x) for x in rag.retrieve_one(q["question"])][:5]
    again = [str(q["id"]) for q in QM[:10] if [str(x) for x in rag.retrieve_one(q["question"])][:5] != after[str(q["id"])]]
    summ = {"문서엔티티끈_원래": e_before, "문서엔티티끈_수정": e_after, "규칙_통계": dict(L.STATS), "고치기전_검색초": round(t1 - t0, 1),
            "고친뒤_검색초": round(time.time() - t1, 1), "끝에_다시계산_다른문항(앞10)": again}
    for ds, qs, stored_set in (("law_single", QS, "law_single"), ("law_multi", QM, "law_multi"), ("law_hard", [q for q in QM if str(q["id"]) in HARD], "law_multi")):
        st = {str(x["id"]): [str(y) for y in x["retrieved"][:5]] for x in json.load(open(STORED / f"law_linearrag-explore-{name}_{stored_set}.json", encoding="utf-8"))["items"]}
        items = []
        for q in qs:
            i = str(q["id"]); sup = set(map(str, q["supporting"]))
            items.append({"id": i, "retrieved": after[i], "before": before[i], "stored": st.get(i),
                          "r5": int(sup <= set(after[i])), "r5_before": int(sup <= set(before[i])), "r5_stored": None if st.get(i) is None else int(sup <= set(st[i]))})
        new = [x["r5"] for x in items]; old = [x["r5_before"] for x in items]; x, y, p = mcn(new, old)
        diff_st = sum(1 for it in items if it["stored"] is not None and it["stored"] != it["before"])
        r5_st = [it["r5_stored"] for it in items if it["r5_stored"] is not None]
        out = {"system": f"linearrag-explore-{name}", "dataset": ds, "n": len(items), "r5": round(sum(new) / len(items), 4), "r5_before": round(sum(old) / len(items), 4),
               "won": x, "lost": y, "p": round(p, 5), "top5_changed": sum(it["retrieved"] != it["before"] for it in items),
               "stored_vs_before_diff": diff_st, "r5_stored": round(sum(r5_st) / len(r5_st), 4) if r5_st else None,
               "method": "link_exact(추출 기록으로만 대응, 137.5), 고치기 전·고친 뒤 모두 한 스레드로 다시 계산"}
        json.dump({**out, "items": items}, open(OUT / f"{name}_{ds}.json", "w", encoding="utf-8"), ensure_ascii=False)
        summ[ds] = {k: v for k, v in out.items() if k not in ("system", "dataset", "method")}
        print(f"[exact-lawcase] {name} {ds}: R@5 {out['r5_before']:.3f}(한 스레드, 고치기 전) → {out['r5']:.3f} (수정만 {x} / 원래만 {y}, p={p:.4f}); "
              f"원래 저장값(4스레드) R@5 {out['r5_stored']}, 고치기 전 한 스레드와 상위 5가 다른 문항 {diff_st}", flush=True)
    report[name] = summ
    json.dump(report, open(LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    del rag
print("[exact-lawcase] 끝", flush=True)
