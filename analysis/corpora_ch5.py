"""원고 제6절 4항의 구축 모델 규모(31B 대 4B: 그래프, 증류 사전)와 제5장의 일곱 집합 격차(집합별 최고 정답률과의 차이)를 낸다(읽기만).
원고 쪽 tools/ms33/check_ch5.py 를 저장소 경로로 옮긴 것이다(README 9절). 판례 hard 는 260문항 정의. 실행: cd analysis && python corpora_ch5.py"""
import json
from corpora_common import ROOT as EXP, RES, mcnemar
def acc(s, ds): return {str(r["id"]): bool(r["gpt4o"]) for r in json.loads((RES / f"{s}_{ds}" / "predictions.json").read_text(encoding="utf-8"))}
QM = {str(q["id"]): q for q in json.loads((EXP / "data/law_ko/questions_law_multi.json").read_text(encoding="utf-8"))}
VM = {str(r["id"]): r for r in json.loads((RES / "vanillarag_law_multi/predictions.json").read_text(encoding="utf-8"))}
H260 = sorted(i for i, q in QM.items() if str(q["docs"][1]) not in set(map(str, VM[i]["retrieved"][:5])))
SYS = {"Vanilla": "vanillarag", "31B그래프": "graphrag-org-fix", "4B그래프": "graphrag-4b-fix", "nnp": "linearrag-org-nnp", "noun": "linearrag-new-noun", "comp": "linearrag-new-comp",
       "PMI": "linearrag-new-gazcomp", "31B증류": "linearrag-new-gazcomp-llm", "4B증류": "linearrag-new-gazcomp-llm4b", "조정": "linearrag-new-comp-pnw0.5-prf0.6sent", "compsp": "linearrag-new-compsp"}
SETS = {"wiki": ("wiki_ko", None), "admin full": ("admin_full", None), "admin hard": ("admin_hard", None), "finlaw full": ("finlaw_full", None), "finlaw hard": ("finlaw_hard", None), "law multi": ("law_multi", None), "law hard": ("law_multi", H260)}
tab = {}
for nm, (ds, ids) in SETS.items():
    for k, s in SYS.items():
        d = ds
        if ds == "wiki_ko" and s.startswith("linearrag"): d = "wiki_ko_v2"
        try: A = acc(s, d)
        except FileNotFoundError: continue
        L = ids or sorted(A); tab[(nm, k)] = sum(A[i] for i in L) / len(L)
ten = [k for k in SYS if k != "compsp"]
print("집합별 최고(10개 시스템):", {nm: max((tab[(nm, k)], k) for k in ten if (nm, k) in tab) for nm in SETS})
for k in SYS:
    gaps = {nm: round(100 * (max(tab[(nm, j)] for j in ten if (nm, j) in tab) - tab[(nm, k)]), 1) for nm in SETS if (nm, k) in tab}
    print(f"{k:8s} 최대 격차 {max(gaps.values()):5.1f}", gaps)
def ft(t):
    x, y, d, lo, hi, p = t; return f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}] ({x}/{y}, p={p:.4f})"
for ds, ids, lab in (("finlaw_full", None, "finlaw full"), ("finlaw_hard", None, "finlaw hard"), ("law_multi", None, "law multi"), ("law_multi", H260, "law hard"), ("law_single", None, "law single"), ("finlaw_single", None, "finlaw single")):
    A, B = acc("graphrag-org-fix", ds), acc("graphrag-4b-fix", ds); L = ids or sorted(A)
    print("31B 그래프 대 4B 그래프", lab, ft(mcnemar([A[i] for i in L], [B[i] for i in L])))
    A, B = acc("linearrag-new-gazcomp-llm", ds), acc("linearrag-new-gazcomp-llm4b", ds)
    print("31B 증류 대 4B 증류    ", lab, ft(mcnemar([A[i] for i in L], [B[i] for i in L])))
