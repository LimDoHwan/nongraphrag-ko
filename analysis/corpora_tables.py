"""원고 제4장 제6절 <표 27>·<표 28>(시스템별 성능), <표 29>~<표 32>(H1, H2 (가)·(나), H3 (가)와 증류 사전 대 그래프),
제6절 4항의 (나) 비교의 값을 결과 파일에서 낸다(읽기만). 원고 쪽 tools/ms33/gen_tables.py 를 저장소 경로로 옮긴 것이다(README 9절).
실행: cd analysis && python corpora_tables.py   (출력이 원고 쪽 out_tables.txt 와 같아야 한다)
판례 hard는 행정문서·금융·법률과 같은 정의(밀집 검색 상위 5에 판례 B 없음, 260문항)로 다중 도약 결과에서 자른다.
2026-12-12: 끝에 행정문서(새 다중 도약 집합 312·87문항, 한 스레드 값) 블록을 더했다(<표 30>의 admin full 행과 세 코퍼스의 hard 비교). 앞의 출력은 그대로다."""
import json
from corpora_common import ROOT as EXP, RES, RT, mcnemar
SYS = [("vanillarag", "Vanilla RAG"), ("graphrag-org-fix", "HippoRAG2 (31B)"), ("graphrag-4b-fix", "HippoRAG2 (4B)"),
       ("linearrag-org-nnp", "nnp"), ("linearrag-new-noun", "noun"), ("linearrag-new-comp", "comp"), ("linearrag-new-compsp", "compsp"),
       ("linearrag-new-comp-pnw0.5-prf0.6sent", "comp+조정"), ("linearrag-new-gazcomp", "통계 사전"),
       ("linearrag-new-gazcomp-llm4b", "4B 증류"), ("linearrag-new-gazcomp-llm", "31B 증류")]
N = dict(SYS); N.update({"graphrag-31bnocase-fix": "31B 그래프(사건번호 지움)", "graphrag-4bnocase-fix": "4B 그래프(사건번호 지움)",
                         "linearrag-explore-compcase": "comp+사건번호", "linearrag-explore-compspcase": "compsp+사건번호"})


def pred(s, ds):
    return {str(r["id"]): r for r in json.loads((RES / f"{s}_{ds}" / "predictions.json").read_text(encoding="utf-8"))}


def gold(path):
    return {str(q["id"]): q for q in json.loads((EXP / path).read_text(encoding="utf-8"))}


def r5(r, q):
    sup = q.get("supporting_facts") or q.get("docs")
    return set(map(str, sup)) <= set(map(str, r["retrieved"][:5]))


def ret(s, ds):
    return {str(x["id"]): bool(x["r5"]) for x in json.loads((RT / f"{s}_{ds}.json").read_text(encoding="utf-8"))["items"]}


def ft(t):
    x, y, d, lo, hi, p = t
    ps = "< .001" if p < .001 else f"{p:.3f}".lstrip("0") if p < .9995 else "1"
    return f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}] ({x}/{y}, p {ps})"


def cmp(A, B, ids):
    return ft(mcnemar([A[i] for i in ids], [B[i] for i in ids]))


# ---------- 판례
QM = gold("data/law_ko/questions_law_multi.json"); QS = gold("data/law_ko/questions_law_single_ids.json")   # 단일 도약은 질문 문장 없는 ID 파일(정답 문서만 씀)
VM = pred("vanillarag", "law_multi")
H260 = sorted(i for i, q in QM.items() if str(q["docs"][1]) not in set(map(str, VM[i]["retrieved"][:5])))
H280 = sorted(i for i in QM if not set(map(str, QM[i]["supporting_facts"])) <= set(map(str, VM[i]["retrieved"][:5])))   # 실험 쪽 정의(두 판례를 다 찾지 못함). 공개본에는 파일이 없어 같은 정의로 센다
MI, SI = sorted(QM), sorted(QS)
print("판례: 단일", len(SI), "다중", len(MI), "hard260", len(H260), "hard280", len(H280), "둘의 교집합", len(set(H260) & set(H280)))
acc, rr = {}, {}
LAWSYS = [s for s, _ in SYS] + ["graphrag-31bnocase-fix", "graphrag-4bnocase-fix"]
print("\n[판례 개관] 시스템 | 단일 GPT-Acc R@5 | 다중 GPT-Acc R@5 | hard260 GPT-Acc R@5")
for s in LAWSYS:
    ps, pm = pred(s, "law_single"), pred(s, "law_multi")
    acc[s] = {"s": {i: bool(ps[i]["gpt4o"]) for i in SI}, "m": {i: bool(pm[i]["gpt4o"]) for i in MI}}
    rr[s] = {"s": {i: r5(ps[i], QS[i]) for i in SI}, "m": {i: r5(pm[i], QM[i]) for i in MI}}
    m = lambda d, ids: sum(d[i] for i in ids) / len(ids)  # noqa: E731
    print(f"| {N[s]} | {m(acc[s]['s'], SI):.3f} | {m(rr[s]['s'], SI):.3f} | {m(acc[s]['m'], MI):.3f} | {m(rr[s]['m'], MI):.3f} | {m(acc[s]['m'], H260):.3f} | {m(rr[s]['m'], H260):.3f} |")
for s in ("linearrag-explore-compcase", "linearrag-explore-compspcase"):
    rr[s] = {"s": ret(f"law_{s}", "law_single"), "m": ret(f"law_{s}", "law_multi")}
    m = lambda d, ids: sum(d[i] for i in ids) / len(ids)  # noqa: E731
    print(f"| {N[s]} | — | {m(rr[s]['s'], SI):.3f} | — | {m(rr[s]['m'], MI):.3f} | — | {m(rr[s]['m'], H260):.3f} |")
# 검색 결과 파일의 r5와 predictions의 retrieved가 같은지
for s in ("linearrag-new-comp", "vanillarag", "graphrag-org-fix"):
    a = ret(f"law_{s}", "law_multi"); print("  r5 일치", s, sum(a[i] == rr[s]["m"][i] for i in MI), "/", len(MI))

V, G31, G4, C, CS, NO, PMI, D31, D4, TU, NNP = ("vanillarag", "graphrag-org-fix", "graphrag-4b-fix", "linearrag-new-comp", "linearrag-new-compsp", "linearrag-new-noun",
                                                 "linearrag-new-gazcomp", "linearrag-new-gazcomp-llm", "linearrag-new-gazcomp-llm4b", "linearrag-new-comp-pnw0.5-prf0.6sent", "linearrag-org-nnp")
SETS = (("단일", "s", SI), ("다중", "m", MI), ("hard260", "m", H260))


def block(title, pairs, metric, sets=SETS):
    print(f"\n[{title}] ({'GPT-Acc' if metric is acc else 'R@5'}, 앞 − 뒤)")
    for a, b in pairs:
        for lab, k, ids in sets:
            A, B = metric[a][k], metric[b][k]
            print(f"  {N[a]} 대 {N[b]} | {lab} | {sum(A[i] for i in ids)/len(ids):.3f} | {sum(B[i] for i in ids)/len(ids):.3f} | {cmp(A, B, ids)}")


block("판례 H1", [(C, V), (PMI, V), (CS, V), (TU, V), (NNP, V)], acc)
block("판례 H1 검색", [(C, V), (PMI, V), (CS, V)], rr)
block("판례 H2 규칙", [(C, NO), (CS, C), (CS, NO)], acc)
block("판례 H2 규칙 검색", [(C, NO), (CS, C), (CS, NO)], rr)
block("판례 사건번호 규칙", [("linearrag-explore-compcase", C), ("linearrag-explore-compspcase", CS), ("linearrag-explore-compcase", V), ("linearrag-explore-compspcase", V)], rr)
block("판례 그래프 사건번호 대조", [(G4, "graphrag-4bnocase-fix"), (G31, "graphrag-31bnocase-fix")], rr)
block("판례 그래프 사건번호 대조", [(G4, "graphrag-4bnocase-fix"), (G31, "graphrag-31bnocase-fix")], acc)
block("판례 H3 (가)", [(C, G31), (PMI, G31), (PMI, D4), (PMI, D31), (C, G4), (PMI, G4)], acc)
block("판례 H3 (가) 검색", [(C, G31), (PMI, G31), (C, G4), (PMI, G4)], rr)
block("판례 그래프 대 밀집", [(G31, V), (G4, V), (D31, V), (D4, V)], acc)
block("판례 그래프 대 밀집 검색", [(G31, V), (G4, V)], rr)
block("판례 증류 대 그래프", [(D31, G31), (D4, G31), (D31, G4), (D4, G4)], acc)
for lab, k, ids in SETS:
    cand = max((NNP, NO, C, PMI), key=lambda s: (sum(acc[s][k][i] for i in ids), -[NNP, NO, C, PMI].index(s)))
    print(f"  최고 호출 0회 후보 {lab}: {N[cand]}", " | ".join(f"{N[l]} {cmp(acc[l][k], acc[cand][k], ids)}" for l in (G31, G4, D31, D4)))

# ---------- 금융·법률
FQ = {"s": gold("data/finlaw_ko/questions_single151_ids.json"), "f": gold("data/finlaw_ko/questions_multi151_full.json")}   # 단일 도약은 ID 파일
FS, FF = sorted(FQ["s"]), sorted(FQ["f"]); FH = sorted(i for i in FF if FQ["f"][i].get("hard"))
print("\n금융·법률: 단일", len(FS), "full", len(FF), "hard", len(FH))
fa, fr = {}, {}
print("[금융·법률 개관] 시스템 | 단일 GPT-Acc R@5 | full GPT-Acc R@5 | hard GPT-Acc R@5")
for s, nm in SYS:
    ps, pf = pred(s, "finlaw_single"), pred(s, "finlaw_full")
    fa[s] = {"s": {i: bool(ps[i]["gpt4o"]) for i in FS}, "m": {i: bool(pf[i]["gpt4o"]) for i in FF}}
    fr[s] = {"s": {i: r5(ps[i], FQ["s"][i]) for i in FS}, "m": {i: r5(pf[i], FQ["f"][i]) for i in FF}}
    m = lambda d, ids: sum(d[i] for i in ids) / len(ids)  # noqa: E731
    print(f"| {nm} | {m(fa[s]['s'], FS):.3f} | {m(fr[s]['s'], FS):.3f} | {m(fa[s]['m'], FF):.3f} | {m(fr[s]['m'], FF):.3f} | {m(fa[s]['m'], FH):.3f} | {m(fr[s]['m'], FH):.3f} |")
FSETS = (("단일", "s", FS), ("full", "m", FF), ("hard", "m", FH))
acc_, rr_ = acc, rr
acc, rr = fa, fr
block("금융·법률 H1", [(C, V), (PMI, V), (CS, V), (G31, V), (G4, V), (D31, V)], acc, FSETS)
block("금융·법률 H1 검색", [(C, V), (PMI, V), (G31, V)], rr, FSETS)
block("금융·법률 H2", [(C, NO), (CS, C), (CS, NO)], acc, FSETS)
block("금융·법률 H3 (가)", [(C, G31), (PMI, G31), (PMI, D4), (PMI, D31), (C, G4), (PMI, G4), (CS, G31), (TU, G31)], acc, FSETS)
block("금융·법률 H3 (가) 검색", [(C, G31), (PMI, G31)], rr, FSETS)
block("금융·법률 증류 대 그래프", [(D31, G31), (D4, G31), (D31, G4), (D4, G4)], acc, FSETS)
for lab, k, ids in FSETS:
    cand = max((NNP, NO, C, PMI), key=lambda s: (sum(acc[s][k][i] for i in ids), -[NNP, NO, C, PMI].index(s)))
    print(f"  최고 호출 0회 후보 {lab}: {N[cand]}", " | ".join(f"{N[l]} {cmp(acc[l][k], acc[cand][k], ids)}" for l in (G31, G4, D31, D4)))

# ---------- 행정문서 (2026-12-12 추가, 공유 문서 132절: <표 30>의 admin full 행과 hard 비교, <표 29>·<표 32> 꼴의 비교를 같은 형식으로)
# admin full·hard 는 새 다중 도약 집합(312·87문항, 한 스레드 값, results/track_02/admin2_seq1/), hard 는 full 의 결과에서 자른다
from corpora_common import pred as pred_admin   # noqa: E402
AF = sorted(pred_admin("vanillarag", "admin_full")); AH = sorted(pred_admin("vanillarag", "admin_hard")); AS = sorted(pred("vanillarag", "admin_single"))
print("\n행정문서: single", len(AS), "full", len(AF), "hard", len(AH))
aa, ar = {}, {}
print("[행정문서 개관] 시스템 | single GPT-Acc R@5 | full GPT-Acc R@5 | hard GPT-Acc R@5")
for s, nm in SYS:
    ps, pf = pred(s, "admin_single"), pred_admin(s, "admin_full")
    assert all(pf[i] == x for i, x in pred_admin(s, "admin_hard").items())
    aa[s] = {"s": {i: bool(ps[i]["gpt4o"]) for i in AS}, "m": {i: bool(pf[i]["gpt4o"]) for i in AF}}
    ar[s] = {"s": {i: set(map(str, ps[i]["supporting"])) <= set(map(str, ps[i]["retrieved"][:5])) for i in AS},
             "m": {i: set(map(str, pf[i]["supporting"])) <= set(map(str, pf[i]["retrieved"][:5])) for i in AF}}
    m = lambda d, ids: sum(d[i] for i in ids) / len(ids)  # noqa: E731
    print(f"| {nm} | {m(aa[s]['s'], AS):.3f} | {m(ar[s]['s'], AS):.3f} | {m(aa[s]['m'], AF):.3f} | {m(ar[s]['m'], AF):.3f} | {m(aa[s]['m'], AH):.3f} | {m(ar[s]['m'], AH):.3f} |")
ASETS = (("single", "s", AS), ("full", "m", AF), ("hard", "m", AH))
acc, rr = aa, ar
block("행정문서 H1", [(C, V), (PMI, V), (CS, V), (G31, V), (G4, V), (D31, V)], acc, ASETS)
block("행정문서 H1 검색", [(C, V), (PMI, V), (G31, V)], rr, ASETS)
block("행정문서 H2", [(C, NO), (CS, C), (CS, NO)], acc, ASETS)
block("행정문서 H3 (가)", [(C, G31), (PMI, G31), (PMI, D4), (PMI, D31), (C, G4), (PMI, G4), (CS, G31), (TU, G31)], acc, ASETS)
block("행정문서 H3 (가) 검색", [(C, G31), (PMI, G31)], rr, ASETS)
block("행정문서 증류 대 그래프", [(D31, G31), (D4, G31), (D31, G4), (D4, G4)], acc, ASETS)
for lab, k, ids in ASETS:
    cand = max((NNP, NO, C, PMI), key=lambda s: (sum(acc[s][k][i] for i in ids), -[NNP, NO, C, PMI].index(s)))
    print(f"  최고 호출 0회 후보 {lab}: {N[cand]}", " | ".join(f"{N[l]} {cmp(acc[l][k], acc[cand][k], ids)}" for l in (G31, G4, D31, D4)))
