"""원고 41단계 부록 A 제4절 <표 42>(39·40단계 제4장 제6절 <표 33>), 부록 D 제2절의 계열별 판정(원고 33단계 부록 F <표 95>·<표 96>, 34단계에서 원고에서 빠진 표): 세 코퍼스(행정문서, 금융·법률, 판례)의 문단 가중 계수 탐색 분석(39·40단계까지의 H4)을 같은 규칙으로 다시 센다(읽기만). 2026-12-14 연결 규칙 보정 뒤 값.
원고 쪽 tools/ms33/h4_three.py 를 저장소 경로로 옮긴 것이다(README 9절). 행정문서는 2026-12-12부터 새 다중 도약 집합(312·87문항)의 한 스레드 계수 시험
(results/track_02/pnw_sweep_admin2_seq1/, admin single 은 pnw_sweep_seq1/), 금융·법률·판례는 pnw_sweep_finlaw/·pnw_sweep_law/.
규칙(원고 제3장 제5절): 최고점 = 다중 도약 혼합 집합 R@5 최고(동률이면 작은 값). ① 최고점 단일 대 0.05, ② 최고점 단일 대 Vanilla,
③ 2.0·5.0에서 혼합 또는 hard가 각 곡선의 정점 대비 유의하게 낮은가(정점이 기본값 이하인 곡선은 쓰지 않음), ④ 최고점 대 0.05의 혼합·hard.
판례 hard는 같은 정의(260)로 다중 도약에서 자른다. 실행: cd analysis && python corpora_h4.py   (출력이 원고 쪽 out_h4.txt 와 같아야 한다)"""
import json
from pathlib import Path
from corpora_common import ROOT as EXP, RES, mcnemar, pred
C = RES   # 계수 시험 파일: 실험 때는 cache/track_02/pnw_sweep*, 저장소는 results/track_02/pnw_sweep*
SER = [("comp", "comp"), ("noun", "noun"), ("gazcomp", "gazcomp(PMI)"), ("gazcomp_llm4b", "4B 증류"), ("gazcomp_llm", "31B 증류"),
       ("compsp", "compsp"), ("comp_prf", "comp+PRF(문장)"), ("gazcomp_llm4b_prf", "4B 증류+PRF(문장)")]
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))  # noqa: E731


def sweep(c, key, ds):
    """계수 시험 파일의 문항별 상위 5. 행정문서는 한 스레드 계수 시험(2026-12-12)"""
    if c["folder"] == "pnw_sweep":
        folder, name = ("pnw_sweep_seq1", ds) if ds == "admin_single" else ("pnw_sweep_admin2_seq1", ds.replace("admin_", "admin2_"))
        return J(C / folder / f"{key}_{name}.json")["top5"]
    return J(C / c["folder"] / f"{key}_{ds}.json")["top5"]


def sup(r):
    return set(map(str, r.get("supporting") or []))


CORP = {}
# 행정문서: 정답 문서는 Vanilla predictions의 supporting
for name, folder, sets, vs in (("행정문서", "pnw_sweep", ("admin_single", "admin_full", "admin_hard"), "admin_single"),
                               ("금융·법률", "pnw_sweep_finlaw", ("finlaw_single", "finlaw_full", "finlaw_hard"), "finlaw_single")):
    g = {}
    for ds in sets:
        P = pred("vanillarag", ds); g[ds] = {i: sup(P[i]) for i in P}
    PV = pred("vanillarag", vs)
    CORP[name] = dict(folder=folder, single=sets[0], full=sets[1], hard=sets[2], gold=g, hard_ids=None,
                      van={i: sup(PV[i]) <= set(map(str, PV[i]["retrieved"][:5])) for i in PV})
QM = {str(q["id"]): q for q in J(EXP / "data/law_ko/questions_law_multi.json")}; QS = {str(q["id"]): q for q in J(EXP / "data/law_ko/questions_law_single_ids.json")}   # 단일 도약은 ID 파일
VM = pred("vanillarag", "law_multi"); VS = pred("vanillarag", "law_single")
H260 = sorted(i for i, q in QM.items() if str(q["docs"][1]) not in set(map(str, VM[i]["retrieved"][:5])))
CORP["판례"] = dict(folder="pnw_sweep_law", single="law_single", full="law_multi", hard=None,
                    gold={"law_single": {i: set(map(str, q["supporting_facts"])) for i, q in QS.items()}, "law_multi": {i: set(map(str, q["supporting_facts"])) for i, q in QM.items()}},
                    hard_ids=H260, van={i: set(map(str, QS[i]["supporting_facts"])) <= set(map(str, VS[i]["retrieved"][:5])) for i in QS})


def f(t):
    x, y, d, lo, hi, p = t
    return f"{d:+.1f} ({'< .001' if p < .001 else f'{p:.3f}'.lstrip('0')})", p, d


for name, c in CORP.items():
    print(f"\n===== {name}: Vanilla 단일 R@5 {sum(c['van'].values()) / len(c['van']):.3f}")
    print("| 계열 | 최고 계수 | 단일 0.05 → 최고점 | ① 최고점 대 0.05 | ② 최고점 대 Vanilla | ③ 2.0 / 5.0 대 정점 (혼합) | ③ 2.0 / 5.0 대 정점 (hard, 정점) | ④ 혼합 / hard 최고점 대 0.05 |")
    cnt = dict(c1=0, c2low=0, c2high=0, c2lowsig=0, c3any=0, c3both=0, c3_20=0, c3_50=0, c4rej=0)
    for key, nm in SER:
        T = {}
        for part in ("single", "full"):
            ds = c[part]; top = sweep(c, key, ds); g = c["gold"][ds]; ids = sorted(g)
            T[part] = (ids, {p: {i: g[i] <= set(map(str, top[p][i])) for i in ids} for p in top})
        if c["hard"]:
            ds = c["hard"]; top = sweep(c, key, ds); g = c["gold"][ds]; ids = sorted(g)
            T["hard"] = (ids, {p: {i: g[i] <= set(map(str, top[p][i])) for i in ids} for p in top})
        else:
            T["hard"] = (c["hard_ids"], T["full"][1])
        pn = sorted(T["full"][1], key=float)
        rate = lambda part, p: sum(T[part][1][p][i] for i in T[part][0]) / len(T[part][0])  # noqa: E731
        v = lambda part, p: [T[part][1][p][i] for i in T[part][0]]  # noqa: E731
        pk = lambda part: min((p for p in pn if abs(rate(part, p) - max(rate(part, q) for q in pn)) < 1e-12), key=float)  # noqa: E731
        best, fpk, hpk = pk("full"), pk("full"), pk("hard")
        s1, p1, d1 = f(mcnemar(v("single", best), v("single", "0.05")))
        s2, p2, d2 = f(mcnemar(v("single", best), [c["van"][i] for i in T["single"][0]]))
        r3 = {}
        for part, peak in (("full", fpk), ("hard", hpk)):
            for h in ("2.0", "5.0"):
                r3[(part, h)] = f(mcnemar(v(part, h), v(part, peak))) if float(peak) > 0.05 else ("—", 1.0, 0.0)
        sig = lambda h: any(r3[(part, h)][1] < .05 and r3[(part, h)][2] < 0 for part in ("full", "hard"))  # noqa: E731
        s4f, p4f, d4f = f(mcnemar(v("full", best), v("full", "0.05"))); s4h, p4h, d4h = f(mcnemar(v("hard", best), v("hard", "0.05")))
        cnt["c1"] += p1 < .05 and d1 > 0; cnt["c2lowsig"] += p2 < .05 and d2 < 0; cnt["c2high"] += p2 < .05 and d2 > 0
        cnt["c3_20"] += sig("2.0"); cnt["c3_50"] += sig("5.0"); cnt["c3any"] += sig("2.0") or sig("5.0"); cnt["c3both"] += sig("2.0") and sig("5.0")
        cnt["c4rej"] += (p4f < .05 and d4f < 0) or (p4h < .05 and d4h < 0)
        print(f"| {nm} | {best} | {rate('single', '0.05'):.3f} → {rate('single', best):.3f} | {s1} | {s2} | {r3[('full', '2.0')][0]} / {r3[('full', '5.0')][0]} | {r3[('hard', '2.0')][0]} / {r3[('hard', '5.0')][0]} (정점 {hpk}) | {s4f} / {s4h} |")
    print("  집계:", cnt, "| full 정점 범위는 위 표 참조")
