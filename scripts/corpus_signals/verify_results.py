# [공개본] 원고 쪽 tools/multi151/verify_results.py 를 저장소 경로로 옮긴 것이다(README 9절, 재현 수준 ②: 복원한 코퍼스와 다시 만든 색인 캐시가 필요). 계산은 같다.
"""실험 쪽 151(금융·법률) 결과(공유 문서 91절)를 원고 쪽에서 다시 계산한다.
읽기만 한다: 실험 쪽 results/track_02/{시스템}_{집합}/predictions.json, cache/track_02/pnw_sweep_finlaw/*.json
실행: python scripts/corpus_signals/verify_results.py [main|diag|h5|admin]
"""
import json, math, sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]   # 저장소 뿌리
RES = EXP / "results/track_02"
HERE = EXP / "data" / "finlaw_ko"   # 복원한 금융·법률 파일(scripts/build_corpora_from_ids.py)
SYS = ["vanillarag", "graphrag-org-fix", "graphrag-4b-fix", "linearrag-org-nnp", "linearrag-new-noun",
       "linearrag-new-comp", "linearrag-new-compsp", "linearrag-new-comp-pnw0.5-prf0.6sent",
       "linearrag-new-gazcomp", "linearrag-new-gazcomp-llm4b", "linearrag-new-gazcomp-llm"]
NAME = {"vanillarag": "Vanilla", "graphrag-org-fix": "31B그래프", "graphrag-4b-fix": "4B그래프", "linearrag-org-nnp": "nnp",
        "linearrag-new-noun": "noun", "linearrag-new-comp": "comp", "linearrag-new-compsp": "compsp",
        "linearrag-new-comp-pnw0.5-prf0.6sent": "comp+조정", "linearrag-new-gazcomp": "PMI",
        "linearrag-new-gazcomp-llm4b": "4B증류", "linearrag-new-gazcomp-llm": "31B증류"}


def load(system, ds):
    # 행정문서 다중 도약(admin_full·admin_hard)은 2026-12-12부터 새 집합(312·87문항, 한 스레드 값, results/track_02/admin2_seq1/)
    if ds in ("admin_full", "admin_hard"):
        p = RES / "admin2_seq1" / f"{system}_{ds.replace('admin_', 'admin2_')}.json"
    else:
        p = RES / f"{system}_{ds}" / "predictions.json"
    rows = json.loads(p.read_text(encoding="utf-8"))
    return {r["id"]: r for r in rows}


def mcnemar(a, b):
    """a, b: 같은 순서의 bool 목록. (b만 틀림 수 = A만 맞음, c = B만 맞음, 차이, CI, 정확 양측 p)"""
    n = len(a)
    x = sum(1 for i, j in zip(a, b) if i and not j)
    y = sum(1 for i, j in zip(a, b) if j and not i)
    m = x + y
    if m == 0:
        p = 1.0
    else:
        k = min(x, y)
        p = min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m)
    d = (x - y) / n
    se = math.sqrt(max(x + y - (x - y) ** 2 / n, 0)) / n
    return x, y, d * 100, (d - 1.96 * se) * 100, (d + 1.96 * se) * 100, p


def fmt(t):
    x, y, d, lo, hi, p = t
    return f"{x}/{y}  {d:+.1f} [{lo:+.1f}, {hi:+.1f}]  p={p:.4f}"


def both(r, sup=None):
    sup = sup or r["supporting"]
    return set(map(str, sup)) <= set(map(str, r["retrieved"]))


def table(prefix="finlaw"):
    print("== 결과표 다시 계산 (GPT-Acc / R@5 / Contain)")
    for s in SYS:
        out = [f"{NAME[s]:10s}"]
        for ds in ("single", "full", "hard"):
            try:
                d = load(s, f"{prefix}_{ds}")
            except FileNotFoundError:
                out.append("   (없음)        "); continue
            n = len(d)
            out.append(f"{ds} n={n} {sum(r['gpt4o'] for r in d.values())/n:.3f} {sum(both(r) for r in d.values())/n:.3f} {sum(r['contain'] for r in d.values())/n:.3f}")
        print(" | ".join(out))


def pair(a, b, ds, key="gpt4o", ids=None, prefix="finlaw"):
    A, B = load(a, f"{prefix}_{ds}"), load(b, f"{prefix}_{ds}")
    ids = sorted(ids if ids is not None else A)
    assert set(A) == set(B)
    if key == "r5":
        va, vb = [both(A[i]) for i in ids], [both(B[i]) for i in ids]
    else:
        va, vb = [bool(A[i][key]) for i in ids], [bool(B[i][key]) for i in ids]
    return sum(va) / len(ids), sum(vb) / len(ids), mcnemar(va, vb)


def show(label, a, b, ds, **kw):
    pa, pb, t = pair(a, b, ds, **kw)
    print(f"  {label:6s} {NAME[a]:8s} 대 {NAME[b]:8s} {ds:6s} {pa:.3f} {pb:.3f}  {fmt(t)}")


F = [("F1", "linearrag-new-comp", "vanillarag", ["full"]), ("F1", "linearrag-new-gazcomp", "vanillarag", ["full"]),
     ("F2", "linearrag-new-compsp", "linearrag-new-comp", ["full", "hard"]), ("F2", "linearrag-new-compsp", "linearrag-new-noun", ["full", "hard"]),
     ("F3", "linearrag-new-comp", "graphrag-org-fix", ["full", "hard"]), ("F3", "linearrag-new-gazcomp", "graphrag-org-fix", ["full", "hard"]),
     ("F3", "linearrag-new-gazcomp", "linearrag-new-gazcomp-llm4b", ["full", "hard"]), ("F3", "linearrag-new-gazcomp", "linearrag-new-gazcomp-llm", ["full", "hard"])]


def main(prefix="finlaw"):
    table(prefix)
    if prefix == "finlaw":
        print("== hard 가 full 을 자른 것과 같은가")
        hq = {q["id"] for q in json.loads((HERE / "questions_multi151_hard.json").read_text(encoding="utf-8"))}
        for s in SYS:
            Fu, H = load(s, "finlaw_full"), load(s, "finlaw_hard")
            diff = sum(1 for i in H if (H[i]["gpt4o"], H[i]["retrieved"], H[i]["prediction"]) != (Fu[i]["gpt4o"], Fu[i]["retrieved"], Fu[i]["prediction"]))
            print(f"  {NAME[s]:10s} hard id 일치={set(H) == hq}  full 과 다른 문항={diff}")
    print("== F1~F3 (GPT-Acc)")
    for lab, a, b, dss in F:
        for ds in dss:
            show(lab, a, b, ds, prefix=prefix)
    print("== 같은 비교, R@5")
    for lab, a, b, dss in F:
        for ds in dss:
            show(lab, a, b, ds, key="r5", prefix=prefix)
    print("== H4: 증류 사전 대 그래프")
    for a in ("linearrag-new-gazcomp-llm4b", "linearrag-new-gazcomp-llm"):
        for b in ("graphrag-org-fix", "graphrag-4b-fix"):
            for ds in ("full", "hard"):
                show("H4", a, b, ds, prefix=prefix)
    print("== H3(나): PMI 대 LLM 네 가지 / 4B 그래프")
    for b in ("graphrag-4b-fix",):
        for ds in ("full", "hard"):
            show("H3나", "linearrag-new-gazcomp", b, ds, prefix=prefix)
    if prefix != "finlaw":
        return
    print("== 단일 도약")
    for lab, a, b, _ in F:
        show(lab, a, b, "single")
    print("== bridge_required 72")
    Q = json.loads((HERE / "questions_multi151_full.json").read_text(encoding="utf-8"))
    br = [q["id"] for q in Q if q["bridge_required"]]
    for lab, a, b, _ in F:
        pa, pb, t = pair(a, b, "full", ids=br)
        print(f"  {lab} {NAME[a]:8s} 대 {NAME[b]:8s} n={len(br)} {pa:.3f} {pb:.3f}  {fmt(t)}")


def diag():
    Q = {q["id"]: q for q in json.loads((HERE / "questions_multi151_full.json").read_text(encoding="utf-8"))}
    hard = [i for i, q in Q.items() if q["hard"]]
    easy = [i for i, q in Q.items() if not q["hard"]]
    print(f"== full 303 = hard {len(hard)} + hard 아님 {len(easy)}: GPT-Acc")
    print(f"  {'':10s} hard   아님   | B찾음 비율  A찾음 비율 | B찾음일 때 정답률  B못찾음일 때 정답률")
    D = {s: load(s, "finlaw_full") for s in SYS}
    for s in SYS:
        d = D[s]
        acc = lambda ids: sum(d[i]["gpt4o"] for i in ids) / max(len(ids), 1)
        hasB = [i for i in Q if str(Q[i]["docs"][1]) in set(map(str, d[i]["retrieved"]))]
        hasA = [i for i in Q if str(Q[i]["docs"][0]) in set(map(str, d[i]["retrieved"]))]
        noB = [i for i in Q if i not in set(hasB)]
        print(f"  {NAME[s]:10s} {acc(hard):.3f}  {acc(easy):.3f} | {len(hasB)/303:.3f}  {len(hasA)/303:.3f} | {acc(hasB):.3f} (n={len(hasB)})  {acc(noB):.3f} (n={len(noB)})")
    print("== hard 아님 199문항에서의 F1·F3 비교")
    for lab, a, b, _ in F:
        pa, pb, t = pair(a, b, "full", ids=easy)
        print(f"  {lab} {NAME[a]:8s} 대 {NAME[b]:8s} {pa:.3f} {pb:.3f}  {fmt(t)}")
    print("== 그래프: 벡터 검색으로 넘어간 문항과 아닌 문항")
    for s in ("graphrag-org-fix", "graphrag-4b-fix"):
        d = D[s]
        fb = [i for i in d if d[i].get("mode") == "dense_fallback"]
        pp = [i for i in d if d[i].get("mode") != "dense_fallback"]
        for lab, ids in (("넘어감", fb), ("그래프 탐색", pp)):
            h = sum(1 for i in ids if Q[i]["hard"])
            print(f"  {NAME[s]:9s} {lab:6s} n={len(ids):3d} (그중 hard {h:3d})  그래프 {sum(d[i]['gpt4o'] for i in ids)/len(ids):.3f}  Vanilla {sum(D['vanillarag'][i]['gpt4o'] for i in ids)/len(ids):.3f}  comp {sum(D['linearrag-new-comp'][i]['gpt4o'] for i in ids)/len(ids):.3f}  PMI {sum(D['linearrag-new-gazcomp'][i]['gpt4o'] for i in ids)/len(ids):.3f}")
    print("== 뽑은 방식(sampled_from)별 GPT-Acc")
    groups = {}
    for i, q in Q.items():
        groups.setdefault(q["sampled_from"], []).append(i)
    for g, ids in groups.items():
        print(f"  {g} n={len(ids)} hard={sum(Q[i]['hard'] for i in ids)}: " + "  ".join(f"{NAME[s]} {sum(D[s][i]['gpt4o'] for i in ids)/len(ids):.3f}" for s in SYS))
    print("== 검색 조정(계수 0.5 + PRF) 대 그래프·Vanilla (탐색)")
    for b in ("vanillarag", "graphrag-org-fix", "linearrag-new-comp"):
        for ds in ("full", "hard"):
            show("조정", "linearrag-new-comp-pnw0.5-prf0.6sent", b, ds)
    print("== 그래프 대 Vanilla (탐색)")
    for a in ("graphrag-org-fix", "graphrag-4b-fix", "linearrag-new-gazcomp-llm", "linearrag-new-compsp"):
        for ds in ("full", "single"):
            show("탐색", a, "vanillarag", ds)


def h5():
    C = EXP / "results/track_02/pnw_sweep_finlaw"
    QF = {q["id"]: q for q in json.loads((HERE / "questions_multi151_full.json").read_text(encoding="utf-8"))}
    QS = {q["id"]: q for q in json.loads((HERE / "questions_single151.json").read_text(encoding="utf-8"))}
    van = load("vanillarag", "finlaw_single")
    vs = {i: both(van[i]) for i in van}
    hard = [i for i in QF if QF[i]["hard"]]
    pn = ["0", "0.02", "0.05", "0.1", "0.2", "0.3", "0.5", "0.7", "1.0", "2.0", "5.0"]
    for ser in ("comp", "noun", "gazcomp", "gazcomp_llm4b", "gazcomp_llm", "compsp", "comp_prf", "gazcomp_llm4b_prf"):
        Fu = json.loads((C / f"{ser}_finlaw_full.json").read_text(encoding="utf-8"))["top5"]
        Si = json.loads((C / f"{ser}_finlaw_single.json").read_text(encoding="utf-8"))["top5"]
        keys = list(Fu)
        hit = lambda T, Qs, k, i: set(map(str, Qs[i]["docs"])) <= set(map(str, T[k][i]))
        ids, sids = sorted(QF), sorted(QS)
        cur = {k: sum(hit(Fu, QF, k, i) for i in ids) / len(ids) for k in keys}
        best = max(keys, key=lambda k: (round(cur[k], 6), -keys.index(k)))
        base = "0.05" if "0.05" in keys else keys[2]
        v = lambda T, Qs, k, L: [hit(T, Qs, k, i) for i in L]
        t1 = mcnemar(v(Si, QS, best, sids), v(Si, QS, base, sids))
        t2 = mcnemar(v(Si, QS, best, sids), [vs[i] for i in sids])
        t3a = mcnemar(v(Fu, QF, keys[-2], ids), v(Fu, QF, best, ids))
        t3b = mcnemar(v(Fu, QF, keys[-1], ids), v(Fu, QF, best, ids))
        t4f = mcnemar(v(Fu, QF, best, ids), v(Fu, QF, base, ids))
        t4h = mcnemar(v(Fu, QF, best, hard), v(Fu, QF, base, hard))
        print(f"{ser:18s} full 최고 계수={best} ({cur[best]:.3f})  키={keys[:3]}..")
        print(f"   ① {fmt(t1)}\n   ② {fmt(t2)}\n   ③ 2.0: {fmt(t3a)}\n   ③ 5.0: {fmt(t3b)}\n   ④ full: {fmt(t4f)}\n   ④ hard: {fmt(t4h)}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "main"
    {"main": main, "diag": diag, "h5": h5, "admin": lambda: main("admin")}[mode]()
