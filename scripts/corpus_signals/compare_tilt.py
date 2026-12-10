# [공개본] 원고 쪽 tools/multi151/compare_tilt.py 를 저장소 경로로 옮긴 것이다(README 9절, 재현 수준 ②: 복원한 코퍼스와 다시 만든 색인 캐시가 필요). 계산은 같다.
"""질문이 문단 A 쪽으로 기운 정도(질문 엔티티 가운데 A에 있는 수 − B에 있는 수)에 따라
밀집 검색이 찾은 문단 B를 LinearRAG·그래프가 잃는 비율을 본다(읽기만, 탐색). 실행: python scripts/corpus_signals/compare_tilt.py"""
import statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_results import load, NAME
from compare_corpora import data, ent_index, norm

pool = []
for name in ("admin", "finlaw"):
    P, Q = data(name)
    p2e = ent_index(name, "comp")
    df = set()
    for es in p2e.values():
        df.update(norm(e) for e in es if len(e) >= 2)
    for q in Q:
        s = norm(q["question"])
        subs = {s[i:j] for i in range(len(s)) for j in range(i + 2, min(len(s), i + 25) + 1)}
        es = [e for e in subs if e in df]
        ea, eb = ({norm(e) for e in p2e.get(d, [])} for d in q["docs"])
        q["nA"], q["nB"] = sum(e in ea for e in es), sum(e in eb for e in es)
        q["tilt"] = q["nA"] - q["nB"]
    easy = [q for q in Q if not q["hard"]]
    print(f"\n===== {name}: 질문 엔티티 수 A {st.mean(q['nA'] for q in Q):.1f}, B {st.mean(q['nB'] for q in Q):.1f}, A − B 사분위 {sorted(q['tilt'] for q in Q)[len(Q)//4]} / {st.median(q['tilt'] for q in Q)} / {sorted(q['tilt'] for q in Q)[3*len(Q)//4]}")
    R = {s: load(s, f"{name}_full") for s in ("graphrag-org-fix", "linearrag-new-comp", "linearrag-new-compsp", "linearrag-new-gazcomp", "linearrag-new-noun")}
    lost = lambda s, q: q["docs"][1] not in set(map(str, R[s][q["id"]]["retrieved"]))
    for lab, f in (("A − B 가 0 이하", lambda t: t <= 0), ("1~3", lambda t: 1 <= t <= 3), ("4 이상", lambda t: t >= 4)):
        qs = [q for q in easy if f(q["tilt"])]
        print(f"  {lab:12s} n={len(qs):3d} 밀집 검색이 찾은 B를 잃는 비율: " + "  ".join(f"{NAME[s]} {sum(lost(s, q) for q in qs)/max(len(qs),1):.2f}" for s in R))
    hard = [q for q in Q if q["hard"]]
    for lab, f in (("A − B 가 0 이하", lambda t: t <= 0), ("1~3", lambda t: 1 <= t <= 3), ("4 이상", lambda t: t >= 4)):
        qs = [q for q in hard if f(q["tilt"])]
        print(f"  hard {lab:10s} n={len(qs):3d} B를 새로 찾는 비율: " + "  ".join(f"{NAME[s]} {sum(not lost(s, q) for q in qs)/max(len(qs),1):.2f}" for s in R))
    for q in easy:
        pool.append((name, q["tilt"], {s: lost(s, q) for s in R}))

print("\n===== 두 코퍼스를 합쳐 같은 기울기 구간끼리 비교 (comp 가 B를 잃는 비율)")
for lab, f in (("A − B 가 0 이하", lambda t: t <= 0), ("1~3", lambda t: 1 <= t <= 3), ("4 이상", lambda t: t >= 4)):
    row = []
    for name in ("admin", "finlaw"):
        xs = [l for n, t, l in pool if n == name and f(t)]
        row.append(f"{name} {sum(x['linearrag-new-comp'] for x in xs)/max(len(xs),1):.2f} (n={len(xs)})")
    print(f"  {lab:12s} " + " | ".join(row))
