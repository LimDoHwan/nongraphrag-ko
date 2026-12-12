# [공개본] 원고 쪽 tools/multi151/compare_mech.py 를 저장소 경로로 옮긴 것이다(README 9절, 재현 수준 ②: 복원한 코퍼스와 다시 만든 색인 캐시가 필요). 계산은 같다.
# 2026-12-11(공유 문서 112절): 1)에 그래프 노드 기준(g31노드·g4노드, compare_corpora.graph_nodes)의 줄을 더했다. 원고 제4장 제6절 6항의 47%·41% 대 19%·20%는 이 줄이다.
# 원래의 g31·g4(사실의 주어·목적어, 공백 삭제)와 g31c(품은 것까지) 줄은 그대로 둔다.
"""두 코퍼스 차이의 기제 확인(읽기만, 탐색).
1) hard 문항에서 다리가 두 문단 모두의 엔티티(그래프는 사실의 주어·목적어)로 잡혔는지에 따른 문단 B 검색률
2) 밀집 검색이 문단 B를 찾은 문항에서 B의 순위 분포와, 순위별로 LinearRAG·그래프가 B를 잃는 비율
3) LinearRAG(comp)가 B를 잃은 문항에서 B 대신 들어온 문단과 B가 질문 엔티티를 몇 개 갖는지
실행: python scripts/corpus_signals/compare_mech.py"""
import json, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_results import EXP, load, NAME
from compare_corpora import data, ent_index, norm, J, C, CK, graph_nodes, norm_node

for name in ("admin", "finlaw"):
    P, Q = data(name)
    order = {p["id"]: i for i, p in enumerate(P)}
    print(f"\n===================== {name}")
    V = load("vanillarag", f"{name}_full")
    has = lambda R, q, k: q["docs"][k] in set(map(str, R[q["id"]]["retrieved"]))

    # 1) 다리 포착과 hard 문항의 문단 B 검색
    caps = {}
    for m in ("comp", "compsp", "gazcomp"):
        p2e = ent_index(name, m)
        E = {d: {norm(e) for e in p2e.get(d, [])} for q in Q for d in q["docs"]}
        caps[m] = {q["id"] for q in Q if norm(q["bridge"]) in E[q["docs"][0]] and norm(q["bridge"]) in E[q["docs"][1]]}
    for g, folder in (("g31", f"hipporag2_{CK[name]}_full"), ("g4", f"openie_4b_{CK[name]}_full")):
        E = {}
        for q in Q:
            for d in q["docs"]:
                o = J(C / folder / "openie" / f"{order[d]}.json")
                es = set()
                for t in o.get("triples", []):
                    if isinstance(t, list) and len(t) >= 3:
                        for x in (t[0], t[-1]):
                            if isinstance(x, str):
                                es.add(norm(x))
                E[d] = es
        caps[g] = {q["id"] for q in Q if norm(q["bridge"]) in E[q["docs"][0]] and norm(q["bridge"]) in E[q["docs"][1]]}
        caps[g + "c"] = {q["id"] for q in Q if any(norm(q["bridge"]) in e for e in E[q["docs"][0]]) and any(norm(q["bridge"]) in e for e in E[q["docs"][1]])}
        G = {d: graph_nodes(J(C / folder / "openie" / f"{order[d]}.json")) for q in Q for d in q["docs"]}   # 그래프 노드 기준(원고 값)
        caps[g + "노드"] = {q["id"] for q in Q if all(norm_node(q["bridge"]) in G[d] for d in q["docs"])}
    hard = [q for q in Q if q["hard"]]
    print("1) hard 문항에서 문단 B를 찾은 비율: 다리가 그 방식의 엔티티로 두 문단에서 잡힌 문항 / 안 잡힌 문항")
    print("   (g31·g4 = 사실의 주어·목적어, 공백 삭제 / g31c = 품은 것까지 / g31노드·g4노드 = 그래프 노드: 개체명 목록 + 사실의 주어·목적어, 구축 때의 정규화, 원고 값)")
    for m, s in (("comp", "linearrag-new-comp"), ("compsp", "linearrag-new-compsp"), ("gazcomp", "linearrag-new-gazcomp"), ("g31", "graphrag-org-fix"), ("g31c", "graphrag-org-fix"), ("g4", "graphrag-4b-fix"),
                 ("g31노드", "graphrag-org-fix"), ("g4노드", "graphrag-4b-fix")):
        R = load(s, f"{name}_full")
        a = [q for q in hard if q["id"] in caps[m]]; b = [q for q in hard if q["id"] not in caps[m]]
        f = lambda qs: f"{sum(has(R, q, 1) for q in qs)/len(qs):.3f} ({sum(has(R, q, 1) for q in qs)}/{len(qs)})" if qs else "- (n=0)"
        print(f"   {m:8s} {NAME[s]:8s} 잡힘 {f(a)} | 안 잡힘 {f(b)}")
    print(f"   hard 문항에서 다리 포착: comp {len([q for q in hard if q['id'] in caps['comp']])/len(hard):.2f}, 31B 그래프 {len([q for q in hard if q['id'] in caps['g31']])/len(hard):.2f}"
          f" (그래프 노드 기준 {len([q for q in hard if q['id'] in caps['g31노드']])/len(hard):.2f})")
    print(f"   full 전체에서 다리가 31B 그래프 노드인 문항(원고 값): {len(caps['g31노드'])}/{len(Q)} = {len(caps['g31노드'])/len(Q):.3f}")
    # comp 는 잡고 그래프는 못 잡은 문항 / 그 반대 (31B 그래프 쪽은 사실의 주어·목적어 기준 g31)
    co, go = caps["comp"] - caps["g31"], caps["g31"] - caps["comp"]
    Rc, Rg = load("linearrag-new-comp", f"{name}_full"), load("graphrag-org-fix", f"{name}_full")
    for lab, ids in (("comp만 다리를 잡음", co), ("31B 그래프만 잡음", go), ("둘 다 잡음", caps["comp"] & caps["g31"]), ("둘 다 못 잡음", {q["id"] for q in Q} - caps["comp"] - caps["g31"])):
        qs = [q for q in hard if q["id"] in ids]
        if qs:
            print(f"   hard, {lab:12s} n={len(qs):3d}: B 찾음 comp {sum(has(Rc, q, 1) for q in qs)/len(qs):.3f}, 31B 그래프 {sum(has(Rg, q, 1) for q in qs)/len(qs):.3f}")

    # 2) 밀집 검색 안에서 B의 순위와 잃는 비율
    easy = [q for q in Q if not q["hard"]]
    rank = {q["id"]: list(map(str, V[q["id"]]["retrieved"])).index(q["docs"][1]) + 1 for q in easy}
    print("2) 밀집 검색이 B를 찾은 문항에서 B의 순위 분포:", "  ".join(f"{r}위 {sum(v == r for v in rank.values())/len(easy):.2f}" for r in range(1, 6)))
    for s in ("graphrag-org-fix", "linearrag-new-comp", "linearrag-new-compsp", "linearrag-new-gazcomp"):
        R = load(s, f"{name}_full")
        row = []
        for lab, f in (("1위", lambda r: r == 1), ("2~3위", lambda r: 2 <= r <= 3), ("4~5위", lambda r: r >= 4)):
            qs = [q for q in easy if f(rank[q["id"]])]
            row.append(f"{lab} {sum(not has(R, q, 1) for q in qs)/max(len(qs),1):.2f} (n={len(qs)})")
        print(f"   {NAME[s]:8s} B를 잃는 비율: " + " | ".join(row))

    # 3) comp 가 B를 잃은 문항: 들어온 문단과 B의 질문 엔티티 수
    p2e = ent_index(name, "comp")
    df = {}
    for d, es in p2e.items():
        for e in set(es):
            df[norm(e)] = df.get(norm(e), 0) + 1
    T = {p["id"]: norm(p["text"]) for p in P}
    R = load("linearrag-new-comp", f"{name}_full")
    lost = [q for q in easy if not has(R, q, 1)]
    kept = [q for q in easy if has(R, q, 1)]
    def qents(q):
        s = norm(q["question"])
        subs = {s[i:j] for i in range(len(s)) for j in range(i + 2, min(len(s), i + 25) + 1)}
        return [e for e in subs if e in df]
    def nmatch(q, d, es):
        ent = {norm(e) for e in p2e.get(d, [])}
        return sum(1 for e in es if e in ent)
    for lab, qs in (("B를 잃은 문항", lost), ("B를 지킨 문항", kept)):
        nb, nin, nA, la, share, sameA = [], [], [], [], [], []
        for q in qs:
            es = qents(q)
            nb.append(nmatch(q, q["docs"][1], es)); nA.append(nmatch(q, q["docs"][0], es))
            others = [d for d in map(str, R[q["id"]]["retrieved"]) if d not in q["docs"]]
            if others:
                nin.append(st.mean(nmatch(q, d, es) for d in others))
                ea = {norm(e) for e in p2e.get(q["docs"][0], [])}
                share.append(st.mean(len(ea & {norm(e) for e in p2e.get(d, [])}) for d in others))
            la.append(has(R, q, 0))
        print(f"3) comp, {lab} n={len(qs)}: 질문 엔티티를 가진 수 — 문단 A {st.mean(nA):.1f}, 문단 B {st.mean(nb):.1f}, 상위 5의 정답 아닌 문단 평균 {st.mean(nin):.1f} | 정답 아닌 문단이 A와 공유하는 엔티티 수 {st.mean(share):.1f} | A는 찾음 {sum(la)/len(qs):.2f}")
    # 질문 엔티티 가운데 B에 있는 비율
    fr = []
    for q in Q:
        es = qents(q)
        if es:
            fr.append(nmatch(q, q["docs"][1], es) / len(es))
    print(f"   질문 엔티티 가운데 문단 B에도 있는 비율(중앙값) {st.median(fr):.3f}")
