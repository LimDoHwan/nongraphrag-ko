# [공개본] 원고 쪽 tools/multi151/compare_corpora.py 를 저장소 경로로 옮긴 것이다(README 9절, 재현 수준 ②: 복원한 코퍼스와 다시 만든 색인 캐시가 필요). 계산은 같다.
# 2026-12-11(공유 문서 112절): index 의 "다리가 두 문단에서 노드"를 두 정의로 함께 낸다. 원고 값은 그래프 노드 기준(graph_nodes)이다.
# 2026-12-12(공유 문서 132절): 행정문서는 새 다중 도약 집합(312문항, 코퍼스 chunks_full2.json 11,072문단, 색인 캐시 *_admin2_full)으로 바꿨다.
"""행정문서(admin full, 새 집합)와 금융·법률 문서(finlaw_full)의 차이를 견준다(읽기만, 탐색).
실행: python scripts/corpus_signals/compare_corpora.py [stats|systems|index|qent|sweep]"""
import json, re, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_results import EXP, HERE, load, mcnemar, fmt, NAME

C = EXP / "cache/track_02"
norm = lambda s: str(s).replace(" ", "").lower()
CK = {"admin": "admin2", "finlaw": "finlaw"}   # 색인 캐시 이름(linrag_{방식}_{CK}_full, hipporag2_{CK}_full, openie_4b_{CK}_full)
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
# 관계 그래프 구축(src/track_02/graphrag/hipporag2.py → track_01 hipporag2_korean.norm_ent)의 노드 이름 정규화: 소문자, 공백을 한 칸으로
norm_node = lambda s: re.sub(r"\s+", " ", str(s).strip().lower())


def graph_nodes(o):
    """한 문단의 OpenIE 결과(o)에서 관계 그래프가 실제로 만드는 엔티티 노드: 사실의 주어·목적어(둘 다 비지 않은 사실만) + 개체명 목록.
    원고(36단계 보충, 공유 문서 112절)의 "연결어가 31B 관계 그래프의 노드"(행정문서 19%, 금융·법률 문서 64%)는 이 정의이다."""
    s = set()
    for t in o.get("triples", []):
        if isinstance(t, list) and len(t) >= 3:
            a, b = norm_node(t[0]), norm_node(t[2])
            if a and b:
                s.update((a, b))
    s.update(x for x in (norm_node(e) for e in o.get("named_entities", []) if isinstance(e, str)) if x)
    return s


def data(name):
    if name == "admin":
        ch = J(EXP / "data/admin_ko/chunks_full2.json")   # 복원한 코퍼스(scripts/build_corpus_from_ids.py)
        P = [{"id": str(c["passage_id"]), "text": c["text"]} for c in ch]
        QA = J(EXP / "data/admin_ko/questions_admin2_full.json")
        Q = [{"id": q["id"], "question": q["question"], "answer": q["answer"], "bridge": q["bridge"], "docs": [str(d) for d in q["docs"]]}
             for q in QA]
        hard = {q["id"] for q in QA if q["hard"]}   # 질의 파일의 hard 표시(밀집 검색 상위 5에 문단 B 없음)
    else:
        P = [{"id": str(c["chunk_id"]), "text": c["text"]} for c in J(HERE / "corpus_multi151.json")]
        Q = [{"id": q["id"], "question": q["question"], "answer": q["answer"], "bridge": q["bridge"], "docs": [str(d) for d in q["docs"]]}
             for q in J(HERE / "questions_multi151_full.json")]
        hard = set(load("vanillarag", "finlaw_hard"))
    for q in Q:
        q["hard"] = q["id"] in hard
    return P, Q


def big(s):
    s = norm(s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def q3(xs):
    xs = sorted(xs)
    n = len(xs)
    return f"{xs[n // 4]:.3g} / {xs[n // 2]:.3g} / {xs[3 * n // 4]:.3g}"


def stats():
    for name in ("admin", "finlaw"):
        P, Q = data(name)
        T = {p["id"]: norm(p["text"]) for p in P}
        print(f"\n===== {name}: 문단 {len(P):,}, 다중 도약 {len(Q)}, hard {sum(q['hard'] for q in Q)}")
        print("문단 글자 수(사분위):", q3([len(p["text"]) for p in P]), "| 정답 문단 A:", q3([len(T[q['docs'][0]]) for q in Q]), "| 정답 문단 B:", q3([len(T[q['docs'][1]]) for q in Q]))
        print("질문 글자 수:", q3([len(q["question"]) for q in Q]), "| 답 글자 수:", q3([len(q["answer"]) for q in Q]), "| 다리 글자 수:", q3([len(q["bridge"]) for q in Q]))
        texts = list(T.values())
        df = []
        for q in Q:
            b = norm(q["bridge"])
            df.append(sum(1 for t in texts if b in t))
        print("다리 문자열이 나오는 문단 수(사분위):", q3(df), f"| 6개 이하 {sum(d <= 6 for d in df)/len(Q):.2f}, 7~20 {sum(6 < d <= 20 for d in df)/len(Q):.2f}, 21~100 {sum(20 < d <= 100 for d in df)/len(Q):.2f}, 100 초과 {sum(d > 100 for d in df)/len(Q):.2f}")
        for q, d in zip(Q, df):
            q["bdf"] = d
        qa, qb, ab = [], [], []
        for q in Q:
            g, a, b = big(q["question"]), big(T[q["docs"][0]]), big(T[q["docs"][1]])
            qa.append(len(g & a) / len(g)); qb.append(len(g & b) / len(g)); ab.append(len(a & b) / len(a | b))
        print("질문의 두 글자 조각이 문단 A에 있는 비율:", q3(qa), "| 문단 B에 있는 비율:", q3(qb), "| 문단 A와 B의 겹침(자카드):", q3(ab))
        print("  질문이 B와 더 많이 겹치는 문항 비율:", f"{sum(b > a for a, b in zip(qa, qb))/len(Q):.2f}")
        # 다리의 희소성별 정답률
        pre = name
        S = {s: load(s, f"{pre}_full") for s in ("vanillarag", "graphrag-org-fix", "linearrag-new-comp", "linearrag-new-gazcomp")}
        for lab, f in (("다리 문단 수 6 이하", lambda d: d <= 6), ("7~20", lambda d: 6 < d <= 20), ("21 이상", lambda d: d > 20)):
            ids = [q["id"] for q in Q if f(q["bdf"])]
            if ids:
                print(f"  {lab:12s} n={len(ids):3d} " + "  ".join(f"{NAME[s]} {sum(S[s][i]['gpt4o'] for i in ids)/len(ids):.3f}" for s in S))
        # 질문이 B 쪽 단서를 얼마나 갖는지에 따른 정답률
        med = sorted(qb)[len(qb) // 2]
        for lab, ids in (("질문-B 겹침 낮은 절반", [q["id"] for q, v in zip(Q, qb) if v < med]), ("높은 절반", [q["id"] for q, v in zip(Q, qb) if v >= med])):
            print(f"  {lab:12s} n={len(ids):3d} " + "  ".join(f"{NAME[s]} {sum(S[s][i]['gpt4o'] for i in ids)/len(ids):.3f}" for s in S))


SYS8 = ["vanillarag", "graphrag-org-fix", "graphrag-4b-fix", "linearrag-new-noun", "linearrag-new-comp", "linearrag-new-compsp",
        "linearrag-new-gazcomp", "linearrag-new-gazcomp-llm"]


def systems():
    for name in ("admin", "finlaw"):
        P, Q = data(name)
        V = load("vanillarag", f"{name}_full")
        has = lambda R, q, k: q["docs"][k] in set(map(str, R[q["id"]]["retrieved"]))
        print(f"\n===== {name} (n={len(Q)}, hard {sum(q['hard'] for q in Q)})")
        print("시스템      | A찾음 B찾음 둘다 | 정답률: hard / hard 아님 | 밀집 검색 대비 문단 B: 새로 찾음 / 잃음 | hard 아닌 문항에서 B를 잃은 비율")
        for s in SYS8:
            R = load(s, f"{name}_full")
            n = len(Q)
            a, b = sum(has(R, q, 0) for q in Q) / n, sum(has(R, q, 1) for q in Q) / n
            both = sum(has(R, q, 0) and has(R, q, 1) for q in Q) / n
            hq, eq = [q for q in Q if q["hard"]], [q for q in Q if not q["hard"]]
            gain = sum(1 for q in Q if not has(V, q, 1) and has(R, q, 1)); loss = sum(1 for q in Q if has(V, q, 1) and not has(R, q, 1))
            print(f"{NAME[s]:10s} | {a:.3f} {b:.3f} {both:.3f} | {sum(R[q['id']]['gpt4o'] for q in hq)/len(hq):.3f} / {sum(R[q['id']]['gpt4o'] for q in eq)/len(eq):.3f} | +{gain:3d} / -{loss:3d} | {loss/len(eq):.3f}")
        for s in ("graphrag-org-fix", "graphrag-4b-fix"):
            R = load(s, f"{name}_full")
            fb = [q for q in Q if R[q["id"]].get("mode") == "dense_fallback"]; pp = [q for q in Q if R[q["id"]].get("mode") != "dense_fallback"]
            print(f"  {NAME[s]}: 벡터 검색으로 넘어감 {len(fb)} ({len(fb)/len(Q):.2f}), 그래프 탐색 {len(pp)}: 그래프 {sum(R[q['id']]['gpt4o'] for q in pp)/len(pp):.3f} 대 밀집 {sum(V[q['id']]['gpt4o'] for q in pp)/len(pp):.3f}, "
                  f"그 안에서 B 새로 찾음 {sum(1 for q in pp if not has(V, q, 1) and has(R, q, 1))} / 잃음 {sum(1 for q in pp if has(V, q, 1) and not has(R, q, 1))}")


def ent_index(name, m):
    return J(C / f"linrag_{m}_{CK[name]}_full" / "ner.json")["p2e"]


def index():
    for name in ("admin", "finlaw"):
        P, Q = data(name)
        print(f"\n===== {name}")
        for m in ("nnp", "noun", "comp", "compsp", "gazcomp"):
            p2e = ent_index(name, m)
            df = {}
            for d, es in p2e.items():
                for e in set(es):
                    df[e] = df.get(e, 0) + 1
            per = [len(set(es)) for es in p2e.values()]
            cap = sum(1 for q in Q if norm(q["bridge"]) in {norm(e) for e in p2e.get(q["docs"][0], [])} and norm(q["bridge"]) in {norm(e) for e in p2e.get(q["docs"][1], [])})
            bdf = [df.get(q["bridge"], df.get(norm(q["bridge"]), 0)) for q in Q]
            print(f"{m:8s} 문단당 엔티티 {st.mean(per):.1f}, 서로 다른 엔티티 {len(df):,}, 한 문단에만 나오는 비율 {sum(v == 1 for v in df.values())/len(df):.2f}, 엔티티당 문단 수 평균 {st.mean(df.values()):.2f} | 다리가 두 문단에서 엔티티 {cap/len(Q):.2f} | 다리 엔티티의 문단 수(사분위) {q3(bdf)}")
        for lab, folder in (("31B 사실", f"hipporag2_{CK[name]}_full"), ("4B 사실", f"openie_4b_{CK[name]}_full")):
            d = C / folder / "openie"
            ntr, empty, nodes = [], 0, {}
            ents_of, gnodes_of = {}, {}
            for i, p in enumerate(P):
                o = J(d / f"{i}.json")
                tr = [t for t in o.get("triples", []) if isinstance(t, list) and len(t) >= 3]
                ntr.append(len(tr)); empty += (len(tr) == 0)
                es = set()
                for t in tr:
                    for x in (t[0], t[-1]):
                        if isinstance(x, str):
                            es.add(norm(x))
                ents_of[p["id"]] = es
                gnodes_of[p["id"]] = graph_nodes(o)
                for e in es:
                    nodes[e] = nodes.get(e, 0) + 1
            cap = sum(1 for q in Q if norm(q["bridge"]) in ents_of[q["docs"][0]] and norm(q["bridge"]) in ents_of[q["docs"][1]])
            cap2 = sum(1 for q in Q if any(norm(q["bridge"]) in e for e in ents_of[q["docs"][0]]) and any(norm(q["bridge"]) in e for e in ents_of[q["docs"][1]]))
            capg = sum(1 for q in Q if all(norm_node(q["bridge"]) in gnodes_of[dd] for dd in q["docs"]))
            shared = sum(1 for q in Q if ents_of[q["docs"][0]] & ents_of[q["docs"][1]])
            print(f"{lab:8s} 문단당 사실 {st.mean(ntr):.1f}, 사실 없는 문단 {empty/len(P):.3f}, 서로 다른 노드 {len(nodes):,}, 한 문단에만 나오는 비율 {sum(v == 1 for v in nodes.values())/len(nodes):.2f} | A와 B가 노드를 하나라도 공유 {shared/len(Q):.2f}")
            print(f"         다리가 두 문단에서 그래프 노드(개체명 목록 + 사실의 주어·목적어, 구축 때의 정규화; 원고 값) {capg/len(Q):.3f} ({capg}/{len(Q)})"
                  f" | 사실의 주어·목적어로 잡힘(공백 삭제) {cap/len(Q):.3f} ({cap}/{len(Q)}), 품은 것까지 {cap2/len(Q):.2f}")


def qent():
    """질문 안에 들어 있는 색인 엔티티(문자열 포함으로 어림)의 수와 흔한 정도, 그 엔티티가 A·B에 있는지."""
    for name in ("admin", "finlaw"):
        P, Q = data(name)
        print(f"\n===== {name}")
        for m in ("comp", "gazcomp"):
            p2e = ent_index(name, m)
            df = {}
            for d, es in p2e.items():
                for e in set(es):
                    if len(e) >= 2:
                        df[norm(e)] = df.get(norm(e), 0) + 1
            cnt, med, mx, inA, inB, rareA, rareB, mass = [], [], [], [], [], [], [], []
            for q in Q:
                s = norm(q["question"])
                subs = {s[i:j] for i in range(len(s)) for j in range(i + 2, min(len(s), i + 25) + 1)}
                es = [e for e in subs if e in df]
                if not es:
                    cnt.append(0); continue
                ea, eb = {norm(e) for e in p2e.get(q["docs"][0], [])}, {norm(e) for e in p2e.get(q["docs"][1], [])}
                cnt.append(len(es)); med.append(st.median(df[e] for e in es)); mx.append(max(df[e] for e in es))
                a, b = [e for e in es if e in ea], [e for e in es if e in eb]
                inA.append(len(a)); inB.append(len(b))
                rareA.append(min((df[e] for e in a), default=99999)); rareB.append(min((df[e] for e in b), default=99999))
                mass.append(sum(df[e] for e in es))
            print(f"{m:8s} 질문 안 엔티티 수 {q3(cnt)} | 그 엔티티의 문단 수 중앙값 {q3(med)} | 가장 흔한 것 {q3(mx)} | 엔티티가 가리키는 문단 수 합 {q3(mass)}")
            print(f"         A에도 있는 엔티티 수 {q3(inA)} | B에도 있는 엔티티 수 {q3(inB)} | A 쪽 가장 드문 엔티티의 문단 수 {q3(rareA)} | B 쪽 {q3(rareB)}")
            print(f"         B와 공유하는 드문 엔티티(문단 수 10 이하)가 있는 문항 {sum(r <= 10 for r in rareB)/len(Q):.2f} | A와는 {sum(r <= 10 for r in rareA)/len(Q):.2f}")


def sweep():
    for name, folder in (("admin", "pnw_sweep_admin2_seq1"), ("finlaw", "pnw_sweep_finlaw")):
        P, Q = data(name)
        QQ = {q["id"]: q for q in Q}
        print(f"\n===== {name}: 계수별 (둘 다 찾음 / B 찾음 / hard 아닌 문항의 B 찾음 / hard의 B 찾음)")
        for ser in ("noun", "comp", "compsp", "gazcomp"):
            T = J(EXP / "results/track_02" / folder / f"{ser}_{CK[name]}_full.json")["top5"]   # 계수 시험 파일은 저장소의 results/
            row = []
            for k in T:
                both = sum(set(QQ[i]["docs"]) <= set(map(str, T[k][i])) for i in QQ) / len(QQ)
                b = sum(QQ[i]["docs"][1] in set(map(str, T[k][i])) for i in QQ) / len(QQ)
                e = [i for i in QQ if not QQ[i]["hard"]]; h = [i for i in QQ if QQ[i]["hard"]]
                be = sum(QQ[i]["docs"][1] in set(map(str, T[k][i])) for i in e) / len(e)
                bh = sum(QQ[i]["docs"][1] in set(map(str, T[k][i])) for i in h) / len(h)
                row.append(f"{k}: {both:.3f}/{b:.3f}/{be:.3f}/{bh:.3f}")
            print(f"{ser:8s} " + "  ".join(row))


if __name__ == "__main__":
    {"stats": stats, "systems": systems, "index": index, "qent": qent, "sweep": sweep}[sys.argv[1]]()
