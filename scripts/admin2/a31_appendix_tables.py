# [admin2] 2차(부록) 표(2026-12-12, 공유 문서 120.4-1·120.4-6, 125.2). 한 스레드 값만. 새 실행 없음. 모두 탐색적.
"""G. 관계 그래프 구현 설정 민감도(부록 D <표 63>): 31B·4B 그래프 × 네 조건(채택 = 우리 유사어 + 사실 간선 2배, 사실 간선 1배,
      원본 규칙 유사어 + d437bfb 무게, 원본 규칙 유사어 + d5c8329 무게)의 full·hard GPT-Acc·R@5·Contain과,
      그래프가 들어간 가설·보조 비교(comp·통계 사전·compsp·comp + 검색 조정·증류 사전 대 그래프)의 판정이 조건마다 같은지.
   입력: results/track_02/admin2_seq1/graphrag-{org|4b}-{fix|fix1x|syn437|syn5c8}_{집합}.json (a12 files·main)
C. comp 검색 조정 6개 구성(부록 A <표 45>~<표 47>): 계수 0.5·1.0 × (조정 없음 / PRF 문장 / PRF 문서).
      계수만·PRF(문장)은 한 스레드 스윕(pnw_sweep_admin2_seq1 의 comp·comp_prf), PRF(문서)는 a23(p1_retrieval_seq1).
      R@5 full·hard 와, 조정 없음(comp)·31B 그래프·4B 그래프 대비 짝 검정. 질의 유형별(single·full·hard) R@5 는 single 을 원래 값(125.2)으로.
출력: logs/a31_appendix_tables.md
실행: python scripts/admin2/a31_appendix_tables.py"""
import json, math, sys
from math import comb
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.track_02.common.datasets import load_dataset  # noqa: E402
RES = ROOT / "results/track_02"; A = RES / "admin2_seq1"; R1 = RES / "p1_retrieval_seq1"; C = ROOT / "cache/track_02"
J = lambda p: json.load(open(p, encoding="utf-8"))  # noqa: E731


def mc(x, y):
    n = len(x); b = sum(1 for p, q in zip(x, y) if p and not q); c = sum(1 for p, q in zip(x, y) if q and not p); m = b + c
    p = 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, k) for k in range(min(b, c) + 1)) / 2 ** m)
    d = (b - c) / n; se = math.sqrt(max(m - (b - c) ** 2 / n, 0)) / n
    return b, c, 100 * d, 100 * (d - 1.96 * se), 100 * (d + 1.96 * se), p


fp = lambda p: "< .001" if p < 0.001 else (f"{p:.3f}".lstrip("0") if p < 0.9995 else "1")  # noqa: E731
word = lambda d, p: (("우위 확인" if d > 0 else "열세 확인") if p < 0.05 else "차이 미확인")  # noqa: E731
SETS = ["admin2_full", "admin2_hard"]; SL = {"admin2_full": "full", "admin2_hard": "hard"}
L = []; P = L.append
P("# 2차(부록) 표 — 새 행정문서, 한 스레드 값 (scripts/admin2/a31_appendix_tables.py)\n")
P("정확 McNemar 양측, 보정 없음, 모두 탐색적.\n")
# ── G ──
COND = [("fix", "채택(우리 유사어 + 사실 간선 2배, d437bfb 동작)"), ("fix1x", "사실 간선 1배(우리 유사어, 2f52a86 이후의 간선 등록)"),
        ("syn437", "원본 규칙 유사어 + d437bfb 무게"), ("syn5c8", "원본 규칙 유사어 + d5c8329 무게")]
row = lambda s, ds: {x["id"]: x for x in J(A / f"{s}_{ds}.json")}  # noqa: E731
P("## G. 관계 그래프 구현 설정 민감도 (부록 D <표 63> 대응)\n")
P("| 그래프 | 조건 | full GPT-Acc | full R@5 | full Contain | hard GPT-Acc | hard R@5 | hard Contain | 채택 대비 GPT-Acc full / hard (p) |")
P("|:--|:--|--:|--:|--:|--:|--:|--:|:--|")
for v, gl in (("org", "31B 그래프"), ("4b", "4B 그래프")):
    base = {ds: row(f"graphrag-{v}-fix", ds) for ds in SETS}
    for tag, cl in COND:
        d = {ds: row(f"graphrag-{v}-{tag}", ds) for ds in SETS}
        cells = []
        for ds in SETS:
            ids = sorted(d[ds]); n = len(ids)
            cells += [f"{sum(d[ds][i]['gpt4o'] for i in ids) / n:.3f}", f"{sum(d[ds][i]['r5'] for i in ids) / n:.3f}", f"{sum(d[ds][i]['contain'] for i in ids) / n:.3f}"]
        cmp_ = []
        for ds in SETS:
            ids = sorted(d[ds]); b, c, dd, _, _, p = mc([d[ds][i]["gpt4o"] for i in ids], [base[ds][i]["gpt4o"] for i in ids])
            cmp_.append(f"{dd:+.1f} ({fp(p)})")
        P(f"| {gl} | {cl} | " + " | ".join(cells) + f" | {' / '.join(cmp_) if tag != 'fix' else '—'} |")
OTHERS = [("linearrag-new-comp", "comp"), ("linearrag-new-gazcomp", "통계 사전"), ("linearrag-new-compsp", "compsp"),
          ("linearrag-new-comp-pnw0.5-prf0.6sent", "comp + 검색 조정"), ("linearrag-new-gazcomp-llm4b", "4B 증류 사전"), ("linearrag-new-gazcomp-llm", "31B 증류 사전")]
P("\n### 그래프가 들어간 비교의 판정이 조건마다 같은가 (A = LLM 없는 쪽·증류 사전, B = 그래프; 차이 A − B %p, p)\n")
P("| A | B 그래프 | 집합 | 지표 | " + " | ".join(c[0] for c in COND) + " | 네 조건 판정 같음 |")
P("|:--|:--|:--|:--|" + ":--|" * len(COND) + ":--|")
for s, lab in OTHERS:
    for v, gl in (("org", "31B"), ("4b", "4B")):
        for ds in SETS:
            a = row(s, ds)
            for key, kl in (("gpt4o", "GPT-Acc"), ("r5", "R@5")):
                cells, words = [], []
                for tag, _ in COND:
                    g = row(f"graphrag-{v}-{tag}", ds); ids = sorted(g)
                    b, c, dd, _, _, p = mc([bool(a[i][key]) for i in ids], [bool(g[i][key]) for i in ids])
                    cells.append(f"{dd:+.1f} ({fp(p)})"); words.append(word(dd, p))
                P(f"| {lab} | {gl} | {SL[ds]} | {kl} | " + " | ".join(cells) + f" | {'예' if len(set(words)) == 1 else '아니오: ' + ' / '.join(words)} |")
# ── C ──
P("\n## C. comp 검색 조정 6개 구성 (부록 A <표 45>~<표 47> 대응, R@5)\n")
gold = {ds: {str(q["id"]): set(map(str, q["supporting"])) for q in load_dataset(ds)[1]} for ds in SETS}
swp = {ser: {ds: J(C / f"pnw_sweep_admin2_seq1/{ser}_{ds}.json")["top5"] for ds in SETS} for ser in ("comp", "comp_prf")}
CFG = [("comp +dense0.5", lambda ds: swp["comp"][ds]["0.5"], "linearrag-new-comp-pnw0.5"),
       ("comp +dense1.0", lambda ds: swp["comp"][ds]["1.0"], "linearrag-new-comp-pnw1"),
       ("comp +dense0.5 +PRF(문장)", lambda ds: swp["comp_prf"][ds]["0.5"], "linearrag-new-comp-pnw0.5-prf0.6sent"),
       ("comp +dense1.0 +PRF(문장)", lambda ds: swp["comp_prf"][ds]["1.0"], "linearrag-new-comp-pnw1-prf0.6sent"),
       ("comp +dense0.5 +PRF(문서)", lambda ds: {x["id"]: x["retrieved"] for x in J(R1 / f"admin2_linearrag-new-comp-pnw0.5-prf0.6_{ds}.json")["items"]}, "linearrag-new-comp-pnw0.5-prf0.6"),
       ("comp +dense1.0 +PRF(문서)", lambda ds: {x["id"]: x["retrieved"] for x in J(R1 / f"admin2_linearrag-new-comp-pnw1-prf0.6_{ds}.json")["items"]}, "linearrag-new-comp-pnw1-prf0.6")]
hit = lambda top, ds: {i: gold[ds][i] <= set(map(str, top[i])) for i in gold[ds]}  # noqa: E731
base = {ds: hit(swp["comp"][ds]["0.05"], ds) for ds in SETS}
gr = {(g, ds): {i: bool(x["r5"]) for i, x in row(g, ds).items()} for g in ("graphrag-org-fix", "graphrag-4b-fix") for ds in SETS}
P("| 구성 | full R@5 | hard R@5 | 대 조정 없음 full / hard (차이, p) | 대 31B 그래프 full / hard | 대 4B 그래프 full / hard | single R@5(원래 값) |")
P("|:--|--:|--:|:--|:--|:--|--:|")
for lab, f, folder in CFG:
    h = {ds: hit(f(ds), ds) for ds in SETS}
    def c2(ref):
        out = []
        for ds in SETS:
            ids = sorted(gold[ds]); b, c, dd, _, _, p = mc([h[ds][i] for i in ids], [ref[ds][i] if isinstance(ref[ds], dict) else ref[ds][i] for i in ids])
            out.append(f"{dd:+.1f} ({fp(p)})")
        return " / ".join(out)
    sf = RES / f"{folder}_admin_single/predictions.json"
    single = "—"
    if sf.exists():
        sp = J(sf); single = f"{sum(set(map(str, x['supporting'])) <= set(map(str, x['retrieved'][:5])) for x in sp) / len(sp):.3f}"
    P(f"| {lab} | {sum(h['admin2_full'].values()) / 312:.3f} | {sum(h['admin2_hard'].values()) / 87:.3f} | {c2(base)} | "
      f"{c2({ds: gr['graphrag-org-fix', ds] for ds in SETS})} | {c2({ds: gr['graphrag-4b-fix', ds] for ds in SETS})} | {single} |")
P(f"\n조정 없음(comp, 계수 0.05): full {sum(base['admin2_full'].values()) / 312:.3f}, hard {sum(base['admin2_hard'].values()) / 87:.3f}. "
  "31B 그래프 full 0.702 / hard 0.276, 4B 그래프 0.702 / 0.299. single 은 원래 결과 폴더의 값(125.2: admin_single 쪽은 원래 값).")
text = "\n".join(L) + "\n"
(ROOT / "logs/a31_appendix_tables.md").write_text(text, encoding="utf-8")
print(text)
