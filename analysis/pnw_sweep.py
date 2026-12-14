"""문단 가중 계수(dense 가중치, pnw) 스윕 분석 (2026-10-18, admin R@5, 검색만). 원고 41단계부터 부록 A 제4절의 탐색 분석(39·40단계까지의 H4).

입력(2026-12-12부터, 공유 문서 132절): 한 스레드 계수 시험(scripts/admin2/a11_seq_sweep.py 출력, pnw 별 문항 상위 5개)
  - admin full·hard(새 다중 도약 집합 312·87문항): results/track_02/pnw_sweep_admin2_seq1/{추출}[_prf]_admin2_{full|hard}.json
  - admin single: results/track_02/pnw_sweep_seq1/{추출}[_prf]_admin_single.json
  (옛 4스레드 계수 시험 results/track_02/pnw_sweep/ 는 옛 집합과 함께 뺐다. git 이력 d33fc60 까지에 있음)
- R@5 곡선(추출 방식 × pnw × single·full·hard)과 Vanilla 기준선
- 추출 방식별 full R@5 최고 pnw (같은 값이면 가장 작은 pnw)
- 정확 McNemar(양측) + 95% CI: ① 최고점 대비 그보다 큰 pnw (최고점을 결과로 골랐으므로 탐색적)
                               ② 미리 정한 기준점 0.05(논문 기본값) 대비
- 질문 엔티티가 없어 밀집 검색으로 대체된 문항 수, pnw 0에서 시작 벡터가 비어 전역 PageRank가 된 문항 수
다중 비교 보정 없음.

원고 대응(원고 41단계 번호, 2026-12-14): 부록 A <표 41>(39·40단계 제4장 <표 26>)의 최고 계수·①·③ 열, 부록 A <그림 4>. 2026-12-14 연결 규칙 보정 뒤 값(README 11절). 계수별 R@5 곡선(single·full·hard)은 원고 28단계까지 부록 F에 실었고, 29단계부터는 원고에 싣지 않아 이 스크립트의 출력이 원자료이다. 2026-10-28 가설 재정의로 H5의 주 근거(대 Vanilla 검정·판정표는 h5_tests.py).

실행: python analysis/pnw_sweep.py
"""
import json

from common import RESULTS, _admin2_supporting, fmt_p, load, mcnemar

SWEEP = {"admin_single": (RESULTS / "pnw_sweep_seq1", "admin_single"),
         "admin_full": (RESULTS / "pnw_sweep_admin2_seq1", "admin2_full"),
         "admin_hard": (RESULTS / "pnw_sweep_admin2_seq1", "admin2_hard")}
SETS = ["admin_single", "admin_full", "admin_hard"]
NAMES = {"comp": "comp", "noun": "noun", "gazcomp": "gazcomp(PMI)", "gazcomp_llm4b": "4B 증류",
         "gazcomp_llm": "31B 증류", "compsp": "compsp (탐색)"}
BASE_P = "0.05"


def supporting(ds):
    if ds != "admin_single":
        sup = _admin2_supporting()
        ids = {i for i in load("Vanilla RAG", ds)}
        return {i: sup[i] for i in ids}
    rows = json.load(open(RESULTS / f"vanillarag_{ds}" / "predictions.json", encoding="utf-8"))
    return {r["id"]: set(map(str, r["supporting"])) for r in rows}


SUP = {d: supporting(d) for d in SETS}


def r5map(top5, ds):
    return {i: {"r5": SUP[ds][i] <= set(t[:5])} for i, t in top5.items()}


def load_sweep(extract, prf):
    out, meta = {}, {}
    for d in SETS:
        folder, name = SWEEP[d]
        f = folder / f"{extract}{'_prf' if prf else ''}_{name}.json"
        if not f.exists():
            return None, None
        j = json.load(open(f, encoding="utf-8"))
        meta[d] = j["meta"]
        out[d] = {p: r5map(t, d) for p, t in j["top5"].items()}
    return out, meta


def rate(m):
    return sum(v["r5"] for v in m.values()) / len(m)


def cell(a, b):
    ra, rb, bb, cc, diff, (lo, hi), p = mcnemar(a, b, "r5")
    s = "**" if p < 0.05 else ""
    return f"{s}{diff:+.1f}{s} ({bb}/{cc}, p={fmt_p(p)})"


def report(prf):
    tag = "PRF(문장) 켬" if prf else "PRF 끔"
    vanilla = {d: rate(load("Vanilla RAG", d)) for d in SETS}
    print(f"\n# 문단 가중 계수 스윕(부록 A 제4절) — {tag} (R@5)\n")
    best_tbl = []
    for x, name in NAMES.items():
        S, meta = load_sweep(x, prf)
        if S is None:
            continue
        pnws = list(S[SETS[0]].keys())
        full = {p: rate(S["admin_full"][p]) for p in pnws}
        top = max(full.values())
        ties = [p for p in pnws if abs(full[p] - top) < 1e-12]
        best = min(ties, key=float)
        best_tbl.append((name, best, ties, S, pnws))
        print(f"\n## {name}\n")
        print(f"질문 엔티티 없음(밀집 검색 대체): " + ", ".join(f"{d} {meta[d]['no_seed_questions']}/{meta[d]['n']}" for d in SETS)
              + " · pnw 0에서 전역 PageRank: " + ", ".join(
                  f"{d} {meta[d]['empty_reset_global_pagerank']['0'] if 'empty_reset_global_pagerank' in meta[d] else '기록 없음'}"
                  for d in SETS))
        print(f"\nfull 최고 pnw = **{best}**" + (f" (같은 값: {', '.join(ties)})" if len(ties) > 1 else "") + "\n")
        print("| pnw | single | full | hard | single 대 0.05 | full 대 0.05 | hard 대 0.05 |")
        print("|--:|--:|--:|--:|:--|:--|:--|")
        for p in pnws:
            mark = " ★" if p == best else ""
            vals = " | ".join(f"{rate(S[d][p]):.3f}" for d in SETS)
            vs = " | ".join("—" if p == BASE_P else cell(S[d][p], S[d][BASE_P]) for d in SETS)
            print(f"| {p}{mark} | {vals} | {vs} |")
        print(f"| Vanilla | " + " | ".join(f"{vanilla[d]:.3f}" for d in SETS) + " | | | |")
        higher = [p for p in pnws if float(p) > float(best)]
        if higher:
            print(f"\n최고점({best}) 대비 pnw를 올렸을 때 (탐색적):\n")
            print("| pnw | single | full | hard |")
            print("|--:|:--|:--|:--|")
            for p in higher:
                print(f"| {p} | " + " | ".join(cell(S[d][p], S[d][best]) for d in SETS) + " |")
    print(f"\n## 요약 — 추출 방식별 full 최고 pnw ({tag})\n")
    print("| 추출 | full 최고 pnw | single | full | hard |")
    print("|:--|--:|--:|--:|--:|")
    for name, best, ties, S, pnws in best_tbl:
        print(f"| {name} | {best}{' (동률 ' + ','.join(ties) + ')' if len(ties) > 1 else ''} | "
              + " | ".join(f"{rate(S[d][best]):.3f}" for d in SETS) + " |")


# 확인용 GPT-Acc 점(◆ 조건: 31B, QA_SYS, 출력 한도 2,000, gpt-4o). 한 스레드 계수 시험의 full 최고 계수(scripts/admin2/a12_seq_answers.py h4,
# results/track_02/admin2_seq1/h4_peaks.json)와 기본값 0.05.
# 2026-12-14(연결 규칙 보정 뒤, 공유 문서 140.3-(3)): 최고 계수는 comp 0.1(0.1·0.2 동률), 4B 증류 사전 2.0으로 바뀌었다(보정 전 1.0·0.7).
# 0.05 점은 계수 시험의 상위 5가 아니라 기본 설정으로 다시 검색한 주 실행(<표 19>의 기본 행)의 답이다. 계수 시험의 0.05 상위 5와는
# comp admin full 에서 한 문항(adm2_092, 본문이 같은 두 문단의 5위 순서)이 달라 R@5 가 0.718(주 실행) 대 0.721(계수 시험)이다(공유 문서 147.1-11)
CONFIRM = {
    "comp": {"0.05": "linearrag-new-comp-sweepseq1-pnw0.05", "0.1": "linearrag-new-comp-sweepseq1-pnw0.1"},
    "4B 증류": {"0.05": "linearrag-new-gazcomp-llm4b-sweepseq1-pnw0.05", "2.0": "linearrag-new-gazcomp-llm4b-sweepseq1-pnw2.0"},
}
# admin single 의 저장된 기본 행(◆ 시스템의 결과, 4스레드 검색): 4B 증류의 single 칸이 기준에 따라 판정이 갈리므로 함께 보인다(공유 문서 130.3-3)
STORED_BASE = {"comp": "comp", "4B 증류": "gazcomp(4B 증류 NER+RE)"}


def confirm():
    """확인용 점의 GPT-Acc: 0.05 대비 정확 McNemar. 최고점은 full R@5 를 보고 고른 점이다."""
    print("\n# 최고점의 정답률 확인 GPT-Acc (◆ 조건, PRF 끔)\n")
    print("| 추출 | pnw | single | full | hard | single 대 0.05 | full 대 0.05 | hard 대 0.05 |")
    print("|:--|--:|--:|--:|--:|:--|:--|:--|")
    res_all = {}
    for name, pts in CONFIRM.items():
        res = {p: {d: load({"name": f, "admin_folder": f, "wiki_folder": f}, d) for d in SETS} for p, f in pts.items()}
        res_all[name] = res
        for p in pts:
            vals = " | ".join(f"{sum(v['acc'] for v in res[p][d].values()) / len(res[p][d]):.3f}" for d in SETS)
            vs = []
            for d in SETS:
                if p == BASE_P:
                    vs.append("—")
                    continue
                ra, rb, bb, cc, diff, (lo, hi), pv = mcnemar(res[p][d], res[BASE_P][d], "acc")
                s = "**" if pv < 0.05 else ""
                vs.append(f"{s}{diff:+.1f}{s} ({bb}/{cc}, p={fmt_p(pv)})")
            print(f"| {name} | {p} | {vals} | " + " | ".join(vs) + " |")
    print("\n0.05 행은 계수 시험의 기본값 상위 5로 응답을 다시 생성한 값이다. admin single 에서 저장된 기본 행(◆ 시스템)과 견주면:\n")
    print("| 추출 | 최고점 | single 최고점 | 저장된 기본 행 | 차이 (b/c, p) | 대 Vanilla RAG (차이 [95% CI], p) |")
    print("|:--|--:|--:|--:|:--|:--|")
    van = load("Vanilla RAG", "admin_single")
    for name, res in res_all.items():
        peak = [p for p in CONFIRM[name] if p != BASE_P][0]
        top, stored = res[peak]["admin_single"], load(STORED_BASE[name], "admin_single")
        ra, rb, bb, cc, diff, _, pv = mcnemar(top, stored, "acc")
        va, vb, vbb, vcc, vd, (lo, hi), vp = mcnemar(top, van, "acc")
        print(f"| {name} | {peak} | {ra:.3f} | {rb:.3f} | {diff:+.1f} ({bb}/{cc}, p={fmt_p(pv)}) | "
              f"{va:.3f} 대 {vb:.3f}: {vd:+.1f} [{lo:+.1f}, {hi:+.1f}] (p={fmt_p(vp)}) |")


if __name__ == "__main__":
    report(prf=False)
    report(prf=True)
    confirm()
