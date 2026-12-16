"""판정 비교를 판정자(GPT-Acc)에 의존하지 않는 Contain으로 다시 검정한다 (원고 42단계, 2026-12-16).

원고에서 이 스크립트가 근거인 곳: 부록 C <표 51>과 3.1·3.2절, 제4장 제5절의 H4 '넷째'(판정 지표를
Contain으로 바꾼 결과), 제4장 제7절 제2항. supplementary_analysis.py의 1절은 41단계 전의 비교 목록
34개(compsp 대 comp·noun 등)를 내고, 원고 42단계 <표 51>의 비교 목록은 이 스크립트가 낸다.

  1   판정 비교 100개: wiki_ko 18개, 행정문서(admin full·hard) 28개, 금융·법률 문서(finlaw full·hard) 28개,
      판례(law multi·hard) 26개. <표 51>은 앞의 46개와, 뒤의 54개 가운데 판정이 다른 7개를 싣는다
  2   행정문서의 HippoRAG2 4B 대 대표 구성(GPT-Acc, Contain, R@5)
  3   H4를 Contain으로 판정(기준 = HippoRAG2 Contain 정답률의 10%, 괄호는 5%)
  4   RQ3 선택 규칙 1단계(그래프 방식 대 Vanilla RAG)를 Contain으로 다시 적용
  5   판정자와 Contain의 문항 단위 일치(10개 비교 시스템)

새 실험이나 모델 호출 없이 item_level/문항별결과_시스템.csv만 쓴다. 검정은 정확 McNemar(양측), 신뢰구간은
짝지은 Wald 구간이다. 유의하지 않은 차이를 동등으로 해석하지 않는다.

실행: python analysis/contain_check.py
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

path = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "item_level" / "문항별결과_시스템.csv"
data = defaultdict(dict)
for r in csv.DictReader(open(path, encoding="utf-8-sig")):
    data[(r["dataset"], r["system"])][r["question_id"]] = r

V = "Vanilla RAG"
H31 = "HippoRAG2 (31B 그래프)"
H4B = "HippoRAG2 (4B 그래프)"
D4 = "gazcomp(4B 증류 NER+RE)"
D31 = "gazcomp(31B 증류 NER+RE)"
G = "gazcomp(PMI)"
C = "comp"
N = "noun"
NNP = "nnp (원논문 대응)"
E11 = "compsp + 조각 몫 나눔"
TEN = [V, H31, H4B, NNP, N, C, G, D4, D31, "comp +dense0.5 +PRF(문장)"]
SHORT = {V: "Vanilla RAG", H31: "HippoRAG2 31B", H4B: "HippoRAG2 4B", D4: "4B 증류 사전", D31: "31B 증류 사전",
         G: "gazcomp(PMI)", C: "comp", N: "noun", NNP: "nnp", E11: "compsp + 조각 몫 나눔"}


def exact_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def cmp(ds, a, b, col):
    A, B = data[(ds, a)], data[(ds, b)]
    qs = [q for q in A if q in B and A[q][col] != "" and B[q][col] != ""]
    n = len(qs)
    bb = sum(1 for q in qs if A[q][col] == "1" and B[q][col] == "0")
    cc = sum(1 for q in qs if A[q][col] == "0" and B[q][col] == "1")
    d = (bb - cc) / n
    se = math.sqrt(bb + cc - (bb - cc) ** 2 / n) / n
    acc_a = sum(int(A[q][col]) for q in qs) / n
    acc_b = sum(int(B[q][col]) for q in qs) / n
    return dict(n=n, a=acc_a, b=acc_b, d=100 * d, lo=100 * (d - 1.96 * se), hi=100 * (d + 1.96 * se),
                hi975=100 * (d + 2.2414 * se), p=exact_p(bb, cc))


def verdict(r, alpha):
    if r["p"] >= alpha:
        return "ns"
    return "A>B" if r["d"] > 0 else "A<B"


def best_light(ds):
    cands = [NNP, N, C, G]
    return max(cands, key=lambda s: cmp(ds, s, V, "gpt_acc")["a"])


# 1) 판정 비교 목록 (<표 51>). 코퍼스마다 첫 집합이 혼합 집합이며 H1은 혼합 집합에서만 판정한다
CORPORA = {"wiki_ko": ("wiki_ko",), "admin": ("admin_full", "admin_hard"),
           "finlaw": ("finlaw_full", "finlaw_hard"), "law": ("law_multi", "law_hard")}


def comparisons(corpus):
    sets = CORPORA[corpus]
    rows = []
    rows += [("H1", C, V, sets[0], 0.025), ("H1", G, V, sets[0], 0.025)]
    for ds in sets:
        rows += [("H2", E11, C, ds, 0.05), ("H2", E11, N, ds, 0.05)]
    for ds in sets:
        rows += [("H3(가)", C, H31, ds, 0.05), ("H3(가)", G, H31, ds, 0.05),
                 ("H3(가)", G, D4, ds, 0.05), ("H3(가)", G, D31, ds, 0.05)]
    for ds in sets:
        bl = best_light(ds)
        for llm in (H31, H4B, D4, D31):
            dup = (bl in (C, G) and llm == H31) or (bl == G and llm in (D4, D31))
            if not dup:
                rows.append(("H3(나)", bl, llm, ds, 0.05))
    for ds in sets:
        for dd in (D4, D31):
            for hh in (H31, H4B):
                rows.append(("비용 분석", dd, hh, ds, 0.05))
    # 대표 구성 대 HippoRAG2 4B 가운데 H3 (나)와 겹치지 않는 것
    for ds in sets:
        bl = best_light(ds)
        for rep in (C, G):
            if rep != bl:
                rows.append(("비용 분석", rep, H4B, ds, 0.05))
    return rows


print("## 1. 판정 비교의 지표별 검정 (GPT-Acc 대 Contain, 행정문서는 R@5도)")
tot_same = tot = 0
for corpus in CORPORA:
    same = 0
    rows = comparisons(corpus)
    print(f"\n### {corpus}: {len(rows)}개 비교")
    print("가설|비교|집합|GPT-Acc 차이 [95% CI] (p)|Contain 차이 (p)|R@5 차이 (p)|유의성 판정")
    for hyp, a, b, ds, alpha in rows:
        g = cmp(ds, a, b, "gpt_acc")
        c = cmp(ds, a, b, "contain")
        r = cmp(ds, a, b, "r5") if corpus == "admin" else None
        s = verdict(g, alpha) == verdict(c, alpha)
        same += s
        r5 = f"{r['d']:+.1f} ({r['p']:.3g})" if r else "—"
        print(f"{hyp}|{SHORT[a]} 대 {SHORT[b]}|{ds}|{g['d']:+.1f} [{g['lo']:+.1f}, {g['hi']:+.1f}] ({g['p']:.3g})|"
              f"{c['d']:+.1f} ({c['p']:.3g})|{r5}|{'같음' if s else '다름'}")
    print(f"=> {corpus}: 같음 {same} / {len(rows)}")
    tot_same += same
    tot += len(rows)
print(f"\n=> 네 코퍼스 합계: 같음 {tot_same} / {tot}")

print("\n## 2. 행정문서 HippoRAG2 4B 대 대표 구성 (GPT-Acc / Contain / R@5)")
for ds in ("admin_full", "admin_hard"):
    for a in (C, G):
        out = []
        for col in ("gpt_acc", "contain", "r5"):
            r = cmp(ds, H4B, a, col)
            out.append(f"{col} {r['d']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}] (p={r['p']:.3g})")
        print(f"{ds}|HippoRAG2 4B 대 {SHORT[a]}|" + " / ".join(out))

print("\n## 3. H4를 Contain으로 판정 (차이 = HippoRAG2 − 대표 구성)")
for ds in ("wiki_ko", "admin_full", "finlaw_full", "law_multi"):
    for hh in (H31, H4B):
        for a in (C, G):
            g = cmp(ds, hh, a, "gpt_acc")
            c = cmp(ds, hh, a, "contain")
            th10, th5 = c["a"] * 10, c["a"] * 5
            ok = "낮지 않음" if c["hi"] < th10 else "미확인"
            ok975 = "낮지 않음" if c["hi975"] < th10 else "미확인"
            print(f"{ds}|{SHORT[hh]} 대 {SHORT[a]}|GPT 상한 {g['hi']:.1f} 기준 {g['a']*10:.1f}|"
                  f"Contain {c['a']:.3f} 대 {c['b']:.3f}, 차이 {c['d']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}], 97.5% 상한 {c['hi975']:.1f}, "
                  f"기준10% {th10:.1f} (5% {th5:.1f}) → {ok} (97.5%: {ok975})")

print("\n## 4. RQ3 선택 규칙 ① (그래프 방식 대 Vanilla RAG, 보정 없는 0.05)")
for ds in ("wiki_ko", "admin_full", "finlaw_full", "law_multi"):
    for a in (C, G, H31, H4B):
        g = cmp(ds, a, V, "gpt_acc")
        c = cmp(ds, a, V, "contain")
        print(f"{ds}|{SHORT[a]} 대 Vanilla|GPT {g['d']:+.1f} (p={g['p']:.3g}) / Contain {c['d']:+.1f} (p={c['p']:.3g})")

print("\n## 5. 판정자와 Contain의 문항 단위 일치 (10개 비교 시스템)")
cnt = defaultdict(lambda: [0, 0, 0, 0])
for (ds, sysname), qs in data.items():
    if sysname not in TEN:
        continue
    for r in qs.values():
        if r["contain"] == "" or r["gpt_acc"] == "":
            continue
        g, c = int(r["gpt_acc"]), int(r["contain"])
        k = "finlaw+law" if ds.startswith(("finlaw", "law")) else "wiki+admin"
        for key in (ds, k):
            cnt[key][{(1, 1): 0, (1, 0): 1, (0, 1): 2, (0, 0): 3}[(g, c)]] += 1
for k in sorted(cnt):
    a, b, c, d = cnt[k]
    n = a + b + c + d
    po = (a + d) / n
    pg, pc = (a + b) / n, (a + c) / n
    pe = pg * pc + (1 - pg) * (1 - pc)
    print(f"{k}|n={n}|일치 {po:.3f}|카파 {(po - pe) / (1 - pe):.3f}|판정자 정답·Contain 오답 {b}|판정자 오답·Contain 정답 {c}")
