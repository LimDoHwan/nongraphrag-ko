"""부록 C 보완 분석 (2026-11-21 심사 의견 반영, 원고 41단계 번호(가리키는 표 번호는 39단계와 같음), 2026-12-14. 값은 LinearRAG 연결 규칙 보정 뒤(README 11절)).

행정문서 다중 도약(admin full·hard)은 2026-12-12부터 새 집합(312·87문항, 한 스레드 값)이다(공유 문서 132절). hard는 full의
결과에서 적대적 필터를 통과한 문항만 잘라 쓴다(따로 실행하지 않음).

새 실험·모델 호출·판정 호출 없이 저장소의 문항별 결과(results/track_02/*/predictions.json)와
공개된 질의 파일만 쓴다. 검정은 다른 스크립트와 같은 common.mcnemar(정확 McNemar 양측, 95% 신뢰구간)이다.

  0  검산: 원고 본문의 수치 4건을 같은 함수로 재현
  1  부록 C <표 51> 판정 비교 34개(비교쌍 × 집합)의 지표별 검정: GPT-Acc, Contain, R@5(admin만).
     GPT-Acc와 Contain의 방향·유의성 판정이 같은 비교의 수(제4장 제7절, 부록 C 3.1).
     41단계 전의 비교 목록 34개이며, 원고 42단계 <표 51>의 목록은 contain_check.py가 낸다
  2  부록 C 3.2절(원고에서 빠진 표) GPT-Acc와 Contain의 문항 단위 일치(10개 비교 시스템): 2×2 건수, 일치율, Cohen의 카파
  3  부록 C <표 49> 적대적 필터 통과 87문항 대 제거 225문항(admin full의 문항별 결과를 문항 ID로 나눔)
  4  부록 C 3.3절(원고에서 빠진 표) 집합별 최고 정답률과의 격차(제4장 <표 19>의 값에서 계산한 서술적 관찰).
     일곱 집합의 격차는 corpora_ch5.py의 앞 블록(반올림하지 않은 정답률)이 낸다
  5  부록 C <표 52> 관계 그래프 구현 설정 민감도(행정문서 새 집합, 2026-12-12 추가): 네 조건의 그래프 성능, 주요 비교,
     그래프가 들어간 비교 48개의 판정이 네 조건에서 같은지. 입력 results/track_02/admin2_seq1/graphrag-{org|4b}-{fix|fix1x|syn437|syn5c8}_*

유의수준은 양측 0.05, H1만 코퍼스마다 0.05/2 = 0.025(원고 39단계 제3장 제5절. 34단계까지는 0.05/4 = 0.0125). 이 스크립트는 차이·신뢰구간·p만 내고,
가설의 판정(우위 확인 / 차이 미확인 / 열세 확인, 기각되지 않음)은 원고가 한다. 유의하지 않은 차이를
동등이나 비열등으로 해석하지 않는다.

실행: python analysis/supplementary_analysis.py
"""
import csv
import json
import statistics as st

from common import DATASETS, ROOT, fmt_p, load as _load, mcnemar, system, systems

VAN = "Vanilla RAG"
H31B = "HippoRAG2 (31B 그래프)"
H4B = "HippoRAG2 (4B 그래프)"
PMI = "gazcomp(PMI)"
D4B = "gazcomp(4B 증류 NER+RE)"
D31B = "gazcomp(31B 증류 NER+RE)"
MULTI = ["wiki_ko", "admin_full", "admin_hard"]
LABEL = {"acc": "GPT-Acc", "contain": "Contain", "r5": "R@5"}

with open(ROOT / "analysis" / "systems_explore.csv", encoding="utf-8") as _f:
    EXPLORE = {r["name"]: r for r in csv.DictReader(_f)}
MAIN10 = [s["name"] for s in systems() if s["main10"] == "1"]

# (가설, 유의수준, 비교쌍 A 대 B, 집합) — 원고 <표 18>의 판정 비교
PLAN = [
    ("H1", 0.025, [("comp", VAN), (PMI, VAN)], ["wiki_ko", "admin_full"]),
    ("H2", 0.05, [("compsp", "comp"), ("compsp", "noun")], MULTI),
    ("H3(가)", 0.05, [("comp", H31B), (PMI, H31B), (PMI, D4B), (PMI, D31B)], MULTI),
    ("H3(나)", 0.05, [("noun", H31B), ("noun", D4B), ("noun", D31B)], ["wiki_ko"]),
    ("비용 분석", 0.05, [(D4B, H31B), (D4B, H4B), (D31B, H31B)], MULTI),
]

_cache = {}


def load(name, ds):
    """문항 ID → {"acc", "contain", "r5"}. 탐색 조건(compsp)은 systems_explore.csv의 행으로 읽는다."""
    if (name, ds) not in _cache:
        _cache[(name, ds)] = _load(EXPLORE[name] if name in EXPLORE else system(name), ds)
    return _cache[(name, ds)]


def pp(x):
    return "0.0" if round(x, 1) == 0 else f"{x:+.1f}".replace("-", "−")


def diff_ci(d, lo, hi):
    return f"{pp(d)} [{pp(lo)}, {pp(hi)}]"


def sign(d):
    return (d > 0) - (d < 0)


# ------------------------------------------------------------------ 0. 검산
def verify():
    checks = [("comp", VAN, "wiki_ko", "+13.6 [+10.2, +17.0] (1.5e-14)"),
              ("comp", VAN, "admin_full", "−5.4 [−11.3, +0.4] (0.089)"),
              ("noun", H31B, "wiki_ko", "−0.4 [−2.6, +1.8] (0.79)"),
              ("compsp", "noun", "wiki_ko", "−1.1 [−2.3, +0.1] (0.11)")]
    print("## 0. 검산: 원고 수치의 재현 (GPT-Acc)\n")
    print("| 비교 (A 대 B) | 집합 | 원고 | 재계산 | 일치 |\n|:--|:--|:--|:--|:--:|")
    for a, b, ds, paper in checks:
        _, _, _, _, d, (lo, hi), p = mcnemar(load(a, ds), load(b, ds), "acc")
        got = f"{diff_ci(d, lo, hi)} ({fmt_p(p)})"
        print(f"| {a} 대 {b} | {ds} | {paper} | {got} | {'일치' if got == paper else '불일치'} |")


# ------------------------------------------------------------------ 1. <표 51>
def metric_crosscheck():
    print("\n## 1. 부록 C <표 51> 판정 비교의 지표별 검정: 차이(%p) [95% 신뢰구간] (p)\n")
    print("차이는 A − B. 굵은 글씨는 유의(양측 0.05, H1만 0.025). wiki_ko는 R@5를 산출하지 않는다.\n")
    print("| 가설 | 비교 (A 대 B) | 집합 | GPT-Acc | Contain | R@5 | 방향: GPT-Acc와 Contain | 유의성 판정: GPT-Acc와 Contain | 유의성 판정: GPT-Acc와 R@5 |")
    print("|:--|:--|:--|:--|:--|:--|:--:|:--:|:--:|")
    n = same_dir = same_verdict = r5_n = r5_same = wiki_n = wiki_same = 0
    for hyp, alpha, pairs, sets in PLAN:
        for a, b in pairs:
            for ds in sets:
                res = {}
                for key in ("acc", "contain", "r5"):
                    if key == "r5" and ds == "wiki_ko":
                        continue
                    _, _, _, _, d, (lo, hi), p = mcnemar(load(a, ds), load(b, ds), key)
                    verdict = sign(d) if p < alpha else 0      # 유의하면 방향(+1/−1), 아니면 0
                    star = "**" if p < alpha else ""
                    res[key] = (d, verdict, f"{star}{diff_ci(d, lo, hi)} ({fmt_p(p)}){star}")
                g, c, r = res["acc"], res["contain"], res.get("r5")
                dir_ok = sign(g[0]) == sign(c[0])
                ver_ok = g[1] == c[1]
                n += 1
                same_dir += dir_ok
                same_verdict += ver_ok
                if ds == "wiki_ko":
                    wiki_n += 1
                    wiki_same += ver_ok
                if r:
                    r5_n += 1
                    r5_same += g[1] == r[1]
                yn = lambda x: "같음" if x else "다름"
                print(f"| {hyp} | {a} 대 {b} | {ds} | {g[2]} | {c[2]} | {r[2] if r else '—'} | {yn(dir_ok)} | "
                      f"{yn(ver_ok)} | {yn(g[1] == r[1]) if r else '—'} |")
    print(f"\n비교 {n}개 가운데 GPT-Acc와 Contain의 유의성 판정(유의 여부와 유의할 때의 방향)이 같은 것 {same_verdict}개"
          f"(wiki_ko {wiki_same}/{wiki_n}, admin {same_verdict - wiki_same}/{n - wiki_n}), "
          f"차이의 방향이 다른 것 {n - same_dir}개. R@5가 있는 admin 비교 {r5_n}개 가운데 GPT-Acc와 유의성 판정이 다른 것 "
          f"{r5_n - r5_same}개.")


# ------------------------------------------------------------------ 2. 부록 C 3.2절
YESNO = {"예", "아니오", "아니요", "네", "아니"}


def agreement():
    with open(ROOT / "data" / "2wiki_ko" / "questions.json", encoding="utf-8") as f:
        yn = {q["id"] for q in json.load(f) if q["answer"].strip().strip(".").strip() in YESNO}

    def stats(pairs):
        n11 = sum(1 for g, c in pairs if g and c)
        n10 = sum(1 for g, c in pairs if g and not c)
        n01 = sum(1 for g, c in pairs if c and not g)
        n00 = len(pairs) - n11 - n10 - n01
        n = len(pairs)
        po = (n11 + n00) / n
        pg, pc = (n11 + n10) / n, (n11 + n01) / n
        pe = pg * pc + (1 - pg) * (1 - pc)
        return f"{n:,} | {n11:,} | {n10:,} | {n01:,} | {n00:,} | {po:.3f} | {(po - pe) / (1 - pe):.3f}"

    def pairs(ds, keep=lambda i: True):
        return [(v["acc"], v["contain"]) for name in MAIN10 for i, v in load(name, ds).items() if keep(i)]

    print("\n## 2. 부록 C 3.2절 정답률(GPT-Acc)과 Contain의 문항 단위 일치 (10개 비교 시스템, 원고에서 빠진 표)\n")
    print(f"예·아니오 정답: `data/2wiki_ko/questions.json`의 정답이 {sorted(YESNO)} 가운데 하나인 {len(yn)}문항.\n")
    print("| 집합 | 응답 수 | 둘 다 정답 | GPT-Acc만 정답 | Contain만 정답 | 둘 다 오답 | 일치율 | 카파 |")
    print("|:--|--:|--:|--:|--:|--:|--:|--:|")
    by = {ds: pairs(ds) for ds in DATASETS}
    wiki_no = pairs("wiki_ko", lambda i: i not in yn)
    print(f"| wiki_ko | {stats(by['wiki_ko'])} |")
    print(f"| wiki_ko (예·아니오 정답 {len(yn)}문항 제외) | {stats(wiki_no)} |")
    for ds in DATASETS[1:]:
        print(f"| {ds} | {stats(by[ds])} |")
    print(f"| 전체 | {stats(sum(by.values(), []))} |")
    print(f"| 전체 (wiki_ko의 예·아니오 정답 제외) | {stats(wiki_no + sum((by[d] for d in DATASETS[1:]), []))} |")
    print("\n합계 행은 10개 시스템의 응답을 한데 모아 계산한 값이다(같은 문항이 시스템마다 한 번씩 들어가므로 독립 표본이 아니다).")


# ------------------------------------------------------------------ 3. <표 49>
def filter_contrast():
    with open(ROOT / "data" / "admin_ko" / "questions_admin2_full.json", encoding="utf-8") as f:
        full = json.load(f)
    with open(ROOT / "data" / "admin_ko" / "questions_admin2_hard.json", encoding="utf-8") as f:
        hard_ids = {q["id"] for q in json.load(f)}
    assert hard_ids == {q["id"] for q in full if q["hard"]}
    passed = [q for q in full if q["id"] in hard_ids]
    removed = [q for q in full if q["id"] not in hard_ids]

    print(f"\n## 3. 부록 C <표 49> 적대적 필터 통과 문항과 제거 문항의 대조 (admin full 실행 기준)\n")
    print(f"| 구분 | 통과 {len(passed)}문항 | 제거 {len(removed)}문항 |\n|:--|--:|--:|")
    for label, f in [("질의 글자 수", lambda q: len(q["question"])), ("연결어 글자 수", lambda q: len(q["bridge"])),
                     ("정답 글자 수", lambda q: len(q["answer"]))]:
        a, b = [f(q) for q in passed], [f(q) for q in removed]
        print(f"| {label} 평균 (중앙값) | {st.mean(a):.1f} ({st.median(a):g}) | {st.mean(b):.1f} ({st.median(b):g}) |")
    rate = lambda res, qs, k: sum(res[q["id"]][k] for q in qs) / len(qs)
    for name in MAIN10:
        F, H = load(name, "admin_full"), load(name, "admin_hard")
        assert all(F[i] == H[i] for i in H) and set(H) == hard_ids   # hard 는 full 의 결과를 잘라 쓴 것
        print(f"| {name}: GPT-Acc / R@5 | {rate(F, passed, 'acc'):.3f} / {rate(F, passed, 'r5'):.3f} | "
              f"{rate(F, removed, 'acc'):.3f} / {rate(F, removed, 'r5'):.3f} |")
    print(f"\n검정하지 않은 서술적 대조이다. admin hard는 admin full의 결과에서 통과 문항만 잘라 쓰므로 통과 문항의 값은 admin hard의 값과 같다.")


# ------------------------------------------------------------------ 4. 부록 C 3.3절
def gap_to_best():
    rate = lambda name, ds: round(sum(v["acc"] for v in load(name, ds).values()) / len(load(name, ds)), 3)
    best = {ds: max(rate(n, ds) for n in MAIN10) for ds in MULTI}
    print("\n## 4. 부록 C 3.3절 집합별 최고 정답률과의 격차 (%p, 원고에서 빠진 표)\n")
    print("| 시스템 | " + " | ".join(f"{ds} (최고 {best[ds]:.3f})" for ds in MULTI) + " | 가장 큰 격차 |")
    print("|:--|--:|--:|--:|--:|")
    for name in MAIN10 + ["compsp"]:
        gaps = [100 * (best[ds] - rate(name, ds)) for ds in MULTI]
        gaps = [max(g, 0.0) for g in gaps]          # 탐색 조건이 최고를 넘으면 0으로 둔다
        label = "(탐색 조건) compsp" if name == "compsp" else name
        print(f"| {label} | " + " | ".join(f"{g:.1f}" for g in gaps) + f" | {max(gaps):.1f} |")
    print("\n최고는 10개 비교 시스템 안에서의 값이며, 소수 셋째 자리로 반올림한 정답률(원고 <표 19>)에서 계산하였다. 검정하지 않은 서술적 관찰이다.")


# ------------------------------------------------------------------ 5. <표 52>
GCOND = [("fix", "(가) 본문"), ("fix1x", "(나) 사실 간선 1배"), ("syn437", "(다) d437bfb 재현"), ("syn5c8", "(라) d5c8329 재현")]
GRAPH = {"31B": ("org", H31B), "4B": ("4b", H4B)}


def gload(v, c, ds):
    key = (f"graphrag-{v}-{c}", ds)
    if key not in _cache:
        _cache[key] = _load({"name": key[0], "admin_folder": key[0], "wiki_folder": ""}, ds)
    return _cache[key]


def graph_sensitivity():
    sets = ["admin_full", "admin_hard"]
    print("\n## 5. 부록 C <표 52> 관계 그래프 구현 설정 민감도 (행정문서 새 집합, 탐색적)\n")
    print("(가) 본문 조건(이 저장소의 그래프 행), (나) 사실 간선만 1배, (다) 유사어 간선까지 원 규칙으로 맞춘 d437bfb 재현, (라) 같은 방식의 d5c8329 재현."
          " 필터는 본문 검색의 필터 결과를 다시 썼다(31B 필터 새 호출 없음). README 10절.\n")
    print("| 그래프 | 조건 | full GPT-Acc / R@5 / Contain | hard GPT-Acc / R@5 / Contain | (가) 대비 GPT-Acc full / hard |")
    print("|:--|:--|:--|:--|:--|")
    for g, (v, _) in GRAPH.items():
        for c, label in GCOND:
            cells = []
            for ds in sets:
                R = gload(v, c, ds)
                cells.append(" / ".join(f"{sum(x[k] for x in R.values()) / len(R):.3f}" for k in ("acc", "r5", "contain")))
            if c == "fix":
                vs = "—"
            else:
                vs = " / ".join(f"{pp(mcnemar(gload(v, c, ds), gload(v, 'fix', ds), 'acc')[4])} ({fmt_p(mcnemar(gload(v, c, ds), gload(v, 'fix', ds), 'acc')[6])})" for ds in sets)
            print(f"| {g} 그래프 | {label} | {cells[0]} | {cells[1]} | {vs} |")
    rows = [("comp", "31B", "admin_full", "acc"), ("comp", "31B", "admin_full", "r5"), ("comp", "31B", "admin_hard", "acc"),
            (PMI, "31B", "admin_full", "acc"), (D4B, "31B", "admin_full", "acc"), ("compsp", "31B", "admin_full", "acc"),
            ("comp +dense0.5 +PRF(문장)", "4B", "admin_full", "acc"), (PMI, "4B", "admin_full", "r5")]
    print("\n### 주요 비교: 차이(%p) (p), A − B\n")
    print("| 비교 (A 대 B) | 집합 | 지표 | " + " | ".join(l for _, l in GCOND) + " |")
    print("|:--|:--|:--|" + ":--|" * len(GCOND))
    for a, g, ds, key in rows:
        v, gname = GRAPH[g]
        cells = []
        for c, _ in GCOND:
            _, _, _, _, d, _, p = mcnemar(load(a, ds), gload(v, c, ds), key)
            cells.append(f"{pp(d)} ({fmt_p(p)})")
        print(f"| {a} 대 {g} 그래프 | {ds} | {LABEL[key]} | " + " | ".join(cells) + " |")
    A = ["comp", PMI, "compsp", "comp +dense0.5 +PRF(문장)", D4B, D31B]
    same = n = 0
    split = []
    for a in A:
        for g, (v, _) in GRAPH.items():
            for ds in sets:
                for key in ("acc", "r5"):
                    verdicts = []
                    for c, _ in GCOND:
                        _, _, _, _, d, _, p = mcnemar(load(a, ds), gload(v, c, ds), key)
                        verdicts.append(sign(d) if p < 0.05 else 0)
                    n += 1
                    if len(set(verdicts)) == 1:
                        same += 1
                    else:
                        split.append(f"{a} 대 {g} 그래프 {ds} {LABEL[key]} {verdicts}")
    print(f"\n그래프가 들어간 비교 {n}개(6개 시스템 × 31B·4B 그래프 × full·hard × GPT-Acc·R@5) 가운데 네 조건의 판정(유의 여부와 방향)이 같은 것 {same}개."
          " 갈린 것(판정: +1 A 우위, −1 B 우위, 0 차이 미확인, 조건 순서 (가)~(라)):")
    for x in split:
        print(f"- {x}")
    print("\nwiki_ko의 (가)·(나)(4B 그래프 대 31B 그래프 −1.6 (0.11), −2.2 (0.023))는 결과 폴더를 넣지 않아 README 8절의 표로만 제공한다.")


if __name__ == "__main__":
    print("# 부록 C 보완 분석 (기존 문항별 결과만 사용)\n")
    verify()
    metric_crosscheck()
    agreement()
    filter_contrast()
    gap_to_best()
    graph_sensitivity()
