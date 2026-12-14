"""원고 41단계(2026-12-14)의 가설 2·4와 RQ3 방식 선택, 연결 규칙 보정 전후 비교가 함께 쓰는 읽기·검정 함수 (README 11절).

모든 값은 저장소의 문항별 결과(results/track_02/)에서 다시 센다. 정답률은 gpt-4o 판정(gpt4o)이다.
  - wiki_ko: LinearRAG 계열은 {폴더}_wiki_ko_v2, Vanilla RAG·HippoRAG2 는 {폴더}_wiki_ko
  - admin full·hard: results/track_02/admin2_seq1/{폴더}_admin2_{full|hard}.json (새 집합 312·87문항, 한 스레드 값)
  - 판례 hard(260문항): law_multi 결과에서 data/law_ko/questions_law_hard_ids.json 으로 자른다(corpora_common.law_hard_ids)
"""
import math

from corpora_common import RES, J, law_hard_ids, pred

FOLDER = {"Vanilla RAG": "vanillarag", "HippoRAG2 31B": "graphrag-org-fix", "HippoRAG2 4B": "graphrag-4b-fix",
          "nnp": "linearrag-org-nnp", "noun": "linearrag-new-noun", "comp": "linearrag-new-comp", "통계 사전": "linearrag-new-gazcomp",
          "compsp": "linearrag-new-compsp", "compsp + 조각 몫 나눔": "linearrag-new-compsp-piecewt"}
WIKI_FOLDER = {"HippoRAG2 4B": "graphrag-4bv2-fix"}
NAME = {"wiki_ko": "wiki_ko", "admin_full": "admin full", "admin_hard": "admin hard", "admin_single": "admin single",
        "finlaw_full": "finlaw full", "finlaw_hard": "finlaw hard", "finlaw_single": "finlaw single",
        "law_multi": "law multi", "law_hard": "law hard", "law_single": "law single"}
# 코퍼스 → (다중 도약 혼합 집합, 탐색 필수 집합(hard), 단일 도약 집합)
CORPORA = {"wiki_ko": ("wiki_ko", None, None), "행정문서": ("admin_full", "admin_hard", "admin_single"),
           "금융·법률 문서": ("finlaw_full", "finlaw_hard", "finlaw_single"), "판례": ("law_multi", "law_hard", "law_single")}


def gpt(system, ds):
    """문항 ID → gpt-4o 판정(bool)"""
    if ds == "wiki_ko":
        f = WIKI_FOLDER.get(system, FOLDER[system])
        p = RES / f"{f}_wiki_ko_v2" / "predictions.json"
        rows = J(p if p.exists() else RES / f"{f}_wiki_ko" / "predictions.json")
        return {str(r["id"]): bool(r["gpt4o"]) for r in rows}
    if ds == "law_hard":
        rows = pred(FOLDER[system], "law_multi")
        return {i: bool(rows[i]["gpt4o"]) for i in law_hard_ids()}
    return {i: bool(r["gpt4o"]) for i, r in pred(FOLDER[system], ds).items()}


def pair(a, b):
    """짝지은 비교. 차이 = A − B. Wald 95%·97.5% 구간(짝지은 비율 차이), 정확 McNemar 양측 p"""
    assert set(a) == set(b), "두 조건의 문항 ID가 다르다"
    ids = sorted(a)
    n = len(ids)
    x = sum(1 for i in ids if a[i] and not b[i])
    y = sum(1 for i in ids if b[i] and not a[i])
    m = x + y
    p = 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, k) for k in range(min(x, y) + 1)) / 2 ** m)
    d = (x - y) / n
    se = math.sqrt(max(x + y - (x - y) ** 2 / n, 0)) / n
    return {"n": n, "A": sum(a[i] for i in ids) / n, "B": sum(b[i] for i in ids) / n, "b": x, "c": y, "d": 100 * d, "p": p,
            "lo": 100 * (d - 1.96 * se), "hi": 100 * (d + 1.96 * se), "hi975": 100 * (d + 2.2414 * se)}


def fp(p):
    """원고 표기: < 0.001, 0.0xx(0.1 미만은 세 자리), 0.xx, 1"""
    if p < 0.001:
        return "< 0.001"
    if p >= 0.995:
        return "1"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def fd(x):
    return f"{x:+.1f}".replace("-", "−")
