"""금융·법률 문서와 판례(원고 제4장 제6절, 부록 D)의 표 재생성 스크립트가 함께 쓰는 경로와 검정 함수 (2026-12-10, README 9절).

원고 쪽 스크립트(tools/ms33/, tools/multi151/, tools/law_v2/)를 저장소의 결과 폴더를 읽도록 옮긴 것이다. 계산은 바꾸지 않았다.
  - 단일 도약 두 집합은 질문·정답 문장 없이 ID 파일(questions_single151_ids.json, questions_law_single_ids.json)의 정답 문서로 R@5 를 센다.
  - 판례 hard 는 원고 정의(Vanilla RAG 상위 5에 판례 B 없음) 260문항으로 law_multi 결과에서 자른다(data/law_ko/questions_law_hard_ids.json 과 같다).
  - 행정문서 다중 도약(admin full·hard)은 2026-12-12부터 새 집합(312·87문항, 한 스레드 값)이다(pred() 참조, 공유 문서 132절).
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "track_02"
RT = RES / "p1_retrieval"
DATA = ROOT / "data"


def J(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def mcnemar(a, b):
    """a, b: 같은 순서의 bool 목록. (A만 맞음 수, B만 맞음 수, 차이 %p, 95% CI 하한·상한 %p, 정확 양측 p).
    원고 쪽 tools/multi151/verify_results.mcnemar 와 같다(CI 는 analysis/common.mcnemar 와 같은 식)."""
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


ADMIN2 = {"admin_full": "admin2_full", "admin_hard": "admin2_hard"}


def pred(s, ds):
    """results/track_02/{시스템}_{집합}/predictions.json → 문항 ID → 행.
    행정문서 다중 도약(admin_full·admin_hard)은 2026-12-12부터 새 집합(312·87문항, 한 스레드 값)의 results/track_02/admin2_seq1/{시스템}_admin2_{full|hard}.json"""
    if ds in ADMIN2:
        return {str(r["id"]): r for r in J(RES / "admin2_seq1" / f"{s}_{ADMIN2[ds]}.json")}
    return {str(r["id"]): r for r in J(RES / f"{s}_{ds}" / "predictions.json")}


def law_hard_ids():
    """판례 hard 260: law_multi 가운데 Vanilla RAG 상위 5에 판례 B(docs[1])가 없는 문항 (정렬한 ID 목록)"""
    QM = {str(q["id"]): q for q in J(DATA / "law_ko/questions_law_multi.json")}
    VM = pred("vanillarag", "law_multi")
    ids = sorted(i for i, q in QM.items() if str(q["docs"][1]) not in set(map(str, VM[i]["retrieved"][:5])))
    assert ids == sorted(J(DATA / "law_ko/questions_law_hard_ids.json")), "questions_law_hard_ids.json 과 다르다"
    return ids
