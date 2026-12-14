"""분석 공용 함수: 시스템 목록과 문항별 결과를 읽는다.

결과 파일: results/track_02/{폴더}_{데이터셋}/predictions.json
  - gpt4o   : gpt-4o 판정 정오 (bool)
  - contain : 정답 문자열 포함 여부 (bool)
  - retrieved / supporting : 검색 상위 문서 ID / 정답 근거 문서 ID
R@5 는 정답 근거 문서가 모두 검색 상위 5개 안에 있으면 1 이다 (wiki_ko 는 산출하지 않음).

행정문서 다중 도약(admin_full·admin_hard)은 2026-12-12(원고 39단계, 공유 문서 132절)부터 새 집합이다:
  - 원고의 admin full = 312문항, admin hard = 87문항(실험 코드의 이름 admin2_full·admin2_hard), 검색은 모두 한 스레드 계산.
  - 문항별 결과: results/track_02/admin2_seq1/{admin 폴더}_admin2_{full|hard}.json (답·판정이 있는 12개 시스템과 그래프 설정 민감도)
  - 답 없이 검색만 있는 검색 조정 구성(comp 6개 구성 가운데 다섯): p1_retrieval_seq1/ 또는 pnw_sweep_admin2_seq1/ 의 상위 5 → R@5 만
    (load() 가 acc·contain 을 None 으로 돌려준다)
  - 새 집합에서 실행하지 않은 시스템(dict, gazet): has(row, "admin_full") 이 False. 옛 집합(279·103문항)의 결과는 git 이력(d33fc60 까지)에 있다.

2026-12-14(원고 41단계, 공유 문서 137~147절): LinearRAG 결과는 문서–엔티티 연결 규칙을 보정한 뒤의 값이다(README 11절).
  - 보정 뒤 다시 내지 않은 24개 시스템과 탐색 5행은 뺐다(systems.csv 의 번호는 그대로라 빈 번호가 있다).
  - comp 검색 조정 다섯 구성은 응답 칸을 지웠다: wiki_ko 결과가 없고(wiki_folder 빈칸), admin single 은 gpt4o·contain 이 null 이다.
    has(row, d) 는 이런 칸에서 False 이고(answers=False 면 admin single 의 R@5 는 True), load() 는 acc·contain 을 None 으로 돌려준다.
"""
import csv
import json
import math
from pathlib import Path

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "track_02"
DATASETS = ["wiki_ko", "admin_single", "admin_full", "admin_hard"]
ADMIN2 = {"admin_full": "admin2_full", "admin_hard": "admin2_hard"}
# 답 없이 검색만 있는 comp 검색 조정 구성: 한 스레드 계수 시험(pnw_sweep_admin2_seq1)의 (파일 접두, 계수). PRF(문서) 두 구성은 p1_retrieval_seq1
ADMIN2_SWEEP = {"linearrag-new-comp-pnw0.5": ("comp", "0.5"), "linearrag-new-comp-pnw1": ("comp", "1.0"),
                "linearrag-new-comp-pnw1-prf0.6sent": ("comp_prf", "1.0")}


def systems():
    """analysis/systems.csv → [{no, name, main10, wiki_folder, admin_folder, ...}]"""
    with open(ROOT / "analysis" / "systems.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def system(name):
    for s in systems():
        if s["name"] == name:
            return s
    raise KeyError(name)


def folder(sysrow, dataset):
    return sysrow["wiki_folder"] if dataset == "wiki_ko" else sysrow["admin_folder"]


def _admin2_supporting():
    qs = json.load(open(ROOT / "data" / "admin_ko" / "questions_admin2_full.json", encoding="utf-8"))
    return {q["id"]: set(map(str, q["supporting_facts"])) for q in qs}


def _admin2_retrieval(fold, dataset):
    """답 없이 검색만 있는 구성의 문항 ID → 상위 5. 없으면 None"""
    ds = ADMIN2[dataset]
    p = RESULTS / "p1_retrieval_seq1" / f"admin2_{fold}_{ds}.json"
    if p.exists():
        return {x["id"]: [str(d) for d in x["retrieved"][:5]] for x in json.load(open(p, encoding="utf-8"))["items"]}
    if fold in ADMIN2_SWEEP:
        key, pnw = ADMIN2_SWEEP[fold]
        top5 = json.load(open(RESULTS / "pnw_sweep_admin2_seq1" / f"{key}_{ds}.json", encoding="utf-8"))["top5"][pnw]
        return {i: [str(d) for d in v[:5]] for i, v in top5.items()}
    return None


def has(name_or_row, dataset, answers=True):
    """이 시스템의 결과가 있는가. admin_full·hard 는 새 집합에서 실행한 시스템만 True (answers=False 면 검색만 있는 구성도 True)"""
    row = system(name_or_row) if isinstance(name_or_row, str) else name_or_row
    if dataset not in ADMIN2:
        if dataset == "wiki_ko" and not row.get("wiki_folder"):
            return False                                   # 응답 칸을 지운 comp 검색 조정 구성(2026-12-14)
        if answers:
            p = RESULTS / f"{folder(row, dataset)}_{(row.get('wiki_dataset') or 'wiki_ko') if dataset == 'wiki_ko' else dataset}" / "predictions.json"
            if p.exists() and json.load(open(p, encoding="utf-8"))[0].get("gpt4o") is None:
                return False
        return True
    if (RESULTS / "admin2_seq1" / f"{row['admin_folder']}_{ADMIN2[dataset]}.json").exists():
        return True
    return (not answers) and _admin2_retrieval(row["admin_folder"], dataset) is not None


def load(name_or_row, dataset):
    """문항 ID → {"acc", "contain", "r5"} (r5 는 wiki_ko 에서 None, 검색만 있는 admin 구성은 acc·contain 이 None)"""
    row = system(name_or_row) if isinstance(name_or_row, str) else name_or_row
    if dataset in ADMIN2:
        path = RESULTS / "admin2_seq1" / f"{row['admin_folder']}_{ADMIN2[dataset]}.json"
        if not path.exists():
            ret = _admin2_retrieval(row["admin_folder"], dataset)
            if ret is None:
                raise FileNotFoundError(f"{row['name']}: 새 행정문서 집합({ADMIN2[dataset]})의 결과가 없다")
            sup = _admin2_supporting()
            return {i: {"acc": None, "contain": None, "r5": sup[i] <= set(v)} for i, v in ret.items()}
    else:
        suffix = (row.get("wiki_dataset") or "wiki_ko") if dataset == "wiki_ko" else dataset
        path = RESULTS / f"{folder(row, dataset)}_{suffix}" / "predictions.json"
        alt = RESULTS / "admin2_seq1" / f"{row['admin_folder']}_{dataset}.json"
        if dataset == "admin_single" and not path.exists() and alt.exists():
            path = alt   # H4 확인용 점의 admin single 응답(한 스레드 계수 시험의 상위 5로 생성, admin2_seq1/*-sweepseq1-*)
    out = {}
    for r in json.load(open(path, encoding="utf-8")):
        r5 = None
        if dataset != "wiki_ko":
            r5 = set(map(str, r["supporting"])) <= set(map(str, r["retrieved"][:5]))
        out[r["id"]] = {"acc": None if r.get("gpt4o") is None else bool(r["gpt4o"]),
                        "contain": None if r.get("contain") is None else bool(r["contain"]), "r5": r5}
    return out


def rate(res, key):
    vals = [v[key] for v in res.values()]
    if any(v is None for v in vals):
        return None   # 검색만 있는 구성의 GPT-Acc·Contain
    return sum(vals) / len(vals)


def mcnemar(a, b, key, ids=None):
    """짝지은 정확 McNemar(양측). 반환: A율, B율, b(A만), c(B만), 차이(%p), 95% CI(%p), p"""
    ids = sorted(a) if ids is None else ids
    assert set(ids) <= set(b), "두 조건의 문항 ID가 다르다"
    n = len(ids)
    bb = sum(1 for i in ids if a[i][key] and not b[i][key])
    cc = sum(1 for i in ids if b[i][key] and not a[i][key])
    p = binomtest(bb, bb + cc, 0.5).pvalue if bb + cc else 1.0
    ra = sum(a[i][key] for i in ids) / n
    rb = sum(b[i][key] for i in ids) / n
    d = (bb - cc) / n
    se = math.sqrt(max(bb + cc - (bb - cc) ** 2 / n, 0)) / n
    return ra, rb, bb, cc, 100 * d, (100 * (d - 1.96 * se), 100 * (d + 1.96 * se)), p


def fmt_p(p):
    return f"{p:.2g}" if p >= 1e-3 else f"{p:.1e}"
