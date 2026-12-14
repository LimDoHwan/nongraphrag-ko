"""제출용 문항별 결과 CSV (2026-11-02 원고 요청, 공유 문서 26절. 2026-12-10 금융·법률 문서와 판례 추가, 공유 문서 110절).

학과 제출 자료의 "데이터 파일(CSV)"용으로, 원고 검정에 쓴 문항별 결과를 긴 형식(한 행 = 집합 × 시스템 × 문항)으로 낸다.
열 설명(데이터 딕셔너리)은 analysis/item_level_data_dictionary.md이며, 출력 폴더에 데이터딕셔너리.md로 함께 복사한다.
표 번호는 원고 41단계의 번호이다(<표 19>·<표 27>·<표 28>은 39단계와 같고, 계수 시험은 부록 A <표 41>·<표 42>). 값은 2026-12-14 연결 규칙 보정 뒤이다(README 11절).

2026-12-12(공유 문서 132절): admin full·hard 는 행정문서 다중 도약의 새 집합(312·87문항, 한 스레드 값, results/track_02/admin2_seq1/)으로 바꿨다.
  - 새 집합에서 실행한 시스템만 행이 있다(10개 비교 시스템 + compsp + compsp + dense0.5 + PRF(문장)). 응답 없이 검색만 있는
    comp 검색 조정 다섯 구성은 r5 만 있고 gpt_acc·contain 은 빈칸이다.
  - 스윕은 한 스레드 계수 시험(pnw_sweep_admin2_seq1/, admin single 은 pnw_sweep_seq1/), 스윕 확인용은 그 계수 시험의
    full 최고 계수와 기본값 0.05(comp 0.05·1.0, 4B 증류 사전 0.05·0.7).
  - 옛 집합(279·103문항)과 옛 4스레드 스윕의 행은 뺐다(2026-11-02·12-10에 낸 파일의 그 부분은 git 이력에 있음).

- 문항별결과_시스템.csv : 통합 결과표(RESULTS.md)의 23행(17개 시스템 + ☆ 탐색 조건 6개) × wiki_ko·admin 4개 집합(원고 <표 19>의 행은 모두 여기에 들어 있다),
                          이어서 금융·법률 문서 11개 시스템 × 3개 집합(<표 27>), 판례 13개 시스템 × 3개 집합(<표 28>)
- 문항별결과_스윕.csv   : 문단 가중 계수 스윕, 8개 계열 × 계수 11단계 × 집합의 R@5. admin 3개 집합(부록 A <표 41>) 다음에 금융·법률 3개·판례 3개 집합(<표 33>)
- 문항별결과_스윕확인용.csv : 스윕 중 GPT-Acc를 확인용으로 낸 4개 점(comp 0.05·1.0, 4B 증류 사전 0.05·0.7) × admin 3개 집합

문항별결과_시스템.csv 의 wiki_ko·admin single 부분은 2026-11-02(그래프 두 행은 2026-12-07)에 낸 파일과 같다. 두 코퍼스의 행은 그 뒤에 붙는다.
admin 스윕(single 포함)과 스윕 확인용은 2026-12-12부터 한 스레드 계수 시험의 값이다.
판례 hard는 원고 정의(law_multi 가운데 Vanilla RAG 상위 5에 판례 B가 없는 260문항, data/law_ko/questions_law_hard_ids.json)로 law_multi 결과에서 자른다.
판례 단일 도약은 정답이 문장형이라 원고가 Contain을 내지 않으므로 contain 칸을 비운다.

질의·정답 문장은 넣지 않고 문항 ID로만 식별한다(AI 허브 원본 질의응답 재배포 금지).
UTF-8(BOM 포함)로 써서 Excel에서 한글이 깨지지 않게 한다.
쓴 뒤 CSV를 다시 읽어 집계한 값을 analysis/reference/appendix_b.csv(통합 결과표 17개 시스템 행의 기준값)와
analysis/reference/corpora_tables.csv(원고 <표 27>·<표 28>의 GPT-Acc·R@5)와 대조한다.

실행: python analysis/item_level_csv.py [--out 출력 폴더]   (기본 출력: item_level/)
"""
import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

from common import DATASETS, RESULTS, ROOT, _admin2_supporting, has, load, systems

EXPLORE = list(csv.DictReader(open(ROOT / "analysis" / "systems_explore.csv", encoding="utf-8")))
# 탐색 행 중 ◆와 같은 응답 조건(출력 한도 2,000)으로 생성한 행 (integrated_table.py와 같음)
EXPLORE_LONG = {"compsp", "gazcompsp(PMI)", "gazcompsp(4B 증류 NER+RE)", "gazcompsp(31B 증류 NER+RE)",
                "compsp +dense0.5 +PRF(문장)", "compsp + 조각 몫 나눔"}
SETS = ["admin_single", "admin_full", "admin_hard"]
# 스윕 파일 접두어 → (계열 이름, PRF(문장) 사용, 통합 결과표의 대응 시스템)
SERIES = {
    "comp": ("comp", 0, "comp"),
    "noun": ("noun", 0, "noun"),
    "gazcomp": ("gazcomp(PMI)", 0, "gazcomp(PMI)"),
    "gazcomp_llm4b": ("4B 증류 사전", 0, "gazcomp(4B 증류 NER+RE)"),
    "gazcomp_llm": ("31B 증류 사전", 0, "gazcomp(31B 증류 NER+RE)"),
    "compsp": ("compsp (탐색 조건)", 0, "compsp"),
    "comp_prf": ("comp + PRF(문장)", 1, "comp"),
    "gazcomp_llm4b_prf": ("4B 증류 사전 + PRF(문장)", 1, "gazcomp(4B 증류 NER+RE)"),
}
# 한 스레드 계수 시험의 확인용 점(admin2_seq1/{폴더}_{집합}.json). 0.05 도 계수 시험의 상위 5로 응답을 다시 생성한 것이다
# 탐색 조건의 번호(system_no). 2026-12-14에 E5~E8·E10을 지웠으므로(README 11절) 남은 행은 처음 번호를 그대로 쓰고,
# compsp + 조각 몫 나눔은 E11 로 둔다(번호가 당겨지지 않게)
EXPLORE_NO = {"compsp": "E1", "gazcompsp(PMI)": "E2", "gazcompsp(4B 증류 NER+RE)": "E3", "gazcompsp(31B 증류 NER+RE)": "E4",
              "compsp +dense0.5 +PRF(문장)": "E9", "compsp + 조각 몫 나눔": "E11"}
CONFIRM = [("linearrag-new-comp-sweepseq1-pnw0.05", "comp", "0.05"), ("linearrag-new-comp-sweepseq1-pnw0.1", "comp", "0.1"),
           ("linearrag-new-gazcomp-llm4b-sweepseq1-pnw0.05", "4B 증류 사전", "0.05"),
           ("linearrag-new-gazcomp-llm4b-sweepseq1-pnw2.0", "4B 증류 사전", "2.0")]
# 스윕 파일: admin single 은 pnw_sweep_seq1/{접두}_admin_single.json, full·hard 는 pnw_sweep_admin2_seq1/{접두}_admin2_{full|hard}.json
ADMIN_SWEEP = {"admin_single": ("pnw_sweep_seq1", "admin_single"), "admin_full": ("pnw_sweep_admin2_seq1", "admin2_full"),
               "admin_hard": ("pnw_sweep_admin2_seq1", "admin2_hard")}

# 금융·법률 문서와 판례(원고 제4장 제6절). 결과 폴더는 analysis/systems_corpora.csv, 시스템 번호·이름은 wiki_ko·admin 행과 같게 맞춘다.
CORPORA = list(csv.DictReader(open(ROOT / "analysis" / "systems_corpora.csv", encoding="utf-8")))
CORPUS_SETS = {"finlaw": ["finlaw_single", "finlaw_full", "finlaw_hard"], "law": ["law_single", "law_multi", "law_hard"]}
CONTROL_NO = {"graphrag-31bnocase-fix": "L1", "graphrag-4bnocase-fix": "L2"}   # 판례의 대조 그래프(사건번호 지움)
SWEEP_DIR = {"finlaw": "pnw_sweep_finlaw", "law": "pnw_sweep_law"}
DATA = ROOT / "data"


def b(v):
    return "" if v is None else int(v)


def write(path, head, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)
    print(f"{path.name}: {len(rows)}행")


def system_rows():
    out = []
    for s in systems():
        group = "비교 시스템(◆)" if s["main10"] == "1" else "기타 시스템"
        tokens = 2000 if s["main10"] == "1" else 256
        out.append((s["no"], s["name"], group, tokens, s))
    for i, r in enumerate(EXPLORE, 1):
        out.append((EXPLORE_NO.get(r["name"], f"E{i}"), r["name"], "탐색 조건(☆)", 2000 if r["name"] in EXPLORE_LONG else 256, r))
    return out


def supporting(ds):
    if ds != "admin_single":
        sup = _admin2_supporting()
        return {i: sup[i] for i in load("Vanilla RAG", ds)}
    rows = json.load(open(RESULTS / f"vanillarag_{ds}" / "predictions.json", encoding="utf-8"))
    return {r["id"]: set(map(str, r["supporting"])) for r in rows}


def jl(p):
    return json.load(open(p, encoding="utf-8"))


def corpus_gold():
    """두 코퍼스 집합의 문항 ID → 정답 문서 집합 (질문 파일 기준. 결과 파일의 supporting과 같은지는 corpus_load에서 확인)"""
    g = {"finlaw_single": {q["id"]: set(map(str, q["docs"])) for q in jl(DATA / "finlaw_ko" / "questions_single151_ids.json")},
         "finlaw_full": {q["id"]: set(map(str, q["docs"])) for q in jl(DATA / "finlaw_ko" / "questions_multi151_full.json")},
         "finlaw_hard": {q["id"]: set(map(str, q["docs"])) for q in jl(DATA / "finlaw_ko" / "questions_multi151_hard.json")},
         "law_single": {q["id"]: set(map(str, q["supporting_facts"])) for q in jl(DATA / "law_ko" / "questions_law_single_ids.json")},
         "law_multi": {q["id"]: set(map(str, q["supporting_facts"])) for q in jl(DATA / "law_ko" / "questions_law_multi.json")}}
    hard = set(jl(DATA / "law_ko" / "questions_law_hard_ids.json"))
    g["law_hard"] = {i: v for i, v in g["law_multi"].items() if i in hard}
    assert len(g["law_hard"]) == 260
    return g


GOLD = None


def corpus_load(folder, ds):
    """문항 ID → {"acc", "contain", "r5"}. 판례 hard는 law_multi 결과에서 260문항을 자르고, 판례 단일 도약의 contain은 None(빈칸)."""
    global GOLD
    GOLD = GOLD or corpus_gold()
    src = "law_multi" if ds == "law_hard" else ds
    g = GOLD[ds]
    out = {}
    for r in jl(RESULTS / f"{folder}_{src}" / "predictions.json"):
        if r["id"] not in g:
            continue
        assert set(map(str, r["supporting"])) == g[r["id"]], (folder, ds, r["id"])
        out[r["id"]] = {"acc": bool(r["gpt4o"]), "contain": None if ds == "law_single" else bool(r["contain"]),
                        "r5": g[r["id"]] <= set(map(str, r["retrieved"][:5]))}
    assert set(out) == set(g), (folder, ds, len(out), len(g))
    return out


def corpus_system_rows():
    """[(코퍼스, system_no, system, system_group, 결과 폴더)] — 번호·이름·구분은 wiki_ko·admin 행과 같게"""
    by_folder = {}
    for no, name, group, _, row in system_rows():
        by_folder.setdefault(row["admin_folder"], (no, name, group))
    out = []
    for corpus in CORPUS_SETS:
        for r in CORPORA:
            if r[corpus] != "1" or not (RESULTS / f"{r['folder']}_{CORPUS_SETS[corpus][0]}" / "predictions.json").exists():
                continue   # 검색만 한 탐색 조건(사건번호 규칙)은 응답이 없어 넣지 않는다
            if r["folder"] in CONTROL_NO:
                no, name, group = CONTROL_NO[r["folder"]], r["name"], "대조 조건(판례)"
            else:
                no, name, group = by_folder[r["folder"]]
                if r["folder"] in ("linearrag-new-compsp", "linearrag-new-compsp-piecewt"):   # 두 코퍼스에는 10개 비교 시스템에 compsp를 더한 11개를 적용했다(원고 제3장 제3절 4항). 2026-12-14: H2 판정 조건 compsp + 조각 몫 나눔도
                    group = "추가 시스템"
            out.append((corpus, no, name, group, r["folder"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "item_level"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. 시스템 × 집합 × 문항
    rows = []
    for no, name, group, tokens, row in system_rows():
        for d in DATASETS:
            if not has(row, d, answers=False):   # admin full·hard: 새 집합에서 실행하지 않은 시스템
                continue
            for qid, v in sorted(load(row, d).items()):   # 검색만 있는 구성은 gpt_acc·contain 이 빈칸
                rows.append([d, no, name, group, tokens, qid, b(v["acc"]), b(v["contain"]), b(v["r5"])])
    for corpus, no, name, group, fld in corpus_system_rows():   # 금융·법률 문서, 판례 (응답 조건은 ◆와 같음)
        for d in CORPUS_SETS[corpus]:
            for qid, v in sorted(corpus_load(fld, d).items()):
                rows.append([d, no, name, group, 2000, qid, int(v["acc"]), b(v["contain"]), b(v["r5"])])
    write(out / "문항별결과_시스템.csv",
          ["dataset", "system_no", "system", "system_group", "answer_max_tokens", "question_id",
           "gpt_acc", "contain", "r5"], rows)

    # 2. 스윕 (검색만, R@5)
    sup = {d: supporting(d) for d in SETS}
    rows = []
    for key, (series, prf, base) in SERIES.items():
        for d in SETS:
            folder, src = ADMIN_SWEEP[d]
            j = json.load(open(RESULTS / folder / f"{key}_{src}.json", encoding="utf-8"))
            for pnw, top in j["top5"].items():
                for qid, t in sorted(top.items()):
                    rows.append([d, series, base, prf, pnw, qid, int(sup[d][qid] <= set(map(str, t[:5])))])
    global GOLD
    GOLD = GOLD or corpus_gold()
    for corpus, sets in CORPUS_SETS.items():   # 금융·법률 문서, 판례 (원고 부록 A <표 42>; 판례 hard는 law_multi에서 자름)
        for key, (series, prf, base) in SERIES.items():
            for d in sets:
                src = "law_multi" if d == "law_hard" else d
                j = json.load(open(RESULTS / SWEEP_DIR[corpus] / f"{key}_{src}.json", encoding="utf-8"))
                for pnw, top in j["top5"].items():
                    assert set(GOLD[d]) <= set(top), (corpus, key, d, pnw)
                    for qid in sorted(GOLD[d]):
                        rows.append([d, series, base, prf, pnw, qid, int(GOLD[d][qid] <= set(map(str, top[qid][:5])))])
    write(out / "문항별결과_스윕.csv",
          ["dataset", "series", "base_system", "prf_sentence", "passage_node_weight", "question_id", "r5"], rows)

    # 3. 스윕 확인용 GPT-Acc (◆와 같은 응답 조건)
    rows = []
    for fld, series, pnw in CONFIRM:
        row = {"name": fld, "wiki_folder": "", "admin_folder": fld}
        for d in SETS:
            for qid, v in sorted(load(row, d).items()):
                rows.append([d, series, pnw, qid, int(v["acc"]), int(v["contain"]), b(v["r5"])])
    write(out / "문항별결과_스윕확인용.csv",
          ["dataset", "series", "passage_node_weight", "question_id", "gpt_acc", "contain", "r5"], rows)

    shutil.copyfile(ROOT / "analysis" / "item_level_data_dictionary.md", out / "데이터딕셔너리.md")
    verify(out)
    verify(out, "corpora_tables.csv", "원고 <표 27>·<표 28>")
    verify_sweep(out)


def verify(out, ref_name="appendix_b.csv", label="통합 결과표"):
    """시스템 CSV를 다시 읽어 집계하고 기준값(analysis/reference/의 파일)과 대조한다.
    appendix_b.csv = 통합 결과표 17개 시스템 행, corpora_tables.csv = 원고 41단계 <표 27>·<표 28>의 GPT-Acc·R@5(조각 몫 나눔 행 포함)."""
    agg = defaultdict(lambda: [0, 0, 0, 0, 0, 0])   # n, acc, contain 합, contain 수, r5 합, r5 수
    with open(out / "문항별결과_시스템.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            a = agg[(r["system"], r["dataset"])]
            if r["gpt_acc"] == "":   # 검색만 있는 구성(r5 만)
                a[4] += int(r["r5"])
                a[5] += 1
                continue
            a[0] += 1
            a[1] += int(r["gpt_acc"])
            if r["contain"] != "":
                a[2] += int(r["contain"])
                a[3] += 1
            if r["r5"] != "":
                a[4] += int(r["r5"])
                a[5] += 1
    ref = list(csv.DictReader(open(ROOT / "analysis" / "reference" / ref_name, encoding="utf-8")))
    bad = cells = 0
    for r in ref:
        for col, v in r.items():
            if col == "name" or not v:
                continue
            d, m = col.rsplit("_", 1)
            n, acc, con, ncon, r5, nr5 = agg[(r["name"], d)]
            got = {"acc": acc / n if n else None, "contain": con / ncon if ncon else None, "r5": r5 / nr5 if nr5 else None}[m]
            cells += 1
            if got is None or f"{got:.3f}" != v:
                bad += 1
                print(f"  불일치: {r['name']} {col} 기준값 {v} / CSV {got}")
    print(f"{label} 기준값 대조: {cells}칸 중 불일치 {bad}칸")


def verify_sweep(out):
    """스윕 CSV의 두 코퍼스 부분을 다시 읽어, 계열별 혼합 집합 최고 계수(동률이면 작은 값)의 범위를 원고 부록 A <표 42> 첫 줄과 견준다.
    2026-12-14: 연결 규칙 보정 뒤 값(원고 41단계). 보정 전은 두 코퍼스 모두 0.2~1.0이었다(원고 40단계 <표 33>)."""
    expect = {"finlaw_full": "0.1~0.5", "law_multi": "0.05~1.0"}
    agg = defaultdict(lambda: [0, 0])
    with open(out / "문항별결과_스윕.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["dataset"] in expect:
                a = agg[(r["dataset"], r["series"], r["passage_node_weight"])]
                a[0] += 1
                a[1] += int(r["r5"])
    for d, e in expect.items():
        best = []
        for series in {s for (dd, s, _) in agg if dd == d}:
            pts = sorted(((float(p), p, v[1] / v[0]) for (dd, s, p), v in agg.items() if dd == d and s == series))
            top = max(v for _, _, v in pts)
            best.append(min((x, p) for x, p, v in pts if v == top))
        got = f"{min(best)[1]}~{max(best)[1]}"
        print(f"스윕 {d}: 8개 계열의 최고 계수 {got} (원고 부록 A <표 42> {e}) {'일치' if got == e else '불일치'}")


if __name__ == "__main__":
    main()
