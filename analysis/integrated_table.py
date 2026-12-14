"""통합 결과표 생성: 17개 시스템 + 탐색 실험 6개 행 → RESULTS.md (원고 제4장 제1절이 가리키는 표)

문항별 결과(results/track_02/*/predictions.json)에서 GPT-Acc·R@5·Contain을 다시 계산해 표 하나로 만든다.
값은 analysis/master_table.py(기준값 대조)·analysis/explore_compsp.py와 같은 계산이다.

실행: python analysis/integrated_table.py        # 저장소 루트의 RESULTS.md를 다시 쓴다
"""
import csv

from common import DATASETS, ROOT, has, load, rate, systems

COLS = [("wiki_ko", "acc"), ("wiki_ko", "contain"),
        ("admin_single", "acc"), ("admin_single", "r5"), ("admin_single", "contain"),
        ("admin_full", "acc"), ("admin_full", "r5"), ("admin_full", "contain"),
        ("admin_hard", "acc"), ("admin_hard", "r5"), ("admin_hard", "contain")]
HEAD = ["wiki GPT-Acc", "wiki Contain", "single GPT-Acc", "single R@5", "single Contain",
        "full GPT-Acc", "full R@5", "full Contain", "hard GPT-Acc", "hard R@5", "hard Contain"]
# 탐색 행 중 ◆와 같은 응답 조건(출력 한도 2,000)으로 생성한 행
EXPLORE_LONG = {"compsp", "gazcompsp(PMI)", "gazcompsp(4B 증류 NER+RE)", "gazcompsp(31B 증류 NER+RE)",
                "compsp +dense0.5 +PRF(문장)", "compsp + 조각 몫 나눔"}
# 2026-12-12: 옛 집합의 full·hard 를 다시 냈던 행의 ✎ 표시(2026-10-19)는 옛 집합을 빼면서 없앴다(git 이력 d33fc60 까지에 있음)

INTRO = """# 통합 결과표

이 파일은 `python analysis/integrated_table.py`로 만든다(직접 고치지 않는다). 모든 값은 `results/track_02/` 문항별 결과에서 다시 계산한 것이다.

- **LinearRAG 행은 2026-12-14 문서–엔티티 연결 규칙을 보정한 뒤의 값**이다(README 11절). 보정 뒤 다시 내지 않은 24개 시스템과 탐색 5행은 뺐다(원래 값은 git 이력 fae4298 까지와 `results/track_02/linkfix/문항별결과_시스템_원연결규칙.csv`).
- **행:** 17개 시스템(`analysis/systems.csv`의 순서) + 논문 가설 검정 이후의 탐색 실험 6개(☆, README 4절·11절. compsp + 조각 몫 나눔은 원고 41단계 H2의 판정 조건). 원고는 이 표를 싣지 않고 제4장 제1절에서 이 파일을 가리킨다(원고 28단계까지는 부록 B에 실었다). 원고 제4장 <표 19>의 행은 모두 이 표에 있다.
- **지표:** GPT-Acc(gpt-4o 판정), R@5(정답 근거 문서가 모두 상위 5개 안에 있으면 1. wiki_ko는 산출하지 않음), Contain(정답 문자열 포함).
- **문항 수:** wiki_ko 1,000 / admin single 300 / full 312 / hard 87.
- **admin full·hard는 행정문서 다중 도약의 새 집합**(2026-12-12, 원고 39단계)이며 검색은 모두 질의를 하나씩 차례로 처리한 한 스레드 계산이다(`results/track_02/admin2_seq1/`, README 5절). 새 집합에서 실행한 시스템만 값이 있고, 실행하지 않은 시스템은 —로 둔다. comp의 검색 조정 구성 가운데 다섯 구성은 R@5만 있다(admin full·hard는 응답을 생성하지 않았고, wiki_ko·admin single의 256토큰 응답 칸은 2026-12-14에 지웠다. 원고 41단계 부록 A 제3절·<표 40>). 옛 집합(full 279·hard 103문항)의 값은 git 이력(d33fc60 까지)에 있다.
- **◆ = 응답 생성 조건을 통일한 행**(QA 프롬프트 LinearRAG `QA_SYS`, 출력 한도 2,000토큰, temperature 0, 생성기 `gemma-4-31B-it`). 논문 비교에 쓰는 10개 시스템이다. **◆가 없는 행은 출력 한도 256토큰**으로 응답해 일부 답이 잘렸으므로 GPT-Acc·Contain은 참고값이다. R@5는 응답과 무관해 모든 행을 직접 비교할 수 있다.
- **☆** = 탐색 실험. `(2000)`은 ◆와 같은 응답 조건, `(256)`은 같은 검색 조정의 comp 행과 같은 256토큰 조건이다.
- **굵게** = 열별 최고(☆ 행 포함). wiki_ko의 LinearRAG 계열은 원 구현과 같은 입력 처리(`wiki_ko_v2`)로 낸 값이다.
"""


def main():
    rows = []
    for s in systems():
        mark = " ◆" if s["main10"] == "1" else ""
        rows.append((s["name"] + mark, s))
    with open(ROOT / "analysis" / "systems_explore.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cond = "2000" if r["name"] in EXPLORE_LONG else "256"
            rows.append((f"☆ {r['name']} ({cond})", r))
    vals = [[rate(load(r, d), m) if has(r, d, answers=(m != "r5")) else None for d, m in COLS] for _, r in rows]
    best = [max(v[j] for v in vals if v[j] is not None) for j in range(len(COLS))]
    out = [INTRO, "| 시스템 | " + " | ".join(HEAD) + " |", "|:--|" + "--:|" * len(COLS)]
    for (name, _), v in zip(rows, vals):
        cells = ["—" if x is None else (f"**{x:.3f}**" if abs(x - best[j]) < 1e-12 else f"{x:.3f}") for j, x in enumerate(v)]
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    (ROOT / "RESULTS.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"RESULTS.md: {len(rows)}행 × {len(COLS)}열")


if __name__ == "__main__":
    main()
