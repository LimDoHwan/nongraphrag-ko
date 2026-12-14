"""제4장 제4절 비용 표 재생성(원고 41단계 번호(가리키는 표 번호는 39단계와 같음), 2026-12-14. 값은 LinearRAG 연결 규칙 보정 뒤(README 11절)): 부록 B <표 44> 토큰, GPU-시간·화폐 환산(제4장 제4절 1항, 원고에서 빠진 표), wiki_ko ICER(제4장 제4절 3항, 원고에서 빠진 표), 행정문서 full ICER(제4장 제4절 3항 본문, 식 (8)), <표 25> 비용 구조.
비용은 생성형 LLM 비용(호출 수, 토큰, GPU-시간)에 한정하며 조직의 총운영비용이 아니다(원고 제3장 제4절, 부록 C <표 50>).

입력: analysis/cost_inputs.csv
  - 호출 수 = 문서 수 × 2 (OpenIE의 NER 1회 + RE 1회)
  - 입력 토큰 = 실제 요청을 재구성해 Gemma 4 토크나이저로 센 정확값
  - 출력 토큰 = 저장된 추출 결과를 재직렬화한 하한값 (4B wiki_ko 의 RE 는 서버 실측)
  - minutes = OpenIE 캐시 파일 생성 시각으로 복원한 처리 시간(동시 16요청, 공유 부하 포함, 잠정치)
    wiki_ko 는 처리 시간이 기록되지 않았다.
  - admin_full = admin full 코퍼스(11,072문서) 가운데 기존 10,554문서(2026-06 추출). admin_full_new = 2026-12에 따로 추출한
    새 정답 문서 518개(출력 토큰은 서버 실측). 새 문서는 장비·부하가 달라 GPU-시간·화폐 환산에 넣지 않는다(원고 부록 B <표 44> 주).
잠재가격: 2026-09-14 조회 클라우드 온디맨드 GPU 단가(USD/GPU·h), 제3장 <표 14>.

실행: python analysis/cost.py
"""
import csv

from common import ROOT, fmt_p, load, mcnemar, rate

LABEL = {"admin_full": "admin full (기존 문서)", "admin_full_new": "admin full (새 정답 문서)"}

PRICE = {  # 기준, 하한, 상한
    "RTX PRO 6000": (2.21, 1.69, 3.36),
    "RTX 4090": (0.44, 0.27, 0.74),
}


def rows():
    with open(ROOT / "analysis" / "cost_inputs.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    R = rows()
    print("## 부록 B <표 44> 색인 단계 토큰 수 (OpenIE, 문서당 2회 호출)\n")
    print("| 모델 | 코퍼스 | 문서 | 호출 | 입력(정확) | 출력(하한) | 문서당 입력 / 출력 |")
    print("|:--|:--|--:|--:|--:|--:|:--|")
    for r in R:
        d = int(r["docs"])
        lb = "" if r["output_note"].startswith("server") else "≥ "
        print(f"| {r['model']} | {LABEL.get(r['corpus'], r['corpus'])} | {d:,} | {int(r['calls']):,} | {int(r['input_tokens']):,} | "
              f"{lb}{int(r['output_tokens_lb']):,} | {int(r['input_tokens']) / d:,.0f} / {lb}{int(r['output_tokens_lb']) / d:,.0f} |")
    print("\n출력 토큰: ≥ 는 저장된 추출 결과를 재직렬화한 하한, ≥ 가 없는 admin full 새 정답 문서는 서버 실측(4B 는 RTX 5090 서버).")

    print("\n## GPU-시간과 화폐 환산 (원고에서 빠진 표, 본문은 제4장 제4절 1항)\n")
    print("| 모델 (GPU) | 코퍼스 | 문서 | GPU-시간 | 기준 단가 | 민감도 범위 |")
    print("|:--|:--|--:|--:|--:|:--|")
    gpu_h = {}
    for r in R:
        if not r["minutes"]:
            continue
        h = float(r["minutes"]) / 60
        gpu_h[(r["model"], r["corpus"])] = h
        base, lo, hi = PRICE[r["gpu"]]
        print(f"| {r['model']} ({r['gpu']}) | {LABEL.get(r['corpus'], r['corpus'])} | {int(r['docs']):,} | {h:.2f} | "
              f"{h * base:.2f}달러 | {h * lo:.2f} ~ {h * hi:.2f}달러 |")
    for corpus in ("admin_full", "admin_single"):
        c31 = gpu_h[("31B", corpus)] * PRICE["RTX PRO 6000"][0]
        c4 = gpu_h[("4B", corpus)] * PRICE["RTX 4090"][0]
        print(f"\n{corpus}: 31B 비용 / 4B 비용 = {c31 / c4:.1f}배")

    print("\n## wiki_ko 증분 비용-효과비 (호출·입력 토큰 기준) (원고에서 빠진 표, 본문은 제4장 제4절 3항)\n")
    tok = {r["model"]: int(r["input_tokens"]) for r in R if r["corpus"] == "wiki_ko"}
    calls = 1316
    pairs = [("HippoRAG2 (31B 그래프)", "comp", "31B"),
             ("HippoRAG2 (31B 그래프)", "gazcomp(PMI)", "31B"),
             ("gazcomp(4B 증류 NER+RE)", "gazcomp(PMI)", "4B"),
             ("gazcomp(31B 증류 NER+RE)", "gazcomp(PMI)", "31B")]
    print("| 비교 (B 대 A) | 효과 차이(%p) | 추가 호출 | 추가 입력 토큰 | 1%p당 호출 | 1%p당 입력 토큰 |")
    print("|:--|--:|--:|--:|--:|--:|")
    for b, a, m in pairs:
        de = 100 * (rate(load(b, "wiki_ko"), "acc") - rate(load(a, "wiki_ko"), "acc"))
        print(f"| {b} 대 {a} | {de:.1f} | {calls:,} | {tok[m]:,} | {calls / de:.1f}회 | 약 {tok[m] / de / 1e4:.1f}만 개 |")

    print("\n## 행정문서 full 증분 비용-효과비 (호출 수, 식 (8)) (제4장 제4절 3항 본문)\n")
    n_docs = sum(int(r["docs"]) for r in R if r["model"] == "31B" and r["corpus"] in ("admin_full", "admin_full_new"))
    calls = 2 * n_docs
    print(f"초기 색인 호출 = 문서 {n_docs:,}개 × 2 = {calls:,}회(그래프와 증류 사전이 같음). 질의 단계는 그래프만 질의마다 31B 필터 1회.")
    print("1%p당 초기 색인 호출 = 호출 수 / 정답률 차이(%p), 질의 1,000건마다 1%p당 필터 호출 = 1,000 / 정답률 차이(%p).\n")
    print("| B (LLM 방식) 대 A | A − B GPT-Acc(%p) | p | 1%p당 초기 색인 호출 | 질의 1,000건마다 1%p당 필터 호출 |")
    print("|:--|--:|--:|--:|--:|")
    graphs = ["HippoRAG2 (31B 그래프)", "HippoRAG2 (4B 그래프)"]
    for b in graphs:
        for a in ("comp", "gazcomp(PMI)", "gazcomp(4B 증류 NER+RE)", "gazcomp(31B 증류 NER+RE)"):
            _, _, bb, cc, d, _, p = mcnemar(load(a, "admin_full"), load(b, "admin_full"), "acc")
            de = -d   # B − A (%p)
            idx = f"{calls / de:,.0f}회" if a in ("comp", "gazcomp(PMI)") else "같음(0)"
            print(f"| {b} 대 {a} | {d:+.1f} | {fmt_p(p)} | {idx} | {1000 / de:,.0f}회 |")
    print("\n증류 사전 대비 초기 색인 호출은 두 방식이 같다(문서당 2회). 대표 조건(comp, gazcomp(PMI)) 대비 범위와"
          " 증류 사전 대비 유의한 우위(p < 0.05)의 필터 호출 범위는 원고 제4장 제4절 3항에 적었다.")

    print("\n## <표 25> 관련: 문서 규모별 GPU 비용 (예시)\n")
    print("1,000문서당 GPU-시간 범위는 admin full(기존 10,554문서)·admin single 의 관측값에서 구한다.\n")
    for m, gpu in (("4B", "RTX 4090"), ("31B", "RTX PRO 6000")):
        per = sorted(gpu_h[(m, c)] / int(next(r["docs"] for r in R if r["model"] == m and r["corpus"] == c)) * 1000
                     for c in ("admin_full", "admin_single"))
        base = PRICE[gpu][0]
        print(f"- {m}: 1,000문서당 {per[0]:.3f}~{per[1]:.3f} GPU-시간 ({per[0] * base:.3f}~{per[1] * base:.3f}달러)")
        for n in (100_000, 1_000_000):
            lo, hi = per[0] * n / 1000, per[1] * n / 1000
            print(f"  - HippoRAG2({m}) 신규 {n:,}문서: {lo:,.1f}~{hi:,.1f} GPU-시간 "
                  f"({lo * base:,.1f}~{hi * base:,.1f}달러), GPU 1장 연속 {lo / 24:.1f}~{hi / 24:.1f}일")
    print("- 형태소 규칙·통계 사전: GPU 0. 증류 사전: 구축 시 1회(위 1,000문서당 비용 × 구축 코퍼스), 재사용 시 증분 GPU 0")


if __name__ == "__main__":
    main()
