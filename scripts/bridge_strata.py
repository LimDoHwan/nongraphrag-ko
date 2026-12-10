"""연결어 보유 여부로 층화한 성능 비교 (탐색적 분석, 2026-10-10).

admin full·hard 질의의 연결어(bridge)는 comp와 같은 규칙(extract_compounds)으로 뽑혔다.
각 방식이 연결어를 "두 정답 문서 모두에서" 엔티티로 가졌는지로 질의를 나누고,
층마다 두 조건의 R@5·GPT-Acc를 정확 McNemar 검정으로 비교한다.

  - LinearRAG 계열: cache/track_02/linrag_{mode}_admin_full/ner.json 의 p2e
    (hard 코퍼스는 full과 문서 집합이 같으므로 full 추출 결과를 그대로 쓴다)
  - HippoRAG2(31B): cache/track_02/hipporag2_admin_full/openie/{idx}.json 의
    named_entities + 트리플 주어·목적어. 정확 일치와 부분 포함 두 기준을 함께 본다.

판정은 문항 ID로 모은다. admin full에는 질의 문장이 같은 문항 쌍(anc_191·anc_343, 연결어가 다름)이 있어
질의 문장을 열쇠로 쓰면 한쪽 판정이 덮어써진다(2026-11-02 수정). hard 문항은 자기 파일의 연결어·정답 문서로 판정한다.

실행: python scripts/bridge_strata.py                 # 색인 캐시가 있어야 한다(재현 수준 ②·③)
      python scripts/bridge_strata.py --save          # 아래 출력 파일을 results/track_02/bridge_strata/ 에 쓴다
      python scripts/bridge_strata.py --from-flags    # 캐시 없이 저장된 보유 여부(flags.csv)와 공개된 결과 폴더로 다시 계산

출력 파일(2026-12-10 추가, 공유 문서 106절): 원고 34단계의 제4장 제3절 4항, 부록 A 제3절과 <표 39>
(33단계 <표 28>·<표 63>·<표 65>, 부록 B <표 64>)의 값.
  - flags.csv         문항마다 방식별 연결어 보유 여부(문항 ID와 1/0만. 연결어 문자열과 질의·정답 문장은 넣지 않음)
  - holding_rates.csv 방식별 보유 비율(noun·nnp는 보유 비율만 센다)
  - strata.csv        층별 비교(문항 수, 두 조건이 맞힌 문항 수와 비율, 차이(%p), b/c, 정확 McNemar p)
  - output.txt        이 스크립트의 화면 출력
"""
import argparse
import builtins
import csv
import json
import sys
from pathlib import Path

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.track_02.common.datasets import load_dataset  # noqa: E402

CACHE = ROOT / "cache" / "track_02"
RES = ROOT / "results" / "track_02"
DATA = ROOT / "data" / "admin_ko"

SYSTEMS = {  # 원고 표기 → (결과 폴더 접두, 엔티티 캐시)
    "comp": ("linearrag-new-comp", "linrag_comp_admin_full"),
    "gazcomp(PMI)": ("linearrag-new-gazcomp", "linrag_gazcomp_admin_full"),
    "31B 증류": ("linearrag-new-gazcomp-llm", "linrag_gazcomp_llm_admin_full"),
    "4B 증류": ("linearrag-new-gazcomp-llm4b", "linrag_gazcomp_llm4b_admin_full"),
    # 2026-12-10: 원고 제4장 제3절 4항·부록 A <표 39>(34단계 번호. 33단계의 <표 28>·부록 B <표 64>, 32단계까지 <표 56>. <표 28>은 34단계에서 원고에서 빠짐)는 원본 방식 질의 단계로 다시 낸 그래프 결과를 쓴다(공유 문서 60.2). 이전 구현의 폴더는 graphrag-org
    "HippoRAG2(31B)": ("graphrag-org-fix", None),
}
EXTRA = {  # 보유 비율만 세는 방식(부록 A 제3절 둘째 문단)
    "noun": "linrag_noun_admin_full",
    "nnp": "linrag_nnp_admin_full",
}
FLAG_COLS = ["comp", "gazcomp(PMI)", "31B 증류", "4B 증류", "noun", "nnp", "HippoRAG2(31B)", "HippoRAG2(31B)~부분포함"]
OUT = RES / "bridge_strata"
PAIRS = [  # (A, B, 층을 나누는 기준이 되는 조건)
    ("comp", "HippoRAG2(31B)"),
    ("gazcomp(PMI)", "HippoRAG2(31B)"),
    ("gazcomp(PMI)", "31B 증류"),
    ("gazcomp(PMI)", "4B 증류"),
]


def load_preds(prefix, ds):
    p = json.load(open(RES / f"{prefix}_{ds}" / "predictions.json", encoding="utf-8"))
    out = {}
    for r in p:
        r5 = set(map(str, r["supporting"])) <= set(map(str, r["retrieved"][:5]))
        out[r["id"]] = {"r5": r5, "acc": bool(r["gpt4o"])}
    return out


def load_qs():
    return {"admin_full": json.load(open(DATA / "questions_anchored.json", encoding="utf-8")),
            "admin_hard": json.load(open(DATA / "questions_admin_hard.json", encoding="utf-8"))}


def bridge_flags():
    qs = [q for v in load_qs().values() for q in v]
    passages = load_dataset("admin_full")[0]
    idx = {str(p["id"]): i for i, p in enumerate(passages)}
    flags = {}
    for name, (_, cache) in SYSTEMS.items():
        if cache:
            p2e = {k: set(v) for k, v in json.load(open(CACHE / cache / "ner.json"))["p2e"].items()}
            flags[name] = {q["id"]: all(q["bridge"] in p2e.get(str(p), ()) for p in q["supporting_facts"])
                           for q in qs}
        else:
            def ents(pid):
                o = json.load(open(CACHE / "hipporag2_admin_full" / "openie" / f"{idx[str(pid)]}.json"))
                s = set(o.get("named_entities", []))
                for t in o.get("triples", []):
                    if len(t) == 3:
                        s.update((t[0], t[2]))
                return s
            E = {str(p): ents(p) for q in qs for p in q["supporting_facts"]}
            flags[name] = {q["id"]: all(q["bridge"] in E[str(p)] for p in q["supporting_facts"]) for q in qs}
            flags[name + "~부분포함"] = {
                q["id"]: all(any(q["bridge"] in e for e in E[str(p)]) for p in q["supporting_facts"])
                for q in qs}
    for name, cache in EXTRA.items():
        p2e = {k: set(v) for k, v in json.load(open(CACHE / cache / "ner.json"))["p2e"].items()}
        flags[name] = {q["id"]: all(q["bridge"] in p2e.get(str(p), ()) for p in q["supporting_facts"]) for q in qs}
    return flags


def read_flags():
    flags = {c: {} for c in FLAG_COLS}
    with open(OUT / "flags.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for c in FLAG_COLS:
                flags[c][r["id"]] = r[c] == "1"
    return flags


def mcnemar(a, b, ids, key):
    bb = sum(1 for i in ids if a[i][key] and not b[i][key])
    cc = sum(1 for i in ids if b[i][key] and not a[i][key])
    p = binomtest(bb, bb + cc, 0.5).pvalue if bb + cc else 1.0
    n = len(ids)
    ra = sum(a[i][key] for i in ids) / n if n else float("nan")
    rb = sum(b[i][key] for i in ids) / n if n else float("nan")
    return ra, rb, bb, cc, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true", help="results/track_02/bridge_strata/ 에 출력 파일을 쓴다")
    ap.add_argument("--from-flags", action="store_true", help="색인 캐시 대신 flags.csv 를 읽는다")
    args = ap.parse_args()
    lines, rows = [], []

    def print(s=""):  # noqa: A001  화면에 내고 output.txt 용으로 모은다
        lines.append(s)
        builtins.print(s)

    flags = read_flags() if args.from_flags else bridge_flags()
    for ds in ("admin_full", "admin_hard"):
        preds = {k: load_preds(v[0], ds) for k, v in SYSTEMS.items()}
        ids = sorted(preds["comp"])
        print(f"\n===== {ds} (n={len(ids)}) =====")
        for A, B in PAIRS:
            a, b = preds[A], preds[B]
            keys = [B] + ([B + "~부분포함"] if B + "~부분포함" in flags else [])
            for fk in keys:
                fa, fb = flags[A], flags[fk]
                strata = {
                    "둘 다 보유": [i for i in ids if fa[i] and fb[i]],
                    "A만 보유": [i for i in ids if fa[i] and not fb[i]],
                    "B만 보유": [i for i in ids if not fa[i] and fb[i]],
                    "둘 다 없음": [i for i in ids if not fa[i] and not fb[i]],
                }
                print(f"\n[{A} 대 {B}]  층 기준: {fk}")
                for metric in ("r5", "acc"):
                    ra, rb, bb, cc, p = mcnemar(a, b, ids, metric)
                    print(f"  전체 {metric:3s}: A {ra:.3f} / B {rb:.3f}  b/c {bb}/{cc}  p={p:.3g}")
                for s, sid in strata.items():
                    if not sid:
                        continue
                    for metric in ("r5", "acc"):
                        ra, rb, bb, cc, p = mcnemar(a, b, sid, metric)
                        print(f"  {s:6s} n={len(sid):3d} {metric:3s}: A {ra:.3f} / B {rb:.3f}  "
                              f"차이 {100 * (ra - rb):+5.1f}%p  b/c {bb}/{cc}  p={p:.3g}")
                for s, sid in [("전체", ids)] + list(strata.items()):
                    for metric in ("r5", "acc"):
                        if not sid:
                            continue
                        ra, rb, bb, cc, p = mcnemar(a, b, sid, metric)
                        rows.append({"set": ds, "A": A, "B": B, "stratum_basis": fk, "stratum": s, "n": len(sid),
                                     "metric": {"r5": "R@5", "acc": "GPT-Acc"}[metric],
                                     "A_correct": sum(a[i][metric] for i in sid), "B_correct": sum(b[i][metric] for i in sid),
                                     "A_value": f"{ra:.6f}", "B_value": f"{rb:.6f}", "diff_pp": f"{100 * (ra - rb):.4f}",
                                     "b": bb, "c": cc, "p_exact_mcnemar": f"{p:.4g}"})

    # 방식별 연결어 보유 비율(두 정답 문서 모두에서 엔티티로 가진 질의의 비율)
    qs = load_qs()
    hold = []
    print("\n===== 연결어 보유 비율 (두 정답 문서 모두에서 엔티티로 가진 질의) =====")
    for ds, qlist in qs.items():
        n = len(qlist)
        print(f"\n{ds} (n={n})")
        for c in FLAG_COLS:
            k = sum(flags[c][q["id"]] for q in qlist)
            print(f"  {c:24s} {k:3d}/{n} = {100 * k / n:5.1f}%")
            hold.append({"set": ds, "method": c, "holding": k, "n": n, "rate_pct": f"{100 * k / n:.1f}"})

    if args.save:
        OUT.mkdir(parents=True, exist_ok=True)
        with open(OUT / "flags.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["set", "id"] + FLAG_COLS)
            for ds, qlist in qs.items():
                for q in qlist:
                    w.writerow([ds, q["id"]] + [int(flags[c][q["id"]]) for c in FLAG_COLS])
        for name, data in (("holding_rates.csv", hold), ("strata.csv", rows)):
            with open(OUT / name, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
        (OUT / "output.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
