"""142.4-3 재확인 (2026-12-14 15시): 141.3에서 고정한 11:11 판 run_piecewt.py 를 글자 하나 고치지 않고 다시 돌려,
행정 두 실행(admin2_full → admin2_full·admin2_hard, admin_single)의 상위 5가 앞 판(10:40~10:47) 결과와 같은지 본다.
앞 판 결과·31B 답 입력 자리를 덮지 않도록 출력 자리 두 곳과 기록 파일 이름만 바꿔서 실행한다(코드 본문은 그대로 exec).
- 실행 판 확인: run_piecewt.py sha256 이 아래 SHA 와 같아야 한다(11:11:12 저장본).
- 출력: results/track_02/linkfix_exact/recheck_piecewt_1214/compsp-piecewt_{집합}.json, logs/linkfix_piecewt_recheck.json
- 비교: python scripts/linkfix/recheck_piecewt.py --compare
LLM 호출·새 색인 없음. 질문 하나씩, 스레드 2 (run_piecewt.py 와 같다)."""
import hashlib, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "scripts/linkfix/run_piecewt.py"
SHA = "9cca28d3acdde5091ef86a67c770752ce9f8b7cc472d468927dc5497c774bbb1"
EX = ROOT / "results/track_02/linkfix_exact"
NEW = EX / "recheck_piecewt_1214"
OLD = EX / "explore_piecewt"
SETS = ["admin2_full", "admin2_hard", "admin_single"]


def compare():
    """다시 돌린 상위 5를 세 자리와 견준다: 앞 판 출력(explore_piecewt), 31B 답 입력 사본(linkfix_exact 바로 밑), 답 파일(answers/)의 retrieved."""
    out = {}
    for ds in SETS:
        b = {str(x["id"]): [str(y) for y in x["retrieved"][:5]] for x in json.load(open(NEW / f"compsp-piecewt_{ds}.json", encoding="utf-8"))["items"]}
        refs = {"앞 판 출력": [{"id": x["id"], "retrieved": x["retrieved"]} for x in json.load(open(OLD / f"compsp-piecewt_{ds}.json", encoding="utf-8"))["items"]],
                "31B 답 입력 사본": json.load(open(EX / f"compsp-piecewt_{ds}.json", encoding="utf-8"))["items"],
                "답 파일": json.load(open(EX / "answers" / f"compsp-piecewt_{ds}.json", encoding="utf-8"))}
        out[ds] = {"n": len(b)}
        for nm, rows in refs.items():
            a = {str(x["id"]): [str(y) for y in x["retrieved"][:5]] for x in rows}
            assert a.keys() == b.keys(), (ds, nm, len(a), len(b))
            diff_set = [i for i in a if set(a[i]) != set(b[i])]
            diff_order = [i for i in a if a[i] != b[i] and set(a[i]) == set(b[i])]
            out[ds][nm] = {"상위5_집합_다름": diff_set, "순서만_다름": diff_order}
            print(f"{ds} 대 {nm}: n={len(b)} 상위5 집합 다름 {len(diff_set)} {diff_set[:10]} | 순서만 다름 {len(diff_order)} {diff_order[:10]}")
    json.dump(out, open(NEW / "compare.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if "--compare" in sys.argv:
    compare(); sys.exit(0)

src = SRC.read_text(encoding="utf-8")
got = hashlib.sha256(src.encode("utf-8")).hexdigest()
assert got == SHA, f"run_piecewt.py 가 11:11 판이 아니다: {got}"
subs = [('OUT = EX / "explore_piecewt"', 'OUT = EX / "recheck_piecewt_1214"'),
        ('LOG = ROOT / "logs/linkfix_piecewt.json"', 'LOG = ROOT / "logs/linkfix_piecewt_recheck.json"')]
for a, b in subs:
    assert src.count(a) == 1, a
    src = src.replace(a, b)
src, n = re.subn(r', EX / f"compsp-piecewt_\{ds\}\.json"\)', ',)', src)
assert n == 2, n                                   # 31B 답 입력 자리(EX)에는 쓰지 않는다
assert not NEW.exists() or not any(NEW.glob("compsp-piecewt_*.json")), "이미 있다"
sys.argv = [str(SRC), "admin2_full", "admin_single"]
exec(compile(src, str(SRC), "exec"), {"__name__": "__main__", "__file__": str(SRC)})
