"""금융·법률(151): 합 코퍼스(finlaw_union 10,898문단)에서 한 번 뽑은 OpenIE 결과를 코퍼스별 추출 폴더로 나눠 쓴다 (2026-12-09, 86.4-2).
문단은 chunk_id 로 맞춘다. 파일 내용은 그대로 복사한다(바꾸지 않음). 이미 있는 대상 파일은 같은 내용인지만 확인한다.
  31b: hipporag2_finlaw_union/openie → hipporag2_{finlaw_full|finlaw_single}/openie   (hipporag2.paths 의 31B 경로)
  4b : openie_4b_finlaw_union/openie(+raw) → openie_4b_{finlaw_full|finlaw_single}/openie(+raw)
실행: python scripts/finlaw/f1_split_openie.py 31b"""
import filecmp, shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.track_02.common.datasets import load_dataset   # noqa: E402
C = ROOT / "cache/track_02"
model = sys.argv[1]; assert model in ("31b", "4b")
src = C / ("hipporag2_finlaw_union" if model == "31b" else "openie_4b_finlaw_union")
U, _ = load_dataset("finlaw_union"); uidx = {p["id"]: i for i, p in enumerate(U)}
n_src = len(list((src / "openie").glob("*.json")))
assert n_src == len(U), f"합 코퍼스 추출이 덜 끝났다: {n_src}/{len(U)}"
for ds in ("finlaw_full", "finlaw_single"):
    P, _ = load_dataset(ds)
    dst = C / (f"hipporag2_{ds}" if model == "31b" else f"openie_4b_{ds}")
    subs = ["openie"] + (["raw"] if model == "4b" else [])
    copied = same = 0
    for sub in subs:
        (dst / sub).mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(P):
            a, b = src / sub / f"{uidx[p['id']]}.json", dst / sub / f"{i}.json"
            if not a.exists():
                assert sub == "raw", f"없음: {a}"; continue
            if b.exists():
                assert filecmp.cmp(a, b, shallow=False), f"이미 있는데 내용이 다르다: {b}"; same += 1
            else:
                shutil.copyfile(a, b); copied += 1
    n = len(list((dst / "openie").glob("*.json")))
    assert n == len(P), f"{ds}: {n}/{len(P)}"
    print(f"[finlaw-split] {model} {ds}: 문단 {len(P):,}, 복사 {copied:,}, 이미 같음 {same:,} → {dst.name}", flush=True)
