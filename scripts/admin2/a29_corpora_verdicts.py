# [120.1-5] 다른 코퍼스 한 스레드 점검이 원고의 가설 판정 비교를 바꾸는지(2026-12-12). 31B·gpt-4o 호출 없음.
"""공개 저장소(nongraphRAG-ko)의 analysis/ 와 results/ 를 스크래치패드에 두 벌 복사한다.
  base : 그대로(원래 값)
  seq  : 다른 코퍼스 LinearRAG 8개 시스템의 문항별 결과(predictions.json)를 한 스레드 값(results/track_02/seq1_check/answers/, a22)으로 바꾼 것
         (retrieved·gpt4o·contain 만 바꾸고 eval.json 의 gpt4o_acc·contain_acc·both_at5 를 다시 셈. 문항 문장·정답·답 글은 그대로 둠)
analysis/*.py 를 두 벌에서 각각 돌려 출력이 다른 줄을 모은다. 옛 행정문서 다중 도약(admin_full·hard)은 121절로 원고에서 빠지지만 스크립트 출력에는 남는다.
출력: logs/a29_corpora_verdicts.md (스크립트별로 다른 줄), 스크래치패드 v120/{base,seq}/out/*.txt
실행: python scripts/admin2/a29_corpora_verdicts.py"""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "nongraphRAG-ko"
SP = Path(tempfile.gettempdir()) / "a29_v120"   # [공개본] 실행 때는 작업용 임시 폴더
ANS = ROOT / "results/track_02/seq1_check/answers"
PY = sys.executable   # [공개본] 실행 때는 article 환경의 python
J = lambda p: json.load(open(p, encoding="utf-8"))  # noqa: E731
WF = {"linearrag-new-gazcomp-llm4b": "linearrag-new-gazcomp-llm4bv2"}
if SP.exists():
    shutil.rmtree(SP)
for v in ("base", "seq"):
    for d in ("analysis", "results", "data", "scripts", "reference"):
        if (REPO / d).exists():
            shutil.copytree(REPO / d, SP / v / d)
changed_files, changed_items = [], 0
for f in sorted(ANS.glob("*.json")):
    rows = J(f)
    sysname, st = f.stem.rsplit("_", 1) if not f.stem.endswith(("_wiki_ko_v2", "_multi_hard", "_admin_single", "_law_single", "_law_multi",
                                                               "_finlaw_single", "_finlaw_full", "_finlaw_hard")) else (None, None)
    for suf in ("_wiki_ko_v2", "_law_multi_hard", "_admin_single", "_law_single", "_law_multi", "_finlaw_single", "_finlaw_full", "_finlaw_hard"):
        if f.stem.endswith(suf):
            sysname, st = f.stem[: -len(suf)], suf[1:]
    folder = f"{WF.get(sysname, sysname) if st == 'wiki_ko_v2' else sysname}_{st}"
    pf = SP / "seq" / "results/track_02" / folder / "predictions.json"
    if not pf.exists():
        print(f"[a29] 저장소에 없음: {folder}", flush=True); continue
    ch = {r["id"]: r for r in rows if r["changed"]}
    if not ch:
        continue
    P = J(pf); n = 0
    for x in P:
        r = ch.get(str(x["id"]))
        if r is None:
            continue
        x["retrieved"] = r["retrieved_seq"]; x["gpt4o"] = bool(r["gpt4o_seq"]); x["contain"] = bool(r["contain_seq"]); n += 1
    json.dump(P, open(pf, "w", encoding="utf-8"), ensure_ascii=False)
    ef = pf.parent / "eval.json"
    if ef.exists():
        e = J(ef); m = len(P)
        e["gpt4o_acc"] = round(sum(bool(x["gpt4o"]) for x in P) / m, 4); e["contain_acc"] = round(sum(bool(x.get("contain")) for x in P) / m, 4)
        if "both_at5" in e and all("supporting" in x for x in P):
            e["both_at5"] = round(sum(set(map(str, x["supporting"])) <= set(map(str, x["retrieved"][:5])) for x in P) / m, 4)
        json.dump(e, open(ef, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    changed_files.append((folder, n)); changed_items += n
print(f"[a29] 한 스레드 값으로 바꾼 폴더 {len(changed_files)}, 문항 {changed_items}: {changed_files}", flush=True)
L = ["# 다른 코퍼스 한 스레드 점검이 원고 분석 스크립트 출력을 바꾸는가 (scripts/admin2/a29_corpora_verdicts.py)\n",
     f"한 스레드 값으로 바꾼 결과 폴더 {len(changed_files)}개, 문항 {changed_items}개: " + ", ".join(f"{a}({b})" for a, b in changed_files) + "\n"]
scripts = sorted(p.name for p in (SP / "base/analysis").glob("*.py") if p.name not in ("common.py", "corpora_common.py"))
for s in scripts:
    outs = {}
    for v in ("base", "seq"):
        (SP / v / "out").mkdir(exist_ok=True)
        r = subprocess.run([PY, s], cwd=SP / v / "analysis", capture_output=True, text=True, timeout=1800)
        outs[v] = (r.stdout + ("\n[stderr] " + r.stderr[-500:] if r.returncode else "")).splitlines()
        (SP / v / "out" / f"{s}.txt").write_text("\n".join(outs[v]), encoding="utf-8")
    b, q = outs["base"], outs["seq"]
    diff = [(i, x, y) for i, (x, y) in enumerate(zip(b, q)) if x != y]
    extra = abs(len(b) - len(q))
    L.append(f"## {s}: 다른 줄 {len(diff)}" + (f", 줄 수 차이 {extra}" if extra else "") + "\n")
    for i, x, y in diff[:80]:
        L.append(f"- {i + 1}행\n  - 원래: `{x[:300]}`\n  - 한 스레드: `{y[:300]}`")
    print(f"[a29] {s}: 다른 줄 {len(diff)}", flush=True)
(ROOT / "logs/a29_corpora_verdicts.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("[a29] 끝", flush=True)
