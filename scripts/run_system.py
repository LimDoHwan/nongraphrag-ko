"""논문의 시스템 하나를 한 데이터셋에서 실행한다 (analysis/systems.csv 의 설정 사용).

예:
  python scripts/run_system.py --system "comp +dense0.5 +PRF(문장)" --dataset admin_full
  python scripts/run_system.py --system "gazcomp(PMI)" --dataset wiki_ko --dry-run
  python scripts/run_system.py --list

--dry-run 은 실행할 명령만 출력한다. HippoRAG2 는 OpenIE(색인 LLM 호출) → 그래프 → QA 순으로 돈다.

행정문서 다중 도약(--dataset admin_full·admin_hard)은 2026-12-12부터 새 집합(312·87문항, 실험 코드의 데이터셋 이름
admin2_full·admin2_hard, 코퍼스 11,072문단)이다. 원고 값은 질의를 하나씩 차례로 처리한 한 스레드 검색이므로(README 5절)
이 두 집합의 기본 작업자 수는 1 이다. 원고 값을 낸 실행은 scripts/admin2/a10_seq_main.py(검색)·a12_seq_answers.py(답·판정)이다.
옛 집합(279·103문항, hard2k)은 저장소에서 뺐다(git 이력 d33fc60 까지).

LinearRAG 계열의 wiki_ko 논문 결과는 원 구현과 같은 입력 처리("번호:본문" 유지, 인접 문단 간선)를 쓴
wiki_ko_v2 로 냈다. 이 재실행은 scripts/rerun_wiki_v2.py 로 한다. 이 스크립트로 LinearRAG 를 wiki_ko 에서
돌리면 번호를 뗀 이전 로더로 실행되므로, --legacy-wiki 를 붙여야만 실행한다.
"""
import argparse
import csv
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["wiki_ko", "admin_single", "admin_full", "admin_hard"]
ENGINE_NAME = {"admin_full": "admin2_full", "admin_hard": "admin2_hard"}   # 원고의 admin full·hard = 실험 코드의 새 집합 이름


def command(s, dataset, workers):
    gkey = f"glossary_{dataset}"   # systems.csv 의 사전 열(admin_full·hard 는 새 집합의 사전)
    dataset = ENGINE_NAME.get(dataset, dataset)
    py = [sys.executable, "-m"]
    if s["runner"] == "vanillarag":
        return py + ["src.track_02.vanillarag.run", "--dataset", dataset, "--workers", str(workers)]
    if s["runner"] == "hipporag2":
        cmd = py + ["src.track_02.graphrag.hipporag2", "--dataset", dataset, "--stage", "all",
                    "--workers", str(workers)]
        if s["tag"]:
            cmd += ["--variant", "4bv2" if dataset == "wiki_ko" else "4b"]
        return cmd
    cmd = py + ["src.track_02.linearrag.engine", "--dataset", dataset, "--extract", s["extract"],
                "--workers", str(workers)]
    tag = s["tag"]
    if tag and s["extract"] != "kw":
        if dataset == "wiki_ko" and tag == "llm4b":
            tag = "llm4bv2"
        cmd += ["--tag", tag]
    if s["topk_kw"]:
        cmd += ["--topk-kw", s["topk_kw"], "--tag", f"k{s['topk_kw']}"]
    gloss = s.get(gkey, "")
    if gloss:
        cmd += ["--glossary", gloss]
    if s["pnw"]:
        cmd += ["--pnw", s["pnw"]]
    if s["prf_beta"]:
        cmd += ["--prf-beta", s["prf_beta"]]
    if s["prf_sent"] == "1":
        cmd += ["--prf-sent"]
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system")
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--workers", type=int, default=None, help="기본: admin_full·admin_hard 1(원고 값과 같은 한 스레드), 그 밖 8")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--legacy-wiki", action="store_true", help="LinearRAG 를 이전 wiki_ko 로더(번호 제거)로 실행")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(ROOT / "analysis" / "systems.csv", encoding="utf-8")))
    if a.list:
        for r in rows:
            print(f"{r['no']:>2}  {r['name']}{'  ◆' if r['main10'] == '1' else ''}")
        return
    if not (a.system and a.dataset):
        ap.error("--system 과 --dataset 이 필요합니다 (--list 로 목록 확인)")
    s = next((r for r in rows if r["name"] == a.system), None)
    if s is None:
        sys.exit(f"시스템 없음: {a.system} (--list 로 확인)")
    if s["runner"] == "linearrag" and a.dataset == "wiki_ko" and not a.legacy_wiki:
        sys.exit("LinearRAG 계열의 wiki_ko 논문 결과는 scripts/rerun_wiki_v2.py 로 재현합니다 "
                 "(retrieve → qa → judge → assemble). 이전 로더로 실행하려면 --legacy-wiki 를 붙이세요.")
    if s["runner"] != "vanillarag" and a.dataset in ENGINE_NAME and not s.get(f"glossary_{a.dataset}") and s["extract"] in ("dict", "compdict", "gazet", "gazcomp"):
        sys.exit(f"{a.system}: 새 행정문서 집합에서 실행하지 않은 시스템이라 사전 설정이 없습니다(analysis/systems.csv)")
    workers = a.workers or (1 if a.dataset in ENGINE_NAME else 8)
    cmd = command(s, a.dataset, workers)
    print(" ".join(shlex.quote(c) for c in cmd))
    if not a.dry_run:
        sys.exit(subprocess.call(cmd, cwd=ROOT))


if __name__ == "__main__":
    main()
