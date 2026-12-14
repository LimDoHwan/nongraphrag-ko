"""제3장 제4절 '출력 한도 도달'의 집계 (2026-12-14, 공유 문서 146.3-#2). LLM 호출 없음.
10개 비교 시스템 × wiki·admin single·full·hard 의 응답(16,990건)마다 결과 파일의 (질문, 상위 5)로 31B 답 캐시(cache/track_02/p1_answers)의
finish_reason 을 찾는다. 위키·admin single 결과 파일에는 finish_reason 칸이 없고, 옛 답(답 캐시 이전)은 캐시에 없으므로
캐시에 없는 답은 1,500자를 넘으면 한도 도달 후보로 적는다(긴 답은 모두 2,000토큰에서 끊긴 답이었다).
repo_orig = 보정 전, repo_view = 보정 뒤. 출력: results/track_02/linkfix_exact/len_hits.md
실행: python scripts/linkfix/len_hits.py"""
import json, hashlib, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.track_02.common.datasets import load_dataset
EX = ROOT / "results/track_02/linkfix_exact"; C = ROOT / "cache/track_02/p1_answers"
key = lambda q, r: hashlib.sha1(json.dumps([q, list(map(str, r))], ensure_ascii=False).encode()).hexdigest()
Q = {}
for ds in ("wiki_ko", "wiki_ko_v2", "admin_single", "admin2_full"):
    for q in load_dataset(ds)[1]: Q.setdefault(ds, {})[str(q["id"])] = q["question"]
FO = {"Vanilla RAG": ("vanillarag_wiki_ko", "vanillarag"), "HippoRAG2 31B": ("graphrag-org-fix_wiki_ko", "graphrag-org-fix"),
      "HippoRAG2 4B": ("graphrag-4bv2-fix_wiki_ko", "graphrag-4b-fix"), "nnp": ("linearrag-org-nnp_wiki_ko_v2", "linearrag-org-nnp"),
      "noun": ("linearrag-new-noun_wiki_ko_v2", "linearrag-new-noun"), "comp": ("linearrag-new-comp_wiki_ko_v2", "linearrag-new-comp"),
      "통계 사전": ("linearrag-new-gazcomp_wiki_ko_v2", "linearrag-new-gazcomp"), "4B 증류": ("linearrag-new-gazcomp-llm4bv2_wiki_ko_v2", "linearrag-new-gazcomp-llm4b"),
      "31B 증류": ("linearrag-new-gazcomp-llm_wiki_ko_v2", "linearrag-new-gazcomp-llm"), "comp + 검색 조정": ("linearrag-new-comp-pnw0.5-prf0.6sent_wiki_ko_v2", "linearrag-new-comp-pnw0.5-prf0.6sent")}
L = ["# 출력 한도 도달 (10개 비교 시스템, 16,990건)\n"]
for side in ("repo_orig", "repo_view"):
    tot = 0; unk = 0; hits = []
    for s, (fw, fa) in FO.items():
        for rel, qd in ((f"results/track_02/{fw}/predictions.json", "wiki_ko_v2" if "v2" in fw else "wiki_ko"),
                        (f"results/track_02/{fa}_admin_single/predictions.json", "admin_single"),
                        (f"results/track_02/admin2_seq1/{fa}_admin2_full.json", "admin2_full"),
                        (f"results/track_02/admin2_seq1/{fa}_admin2_hard.json", "admin2_full")):
            for r in json.load(open(EX / side / rel, encoding="utf-8")):
                tot += 1
                q = Q[qd].get(str(r["id"])) or Q["wiki_ko"].get(str(r["id"]))
                f = C / f"{key(q, r['retrieved'][:5])}.json"
                if not f.exists():
                    unk += 1
                    if len(r.get("prediction") or "") > 1500: hits.append((s, rel.split('/')[-2] if 'predictions' in rel else rel.split('/')[-1], r["id"], "캐시 없음·긴 답"))
                    continue
                if json.load(open(f, encoding="utf-8")).get("finish_reason") == "length":
                    hits.append((s, rel.split('/')[-2] if 'predictions' in rel else rel.split('/')[-1], r["id"], "length"))
    L.append(f"## {side}: 응답 {tot:,}건, 캐시에 없는 답 {unk:,}건, 한도 도달 {len(hits)}건 (캐시 length {sum(h[3] == 'length' for h in hits)}, 캐시 없음·긴 답 {sum(h[3] != 'length' for h in hits)})\n")
    L.extend(f"- {h[0]} | {h[1]} | {h[2]} | {h[3]}" for h in hits); L.append("")

(EX / "len_hits.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
