"""법률 코퍼스 1단계: OpenIE(엔티티·관계 추출) — 31B 또는 4B (2026-12-08). 서버가 있어야 한다.
요청 구성은 기존 그대로 두고, 계획서 6절의 비용 기록(호출마다 입력·출력 토큰, 시간)만 더한다.
  31b : src/track_02/graphrag/hipporag2.run_openie 를 그대로 부른다(NER 출력 한도 3,000, RE 6,000, system 역할 그대로).
        캐시 cache/track_02/hipporag2_law_full/openie/{i}.json (31B 그래프와 31B 증류 사전의 재료)
  4b  : src/track_02/graphrag/openie_4b_rerun 의 요청 구성(Gemma system 병합, one-shot 우선·실패 시 zero-shot, 컨텍스트 초과 시 출력 한도 절반)과
        wiki_ko 4B 재추출(4bv2)의 조건(서버 max_model_len 32,768, RE 출력 한도 6,000)을 따른다. NER 출력 한도는 openie_4b.py 와 같은 1,024.
        캐시 cache/track_02/openie_4b_law_full/openie/{i}.json + raw/{i}.json
사용량 기록: cache/track_02/law_openie_usage_{model}.jsonl (호출마다 단계, 입력·출력 토큰, 시간, 종료 사유), 요약은 실행 끝에 출력.
실행: python scripts/law/l1_openie.py 31b --workers 16
      python scripts/law/l1_openie.py 4b --base http://<4B 서버>:8000 --workers 16"""
# [공개본] 실험 작업본에서 바꾼 곳: 4B 서버 주소를 --base 또는 환경변수 OPENIE_4B_BASE 로 받음(내부 주소 삭제)
import argparse, json, os, sys, threading, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
CACHE = ROOT / "cache/track_02"
texts = [c["text"] for c in json.load(open(ROOT / "data/law_ko/chunks_law.json", encoding="utf-8"))]
pids = [str(c["passage_id"]) for c in json.load(open(ROOT / "data/law_ko/chunks_law.json", encoding="utf-8"))]
LOCK = threading.Lock()


def log_usage(f, rec):
    with LOCK, open(f, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def summarize(f):
    rows = [json.loads(l) for l in open(f, encoding="utf-8")] if f.exists() else []
    if not rows:
        return
    for st in sorted({r["stage"] for r in rows}):
        rs = [r for r in rows if r["stage"] == st]
        pt = sum(r.get("prompt_tokens") or 0 for r in rs); ct = sum(r.get("completion_tokens") or 0 for r in rs)
        print(f"[usage] {st}: 호출 {len(rs):,}, 입력 토큰 {pt:,}, 출력 토큰 {ct:,}, 호출 시간 합 {sum(r['seconds'] for r in rs):,.0f}s, "
              f"출력 한도 도달 {sum(r.get('finish_reason') == 'length' for r in rs)}", flush=True)
    t = [r["t"] for r in rows]
    print(f"[usage] 첫 호출~마지막 호출 {(max(t) - min(t)) / 60:.1f}분", flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("model", choices=["31b", "4b"])
ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--base", default=os.environ.get("OPENIE_4B_BASE", ""), help="4b 서버 주소 (예: http://<vllm-host>:8000)")
ap.add_argument("--limit", type=int, default=0, help="시험용: 앞 N개 문서만")
a = ap.parse_args()
if a.limit:
    texts, pids = texts[:a.limit], pids[:a.limit]
UF = CACHE / f"law_openie_usage_{a.model}.jsonl"

if a.model == "31b":
    import src.track_02.graphrag.hipporag2 as H
    from src.track_01.common import llm_client as LC
    H.load_pp = lambda ds: (texts, pids, [])                  # 코퍼스만 바꾼다(질문 불필요)
    _post = LC.httpx.Client.post

    def post(self, url, *aa, **kk):
        t0 = time.time(); r = _post(self, url, *aa, **kk)
        try:
            j = r.json(); u = j.get("usage") or {}
            stage = {3000: "NER", 6000: "RE"}.get(kk.get("json", {}).get("max_tokens"), "기타")   # run_openie 의 출력 한도로 단계를 가른다
            log_usage(UF, {"t": t0, "stage": stage, "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                           "seconds": round(time.time() - t0, 2), "finish_reason": j["choices"][0].get("finish_reason"), "status": r.status_code})
        except Exception:      # noqa: BLE001
            pass
        return r
    LC.httpx.Client.post = post
    print(f"[law-openie] 31B, 문서 {len(texts):,}, 캐시 {H.paths('law_full')[0] / 'openie'}", flush=True)
    # hipporag2.run_openie 는 paths() 가 값 두 개를 돌려주던 때의 코드라(지금은 세 개) 이 실행 동안만 앞의 두 개를 돌려준다. hipporag2.py 는 고치지 않는다.
    _p = H.paths
    H.paths = lambda ds, v="": _p(ds, v)[:2]
    H.run_openie("law_full", a.workers)
    H.paths = _p
else:
    import src.track_02.graphrag.openie_4b_rerun as R
    from src.track_01.graph_rag.hipporag2_korean import NER_SYSTEM, ONE_SHOT_PARA, ONE_SHOT_NER_OUT, RE_SYSTEM, RE_FRAME, ONE_SHOT_RE_OUT, parse_json
    from concurrent.futures import ThreadPoolExecutor, as_completed
    R.BASE = a.base.rstrip("/")
    meta = R.server_meta(); meta.update({"dataset": "law_full", "docs": len(texts), "workers": a.workers, "ner_max_tokens": 1024, "re_max_tokens": R.RE_MAX_TOKENS})
    assert (meta.get("max_model_len") or 0) >= 32768, f"서버 max_model_len 이 32,768 미만: {meta}"
    out = CACHE / "openie_4b_law_full"; (out / "openie").mkdir(parents=True, exist_ok=True); (out / "raw").mkdir(parents=True, exist_ok=True)

    def call(stage, msgs, mt):
        t0 = time.time(); content, info = R.chat(meta["model_id"], meta["max_model_len"], msgs, mt); u = info.get("usage") or {}
        log_usage(UF, {"t": t0, "stage": stage, "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                       "seconds": round(time.time() - t0, 2), "finish_reason": info.get("finish_reason"), "attempts": info.get("attempts")})
        return content, info

    def work(i):
        cf = out / "openie" / f"{i}.json"
        if cf.exists():
            return
        p = texts[i]; rec = {"errors": []}
        c, info = call("NER", [{"role": "system", "content": NER_SYSTEM}, {"role": "user", "content": ONE_SHOT_PARA},
                               {"role": "assistant", "content": ONE_SHOT_NER_OUT}, {"role": "user", "content": p}], 1024)
        ents = parse_json(c, "named_entities"); rec["ner"] = {"content": c, **info}
        ne_json = json.dumps({"named_entities": ents}, ensure_ascii=False)
        one = [{"role": "system", "content": RE_SYSTEM}, {"role": "user", "content": RE_FRAME.format(passage=ONE_SHOT_PARA, named_entity_json=ONE_SHOT_NER_OUT)},
               {"role": "assistant", "content": ONE_SHOT_RE_OUT}, {"role": "user", "content": RE_FRAME.format(passage=p, named_entity_json=ne_json)}]
        zero = [{"role": "system", "content": RE_SYSTEM}, {"role": "user", "content": RE_FRAME.format(passage=p, named_entity_json=ne_json)}]
        triples_raw = []
        for name, msgs in (("oneshot", one), ("zeroshot", zero)):
            try:
                c, info = call("RE", msgs, R.RE_MAX_TOKENS); triples_raw = parse_json(c, "triples"); rec["re"] = {"path": name, "content": c, **info}; break
            except Exception as e:   # noqa: BLE001
                rec["errors"].append(f"{name}: {type(e).__name__}: {e}")
        triples = [t for t in triples_raw if isinstance(t, list) and len(t) == 3 and all(isinstance(x, str) and x.strip() for x in t)]
        json.dump(rec, open(out / "raw" / f"{i}.json", "w", encoding="utf-8"), ensure_ascii=False)
        json.dump({"named_entities": ents, "triples": triples}, open(cf, "w", encoding="utf-8"), ensure_ascii=False)

    todo = [i for i in range(len(texts)) if not (out / "openie" / f"{i}.json").exists()]
    print(f"[law-openie] 4B {meta['model_id']} (max_model_len {meta['max_model_len']}), 문서 {len(texts):,}, 남은 {len(todo):,}", flush=True)
    t0 = time.time(); done = err = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for f in as_completed([ex.submit(work, i) for i in todo]):
            try:
                f.result()
            except Exception as e:   # noqa: BLE001
                err += 1
                if err <= 5:
                    print(f"[law-openie] ERROR {e}", flush=True)
            done += 1
            if done % 500 == 0 or done == len(todo):
                print(f"[law-openie] {done}/{len(todo)} (err={err})", flush=True)
    meta.update({"elapsed_sec": round(time.time() - t0, 1), "errors": err})
    json.dump(meta, open(out / "run_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
summarize(UF)
