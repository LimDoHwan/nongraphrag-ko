"""금융·법률(151) 1단계: OpenIE(엔티티·관계 추출) — 31B 또는 4B (2026-12-09, 공유 문서 86.4-2·87절). scripts/law/l1_openie.py 와 같은 요청·기록, 코퍼스만 바꾼다.
두 코퍼스(finlaw_full 10,598, finlaw_single 10,300)의 합 10,898문단(finlaw_union)에 한 번만 추출하고, f1_split_openie.py 가 chunk_id 로 코퍼스별 폴더에 나눠 쓴다.
  31b : src/track_02/graphrag/hipporag2.run_openie 그대로(NER 출력 한도 3,000, RE 6,000). 캐시 cache/track_02/hipporag2_finlaw_union/openie/{i}.json
  4b  : 법률 때와 같은 4bv2 요청 조건(gemma-4-E4B-it, 서버 max_model_len 16,384 이상 — 법률 요청은 모두 이 안에 들어감, NER 1,024, RE 6,000, one-shot 우선·실패 시 zero-shot).
        캐시 cache/track_02/openie_4b_finlaw_union/openie/{i}.json + raw/{i}.json. 서버 모델 이름에 E4B 가 없으면 멈춘다.
사용량 기록: cache/track_02/finlaw_openie_usage_{model}.jsonl (호출마다 단계, 입력·출력 토큰, 시간, 종료 사유), 요약은 실행 끝에 출력.
실행: python scripts/finlaw/f1_openie.py 31b --workers 16
      python scripts/finlaw/f1_openie.py 4b --base http://<4B 서버>:19810 --workers 2"""
# [공개본] 실험 작업본에서 바꾼 곳: 4B 서버 주소를 --base 또는 환경변수 OPENIE_4B_BASE 로 받음(내부 주소 삭제)
import argparse, json, os, sys, threading, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
CACHE = ROOT / "cache/track_02"
from src.track_02.common.datasets import load_dataset   # noqa: E402
_P, _ = load_dataset("finlaw_union")
texts = [p["text"] for p in _P]; pids = [p["id"] for p in _P]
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
ap.add_argument("--part", default="", help="31b 만: 문단 번호 구간 lo:hi 만 추출(두 31B 서버에 겹치지 않게 나눌 때, 12-09 20:30). 서버 주소는 환경 변수 GEMMA_URL 로 정한다")
a = ap.parse_args()
if a.limit:
    texts, pids = texts[:a.limit], pids[:a.limit]
UF = CACHE / f"finlaw_openie_usage_{a.model}.jsonl"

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
    print(f"[finlaw-openie] 31B, 문단 {len(texts):,}, 캐시 {H.paths('finlaw_union')[0] / 'openie'}", flush=True)
    # hipporag2.run_openie 는 paths() 가 값 두 개를 돌려주던 때의 코드라(지금은 세 개) 이 실행 동안만 앞의 두 개를 돌려준다. hipporag2.py 는 고치지 않는다.
    _p = H.paths
    H.paths = lambda ds, v="": _p(ds, v)[:2]
    if a.part:   # run_openie 안의 range(len(texts)) 만 이 구간으로 바꾼다(이 실행 동안, 이 모듈 안에서만). 요청·저장 방식은 그대로이다
        import builtins
        lo, hi = map(int, a.part.split(":"))
        H.range = lambda n, lo=lo, hi=hi: builtins.range(lo, min(hi, n))
        print(f"[finlaw-openie] 31B 구간 {lo}:{hi}", flush=True)
    H.run_openie("finlaw_union", a.workers)
    H.paths = _p
else:
    import src.track_02.graphrag.openie_4b_rerun as R
    from src.track_01.graph_rag.hipporag2_korean import NER_SYSTEM, ONE_SHOT_PARA, ONE_SHOT_NER_OUT, RE_SYSTEM, RE_FRAME, ONE_SHOT_RE_OUT, parse_json
    from concurrent.futures import ThreadPoolExecutor, as_completed
    R.BASE = a.base.rstrip("/")
    meta = R.server_meta(); meta.update({"dataset": "finlaw_union", "docs": len(texts), "workers": a.workers, "ner_max_tokens": 1024, "re_max_tokens": R.RE_MAX_TOKENS})
    # 12-09 사용자 지정 서버(gemma-4-E4B-it, max_model_len 16,384, 동시 요청 2). 법률 4B 요청은 입력 최대 2,959토큰이라
    # 입력 + 출력 한도 6,000 이 16,384 를 넘는 요청이 없었다(151 문단은 더 짧음) → 요청 내용·출력 한도는 법률(32,768)과 같다. 끝난 뒤 시도 이력으로 확인한다.
    assert (meta.get("max_model_len") or 0) >= 16384, f"서버 max_model_len 이 16,384 미만: {meta}"
    assert "e4b" in str(meta.get("model_id", "")).lower(), f"4B(gemma-4-E4B) 서버가 아니다: {meta.get('model_id')}"
    out = CACHE / "openie_4b_finlaw_union"; (out / "openie").mkdir(parents=True, exist_ok=True); (out / "raw").mkdir(parents=True, exist_ok=True)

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
    print(f"[finlaw-openie] 4B {meta['model_id']} (max_model_len {meta['max_model_len']}), 문서 {len(texts):,}, 남은 {len(todo):,}", flush=True)
    t0 = time.time(); done = err = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for f in as_completed([ex.submit(work, i) for i in todo]):
            try:
                f.result()
            except Exception as e:   # noqa: BLE001
                err += 1
                if err <= 5:
                    print(f"[finlaw-openie] ERROR {e}", flush=True)
            done += 1
            if done % 500 == 0 or done == len(todo):
                print(f"[finlaw-openie] {done}/{len(todo)} (err={err})", flush=True)
    meta.update({"elapsed_sec": round(time.time() - t0, 1), "errors": err})
    json.dump(meta, open(out / "run_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
summarize(UF)
