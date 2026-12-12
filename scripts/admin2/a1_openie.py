"""행정문서 새 다중 도약 집합(admin2) OpenIE — 덧붙인 새 정답 문단 518개만 추출 + 추출 조건 점검(보정 표본) (2026-12-11, 공유 문서 115.4-2, 116·117절).
코퍼스 admin2_full(11,072) = 기존 admin_full 10,554문단(순서 그대로) + 새 문단 518개(위치 10,554~11,071).
기존 위치 0~10,553 의 추출 파일은 행정문서 원래 캐시에서 그대로 복사하고(없을 때만), 새 위치만 추출한다.
  31b : src/track_02/graphrag/hipporag2.run_openie 그대로(NER 출력 한도 3,000, RE 6,000) — 행정문서 31B 추출(2026-06-17)과 같은 코드.
        원래 캐시 hipporag2_admin_full/openie → hipporag2_admin2_full/openie. 서버가 gemma-4-31B-it 를 서빙하는지 먼저 확인한다.
  4b  : 행정문서 4B 추출(src/track_02/graphrag/openie_4b.py, 2026-06-17 로컬 RTX 4090, 서버 컨텍스트 4,096)의 요청 조건 그대로:
        Gemma 는 system 역할을 첫 user 메시지 앞에 붙임, NER 출력 한도 1,024, RE 2,048(= min(한도, 4096 − 256)), 온도 0,
        one-shot RE 우선·실패하면 zero-shot, 트리플은 길이 3·빈칸 없는 것만.
        이 PC 에는 4B 모델 파일이 없어 원격 E4B 서버를 쓴다. 원래 서버의 컨텍스트 4,096 을 흉내 낸다: 응답의 입력 토큰 + 출력 한도가 4,096 을 넘으면
        원래 서버는 400 을 돌려주고 openie_4b.chat 은 출력 한도를 절반으로 줄여 다시 보냈으므로, 그 응답을 버리고 같은 식으로 다시 보낸다(128 미만이면 실패).
        원래 캐시 openie_4b_admin_full/openie → openie_4b_admin2_full/openie (+ raw/ 에 새 문단의 원 응답·토큰)
추출 조건 점검(117절, 결과를 보기 전에 정함): 새 문단을 뽑은 뒤 기존 방해 문단 120개(시드 20261211, 정답 문단 제외)를 같은 코드로 다시 뽑아
  별도 캐시 cache/track_02/admin2_calib_{31b,4b}/openie/{위치}.json 에 쓰고(복사한 캐시는 건드리지 않음) 6월 추출과 견준다.
  지표: 사실 없는 문단 비율, 문단당 그래프 노드 수(개체명 목록 + 사실의 주어·목적어, 구축 때의 정규화), 노드 집합 자카드, 개체명 집합 자카드, 출력이 똑같은 문단 비율.
  멈춤 기준(하나라도 넘으면 보고서를 쓰고 종료 코드 4 → 실행 스크립트가 그래프를 만들기 전에 멈춤):
    (1) 사실 없는 문단 비율의 차이(새 − 6월) 절댓값 > 5%p, (2) 문단당 노드 수 평균의 비(새/6월)가 0.85~1.15 밖,
    (3) 31B 만: 개체명 집합 자카드 평균 < 0.95 (12-02 개발용 100문서 점검 0.990, 39.2절).
  보고서 logs/a1_calib_{model}.json, 사용량은 cache/track_02/admin2_calib_usage_{model}.jsonl(새 문단 사용량과 섞지 않음).
사용량 기록: cache/track_02/admin2_openie_usage_{model}.jsonl (새 문단의 호출마다 단계, 입력·출력 토큰, 시간, 종료 사유), 요약은 실행 끝에 출력.
실행: python scripts/admin2/a1_openie.py 31b --workers 16
      python scripts/admin2/a1_openie.py 4b --base http://<E4B 서버> --workers 2"""
import argparse, json, random, re, shutil, sys, threading, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
CACHE = ROOT / "cache/track_02"
from src.track_02.common.datasets import load_dataset   # noqa: E402
_P, _Q = load_dataset("admin2_full")
_B, _ = load_dataset("admin_full")
texts = [p["text"] for p in _P]; pids = [p["id"] for p in _P]
NB = len(_B)
assert NB == 10554 and len(texts) == 11072 and [p["text"] for p in _B] == texts[:NB] and [p["id"] for p in _B] == pids[:NB]
LOCK = threading.Lock()
CAL_N, CAL_SEED = 120, 20261211
_gold = {d for f in ("questions_admin2_full.json", "questions_anchored.json", "questions_admin_single.json", "questions_admin_hard.json")
         for q in json.load(open(ROOT / "data/admin_ko" / f, encoding="utf-8")) for d in map(str, q.get("supporting_facts", []))}
CAL_POS = sorted(random.Random(CAL_SEED).sample([i for i in range(NB) if pids[i] not in _gold], CAL_N))
CUR = {"f": None}


def log_usage(rec, f=None):
    with LOCK, open(f or CUR["f"], "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def summarize(f):
    rows = [json.loads(l) for l in open(f, encoding="utf-8")] if f.exists() else []
    if not rows:
        return
    for st in sorted({r["stage"] for r in rows}):
        rs = [r for r in rows if r["stage"] == st and r.get("status", 200) == 200]
        pt = sum(r.get("prompt_tokens") or 0 for r in rs); ct = sum(r.get("completion_tokens") or 0 for r in rs)
        print(f"[usage] {st}: 호출 {len(rs):,}, 입력 토큰 {pt:,}, 출력 토큰 {ct:,}, 호출 시간 합 {sum(r['seconds'] for r in rs):,.0f}s, "
              f"출력 한도 도달 {sum(r.get('finish_reason') == 'length' for r in rs)}, 4,096 넘어 다시 보냄 {sum(bool(r.get('over_4096')) for r in rs)}", flush=True)
    t = [r["t"] for r in rows]
    print(f"[usage] 첫 호출~마지막 호출 {(max(t) - min(t)) / 60:.1f}분", flush=True)


def copy_base(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for i in range(NB):
        d = dst / f"{i}.json"
        if not d.exists():
            s = src / f"{i}.json"
            assert s.exists(), f"원래 추출이 없다: {s}"
            shutil.copy2(s, d); n += 1
    print(f"[admin2-openie] 기존 위치 0~{NB - 1} 복사 {n}개 (이미 있던 것 {NB - n}개), 원본 {src}", flush=True)


norm_node = lambda s: re.sub(r"\s+", " ", str(s).strip().lower())  # noqa: E731


def nodes(o):
    s = set()
    for t in o.get("triples", []):
        if isinstance(t, list) and len(t) >= 3:
            a, b = norm_node(t[0]), norm_node(t[2])
            if a and b:
                s.update((a, b))
    s.update(x for x in (norm_node(e) for e in o.get("named_entities", []) if isinstance(e, str)) if x)
    return s


def jac(a, b):
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def calib_report(model, june_dir, cal_dir):
    J = lambda p: json.load(open(p, encoding="utf-8"))  # noqa: E731
    have = [i for i in CAL_POS if (cal_dir / f"{i}.json").exists()]
    old = {i: J(june_dir / f"{i}.json") for i in have}; new = {i: J(cal_dir / f"{i}.json") for i in have}
    n = len(have)
    e_old = sum(not old[i]["triples"] for i in have) / n; e_new = sum(not new[i]["triples"] for i in have) / n
    no = sum(len(nodes(old[i])) for i in have) / n; nn = sum(len(nodes(new[i])) for i in have) / n
    nj = sum(jac(nodes(old[i]), nodes(new[i])) for i in have) / n
    ner = lambda o: {norm_node(e) for e in o.get("named_entities", []) if isinstance(e, str) and norm_node(e)}  # noqa: E731
    ej = sum(jac(ner(old[i]), ner(new[i])) for i in have) / n
    same = sum(old[i] == new[i] for i in have) / n
    tr_o = sum(len(old[i]["triples"]) for i in have) / n; tr_n = sum(len(new[i]["triples"]) for i in have) / n
    fails = []
    if abs(e_new - e_old) > 0.05:
        fails.append(f"(1) 사실 없는 문단 비율 차이 {100 * (e_new - e_old):+.1f}%p")
    if not (0.85 <= nn / no <= 1.15):
        fails.append(f"(2) 문단당 노드 수 비 {nn / no:.3f}")
    if model == "31b" and ej < 0.95:
        fails.append(f"(3) 개체명 집합 자카드 {ej:.3f}")
    rep = {"model": model, "sample": n, "seed": CAL_SEED, "positions": have, "june_dir": str(june_dir.relative_to(ROOT)), "calib_dir": str(cal_dir.relative_to(ROOT)),
           "empty_triples_june": round(e_old, 4), "empty_triples_new": round(e_new, 4), "nodes_per_passage_june": round(no, 2), "nodes_per_passage_new": round(nn, 2),
           "nodes_ratio": round(nn / no, 4), "triples_per_passage_june": round(tr_o, 2), "triples_per_passage_new": round(tr_n, 2),
           "node_jaccard_mean": round(nj, 4), "ner_jaccard_mean": round(ej, 4), "identical_share": round(same, 4),
           "thresholds": "|사실 없는 문단 비율 차이| ≤ 5%p, 노드 수 비 0.85~1.15, (31B) 개체명 자카드 ≥ 0.95", "fails": fails}
    json.dump(rep, open(ROOT / f"logs/a1_calib_{model}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[calib] {model} 표본 {n}: 사실 없는 문단 6월 {e_old:.3f} / 새 {e_new:.3f}, 문단당 노드 6월 {no:.1f} / 새 {nn:.1f} (비 {nn / no:.3f}), "
          f"문단당 사실 6월 {tr_o:.1f} / 새 {tr_n:.1f}, 노드 자카드 {nj:.3f}, 개체명 자카드 {ej:.3f}, 똑같은 출력 {same:.3f}", flush=True)
    if n < CAL_N:
        fails.append(f"표본 {n}/{CAL_N} 만 추출됨")
    if fails:
        print(f"[calib] 멈춤 기준을 넘음: {'; '.join(fails)} — 그래프를 만들기 전에 멈춘다(사용자 결정 필요)", flush=True)
        sys.exit(4)
    print(f"[calib] {model} 멈춤 기준 안", flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("model", choices=["31b", "4b"])
ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--base", default="", help="4b 서버 주소(필수)")
a = ap.parse_args()
UF = CACHE / f"admin2_openie_usage_{a.model}.jsonl"
CF = CACHE / f"admin2_calib_usage_{a.model}.jsonl"
CUR["f"] = UF

if a.model == "31b":
    import httpx
    import src.track_02.graphrag.hipporag2 as H
    from src.track_01.common import llm_client as LC
    llm_ = LC.LLMClient()
    base = llm_.url.split("/v1/")[0].rstrip("/")
    try:
        served = [m["id"] for m in httpx.Client(trust_env=False, timeout=10).get(base + "/v1/models", headers=llm_.headers).json()["data"]]
    except Exception as e:   # noqa: BLE001
        served = [f"(조회 실패: {type(e).__name__})"]
    assert llm_.model == "gemma-4-31B-it" and llm_.model in served, f"31B 서버가 gemma-4-31B-it 를 서빙하지 않는다: 클라이언트 {llm_.model}, 서버 {served}"
    print(f"[admin2-openie] 31B 서버 모델 {served}", flush=True)
    copy_base(CACHE / "hipporag2_admin_full" / "openie", CACHE / "hipporag2_admin2_full" / "openie")
    _post = LC.httpx.Client.post

    def post(self, url, *aa, **kk):
        t0 = time.time(); r = _post(self, url, *aa, **kk)
        try:
            j = r.json(); u = j.get("usage") or {}
            stage = {3000: "NER", 6000: "RE"}.get(kk.get("json", {}).get("max_tokens"), "기타")
            log_usage({"t": t0, "stage": stage, "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                       "seconds": round(time.time() - t0, 2), "finish_reason": j["choices"][0].get("finish_reason"), "status": r.status_code,
                       "model": j.get("model")})
        except Exception:      # noqa: BLE001
            pass
        return r
    LC.httpx.Client.post = post
    _p = H.paths
    H.paths = lambda ds, v="": _p(ds, v)[:2]     # run_openie 는 paths() 가 두 값을 돌려주던 때의 코드(finlaw 때와 같은 처리)
    H.load_pp = lambda ds: (texts, pids, [])
    print(f"[admin2-openie] 31B, 문단 {len(texts):,}, 새 문단 {len(texts) - NB}", flush=True)
    H.run_openie("admin2_full", a.workers)
    n = len(list((CACHE / "hipporag2_admin2_full" / "openie").glob("*.json")))
    print(f"[admin2-openie] 31B 추출 파일 {n}/{len(texts)}", flush=True)
    summarize(UF)
    # 추출 조건 점검: 같은 run_openie 로 표본 120개를 별도 캐시에(파일 이름 = 코퍼스 위치)
    cal = CACHE / "admin2_calib_31b"
    CUR["f"] = CF
    H.load_pp = lambda ds: ([texts[i] if i in set(CAL_POS) else "" for i in range(NB)], pids[:NB], [])
    H.paths = lambda ds, v="": (cal, None)
    (cal / "openie").mkdir(parents=True, exist_ok=True)
    import builtins
    H.range = lambda n: [i for i in CAL_POS if i < n]   # run_openie 안의 range(len(texts)) 를 표본 위치로만(이 모듈 안에서만, 요청·저장 방식은 그대로)
    H.run_openie("admin2_calib", a.workers)
    H.range = builtins.range; H.paths = _p
    calib_report("31b", CACHE / "hipporag2_admin_full" / "openie", cal / "openie")
else:
    import httpx
    from src.track_01.graph_rag.hipporag2_korean import NER_SYSTEM, ONE_SHOT_PARA, ONE_SHOT_NER_OUT, RE_SYSTEM, RE_FRAME, ONE_SHOT_RE_OUT, parse_json
    from concurrent.futures import ThreadPoolExecutor, as_completed
    assert a.base, "--base 가 필요하다"
    BASE = a.base.rstrip("/")
    cl = httpx.Client(trust_env=False, timeout=300.0)
    models = cl.get(BASE + "/v1/models").json()["data"]
    model_id = models[0]["id"]; server_len = models[0].get("max_model_len")
    assert "e4b" in model_id.lower(), f"4B(gemma-4-E4B) 서버가 아니다: {model_id}"
    try:
        version = cl.get(BASE + "/version").json().get("version")
    except Exception:      # noqa: BLE001
        version = None
    MAX_MODEL_LEN = 4096   # 원래 행정문서 4B 서버의 컨텍스트(openie_4b.MAX_MODEL_LEN)
    copy_base(CACHE / "openie_4b_admin_full" / "openie", CACHE / "openie_4b_admin2_full" / "openie")

    def chat(stage, messages, max_tokens, rec):
        """openie_4b.chat 과 같은 요청. 원래 서버(컨텍스트 4,096)가 거절했을 요청은 버리고 출력 한도를 절반으로 줄여 다시 보낸다."""
        msgs = [dict(m) for m in messages]
        if msgs and msgs[0]["role"] == "system":
            sys_txt = msgs.pop(0)["content"]
            for m in msgs:
                if m["role"] == "user":
                    m["content"] = sys_txt + "\n\n" + m["content"]
                    break
        mt = min(max_tokens, MAX_MODEL_LEN - 256)
        while mt >= 128:
            t0 = time.time()
            r = cl.post(BASE + "/v1/chat/completions", json={"model": model_id, "messages": msgs, "max_tokens": mt, "temperature": 0.0})
            if r.status_code == 400 and any(k in r.text for k in ("max_tokens", "context", "maximum", "length")):
                log_usage({"t": t0, "stage": stage, "max_tokens": mt, "status": 400, "seconds": round(time.time() - t0, 2)})
                mt //= 2; continue
            r.raise_for_status()
            j = r.json(); u = j.get("usage") or {}
            over = (u.get("prompt_tokens") or 0) + mt > MAX_MODEL_LEN
            log_usage({"t": t0, "stage": stage, "max_tokens": mt, "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                       "seconds": round(time.time() - t0, 2), "finish_reason": j["choices"][0].get("finish_reason"), "over_4096": over, "model": j.get("model")})
            rec.setdefault("calls", []).append({"stage": stage, "max_tokens": mt, "usage": u, "finish_reason": j["choices"][0].get("finish_reason"), "over_4096": over})
            if over:
                mt //= 2; continue
            return j["choices"][0]["message"]["content"]
        raise RuntimeError("프롬프트가 컨텍스트(4096)에 비해 너무 김")

    def work(i, out):
        cf = out / "openie" / f"{i}.json"
        if cf.exists():
            return
        p = texts[i]; rec = {"passage_id": pids[i]}
        ents = parse_json(chat("NER", [{"role": "system", "content": NER_SYSTEM}, {"role": "user", "content": ONE_SHOT_PARA},
                                       {"role": "assistant", "content": ONE_SHOT_NER_OUT}, {"role": "user", "content": p}], 1024, rec), "named_entities")
        ne_json = json.dumps({"named_entities": ents}, ensure_ascii=False)
        one = [{"role": "system", "content": RE_SYSTEM}, {"role": "user", "content": RE_FRAME.format(passage=ONE_SHOT_PARA, named_entity_json=ONE_SHOT_NER_OUT)},
               {"role": "assistant", "content": ONE_SHOT_RE_OUT}, {"role": "user", "content": RE_FRAME.format(passage=p, named_entity_json=ne_json)}]
        zero = [{"role": "system", "content": RE_SYSTEM}, {"role": "user", "content": RE_FRAME.format(passage=p, named_entity_json=ne_json)}]
        triples_raw = []
        for name, msgs in (("oneshot", one), ("zeroshot", zero)):
            try:
                triples_raw = parse_json(chat("RE", msgs, 2048, rec), "triples"); rec["re_path"] = name
                break
            except Exception as e:  # noqa: BLE001
                rec.setdefault("errors", []).append(f"{name}: {type(e).__name__}: {e}")
                continue
        triples = [t for t in triples_raw if isinstance(t, list) and len(t) == 3 and all(isinstance(x, str) and x.strip() for x in t)]
        json.dump(rec, open(out / "raw" / f"{i}.json", "w", encoding="utf-8"), ensure_ascii=False)
        json.dump({"named_entities": ents, "triples": triples}, open(cf, "w", encoding="utf-8"), ensure_ascii=False)

    def run(todo, out, label):
        (out / "openie").mkdir(parents=True, exist_ok=True); (out / "raw").mkdir(parents=True, exist_ok=True)
        todo = [i for i in todo if not (out / "openie" / f"{i}.json").exists()]
        print(f"[admin2-openie] 4B {label}: {model_id} (서버 max_model_len {server_len}, vLLM {version}; 원래 컨텍스트 4,096 을 흉내 냄), 남은 {len(todo)}", flush=True)
        t0 = time.time(); done = err = 0
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for f in as_completed([ex.submit(work, i, out) for i in todo]):
                try:
                    f.result()
                except Exception as e:   # noqa: BLE001
                    err += 1
                    if err <= 5:
                        print(f"[admin2-openie] ERROR {e}", flush=True)
                done += 1
                if done % 100 == 0 or done == len(todo):
                    print(f"[admin2-openie] {label} {done}/{len(todo)} (err={err})", flush=True)
        return time.time() - t0, err

    out = CACHE / "openie_4b_admin2_full"
    el, err = run(range(NB, len(texts)), out, "새 문단")
    meta = {"model_id": model_id, "server_max_model_len": server_len, "vllm": version, "base": "원격 E4B 서버(주소는 logs/a_run.log)",
            "emulated_max_model_len": MAX_MODEL_LEN, "ner_max_tokens": 1024, "re_max_tokens": 2048, "workers": a.workers,
            "new_passages": len(texts) - NB, "elapsed_sec": round(el, 1), "errors": err}
    json.dump(meta, open(out / "run_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n = len(list((out / "openie").glob("*.json")))
    print(f"[admin2-openie] 4B 추출 파일 {n}/{len(texts)} (err={err})", flush=True)
    summarize(UF)
    CUR["f"] = CF
    run(CAL_POS, CACHE / "admin2_calib_4b", "표본")
    calib_report("4b", CACHE / "openie_4b_admin_full" / "openie", CACHE / "admin2_calib_4b" / "openie")
