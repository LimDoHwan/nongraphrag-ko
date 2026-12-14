"""완전 일치 규칙(link_exact, 137.5)으로 admin single 의 comp 검색 조정 5개 구성을 다시 검색한다 (2026-12-14, 138.2·139.4, 부록 A <표 40>~<표 42> 의 single 열). 검색까지만.
  comp-p05     comp, 문단 가중 계수 0.5                기준 results/track_02/linearrag-new-comp-pnw0.5_admin_single/predictions.json
  comp-p1      comp, 계수 1.0                          기준 linearrag-new-comp-pnw1_admin_single
  comp-p05doc  comp, 계수 0.5 + PRF(문서, β 0.6)        기준 linearrag-new-comp-pnw0.5-prf0.6_admin_single
  comp-p1doc   comp, 계수 1.0 + PRF(문서)               기준 linearrag-new-comp-pnw1-prf0.6_admin_single
  comp-p1sent  comp, 계수 1.0 + PRF(문장)               기준 linearrag-new-comp-pnw1-prf0.6sent_admin_single
기준(원래 결과 폴더)은 엔진 main 의 여러 작업자 실행이라 한 스레드 재현이 맞지 않을 수 있다. 그래서 고치기 전 동작도 한 스레드로 모든 문항을 다시 계산해
"고치기 전" 값으로 쓰고, 원래 저장값과 상위 5가 다른 문항 수를 함께 적는다(run_lawcase.py 와 같은 방식).
출력: results/track_02/linkfix_exact/{구성}_admin_single.json, logs/linkfix_exact_single_variants.json
실행: python scripts/linkfix/run_single_variants.py"""
import json, math, os, sys, threading, time
from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "4")
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts/law", ROOT / "scripts/linkfix"):
    sys.path.insert(0, str(p))
import torch
torch.set_num_threads(4)


def guard():
    while True:
        avail = int([l for l in open('/proc/meminfo') if l.startswith('MemAvailable')][0].split()[1]) // 1024
        if avail < 6000:
            print(f'[중단] 여유 메모리 {avail}MB', flush=True); os._exit(3)
        time.sleep(2)


threading.Thread(target=guard, daemon=True).start()
import src.track_02.linearrag.engine as E                        # noqa: E402
import fast_pw                                                   # noqa: E402
import link_exact as L                                           # noqa: E402
from src.track_02.common.datasets import load_dataset            # noqa: E402
fast_pw.install()
_real, _inst = E.Embedder, {}
E.Embedder = lambda *a, **k: _inst.setdefault("e", _real(*a, **k))
RES = ROOT / "results/track_02"; OUT = RES / "linkfix_exact"; LOG = ROOT / "logs/linkfix_exact_single_variants.json"
CONFIGS = [("comp-p05", 0.5, 0.0, False, "linearrag-new-comp-pnw0.5"), ("comp-p1", 1.0, 0.0, False, "linearrag-new-comp-pnw1"),
           ("comp-p05doc", 0.5, 0.6, False, "linearrag-new-comp-pnw0.5-prf0.6"), ("comp-p1doc", 1.0, 0.6, False, "linearrag-new-comp-pnw1-prf0.6"),
           ("comp-p1sent", 1.0, 0.6, True, "linearrag-new-comp-pnw1-prf0.6sent")]
P, Q = load_dataset("admin_single")


def mcn(a, b):
    x = sum(1 for i, j in zip(a, b) if i and not j); y = sum(1 for i, j in zip(a, b) if j and not i); m = x + y
    p = 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, k) for k in range(min(x, y) + 1)) / 2 ** m)
    return x, y, p


report = json.load(open(LOG, encoding="utf-8")) if LOG.exists() else {}
for name, pnw, beta, sent, fold in CONFIGS:
    if (OUT / f"{name}_admin_single.json").exists():
        print(f"[exact-single] {name}: 이미 있음, 건너뜀", flush=True); continue
    st = {str(x["id"]): [str(y) for y in x["retrieved"][:5]] for x in json.load(open(RES / f"{fold}_admin_single" / "predictions.json", encoding="utf-8"))}
    L.uninstall(); fast_pw.install()
    t0 = time.time()
    rag = E.LinearRAG("admin_single", "comp", pnw=pnw, prf_beta=beta, prf_sent=sent); rag.index(P)
    e_before = rag.g.ecount()
    before = {str(q["id"]): [str(x) for x in rag.retrieve_one(q["question"])][:5] for q in Q}
    t1 = time.time()
    L.STATS.clear(); L.install(); rag._build_graph(); e_after = rag.g.ecount()
    after = {str(q["id"]): [str(x) for x in rag.retrieve_one(q["question"])][:5] for q in Q}
    again = [str(q["id"]) for q in Q[:10] if [str(x) for x in rag.retrieve_one(q["question"])][:5] != after[str(q["id"])]]
    items = []
    for q in Q:
        i = str(q["id"]); sup = set(map(str, q["supporting"]))
        items.append({"id": i, "retrieved": after[i], "before": before[i], "stored": st[i], "r5": int(sup <= set(after[i])),
                      "r5_before": int(sup <= set(before[i])), "r5_stored": int(sup <= set(st[i]))})
    new = [x["r5"] for x in items]; old = [x["r5_before"] for x in items]; x, y, p = mcn(new, old)
    out = {"system": f"linearrag-new-{name}", "dataset": "admin_single", "n": len(items), "config": {"pnw": pnw, "prf_beta": beta, "prf_sent": sent},
           "r5": round(sum(new) / len(items), 4), "r5_before": round(sum(old) / len(items), 4), "won": x, "lost": y, "p": round(p, 5),
           "r5_stored": round(sum(it["r5_stored"] for it in items) / len(items), 4), "stored_vs_before_diff": sum(it["stored"] != it["before"] for it in items),
           "top5_changed": sum(it["retrieved"] != it["before"] for it in items),
           "method": "link_exact(137.5), 고치기 전·고친 뒤 모두 한 스레드로 다시 계산"}
    json.dump({**out, "items": items}, open(OUT / f"{name}_admin_single.json", "w", encoding="utf-8"), ensure_ascii=False)
    report[name] = {**{k: v for k, v in out.items() if k != "method"}, "문서엔티티끈_원래": e_before, "문서엔티티끈_수정": e_after,
                    "규칙_통계": dict(L.STATS), "초": round(time.time() - t0, 1), "끝에_다시계산_다른문항(앞10)": again}
    json.dump(report, open(LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[exact-single] {name}: R@5 {out['r5_before']:.3f}(한 스레드, 고치기 전) → {out['r5']:.3f} (수정만 {x} / 원래만 {y}, p={p:.4f}); "
          f"원래 저장값 R@5 {out['r5_stored']:.3f}, 저장값과 다른 문항 {out['stored_vs_before_diff']}", flush=True)
    del rag
print("[exact-single] 끝", flush=True)
