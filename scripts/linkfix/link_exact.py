"""LinearRAG 의 문서–엔티티 대응을 추출 기록으로만 정하는 덧씌우기 — 완전 일치 규칙 (2026-12-13, 공유 문서 137.5). engine.py 는 고치지 않는다.

대응: 문서에 엔티티가 있는 것은 그 문서의 추출 기록(ner.json 의 p2e)에 그 엔티티가 있을 때만이다. 문장은 그 문장의 추출 기록(s2e)으로 판단한다.
횟수: 기록된 문서 안에서는 원래처럼 원문에서 글자 수를 센다(text.count). 0번이면 공백 문자(\\s)를 지운 글자로 세고, 그래도 0번이면 1로 둔다.
적용하는 곳 세 군데(엔진이 엔티티 글자를 본문과 대조하는 곳 전부, 엔티티 가중 b1~b5 는 쓰지 않으므로 제외):
  1. _build_graph      : 문서–엔티티 끈 = 기록된 (문서, 엔티티) 쌍 전부, 무게 = 횟수 / 그 문서의 횟수 합 (식은 그대로)
  2. _passage_weights  : 활성 엔티티의 점수는 그 엔티티가 기록된 문서에만 준다(원래는 본문 전체 부분 일치). fast_pw 판과 같은 순서로 더한다.
  3. retrieve_one      : PRF(문장)의 문장 고르기 = 그 문장의 추출 기록에 활성 엔티티가 있는 문장 (기록을 찾지 못한 문장 수는 STATS 에 적는다)
질문 엔티티를 저장된 엔티티에 잇는 단계(임베딩이 가장 가까운 엔티티)와 엔티티–문장 전파는 원래 그대로(이미 기록 기준이다).
install() 로 켜고 uninstall() 로 원래(fast_pw 판 포함)로 되돌린다."""
import math
import re
import numpy as np
import src.track_02.linearrag.engine as E

WS = re.compile(r"\s+")
_ORIG = {}
STATS = {}


def ns(s):
    return WS.sub("", s)


def _records(self):
    """문서별 기록된 엔티티의 횟수와 엔티티 → [(문서 번호, 횟수)] (문서 번호 오름차순)."""
    if "_rec_cnt" in self.__dict__:
        return
    rec, inv = [], {}
    raw = fb_ns = fb_one = 0
    for pi, p in enumerate(self.passages):
        t = p["text"]; tn = None; d = {}
        for e in self.p2e[p["id"]]:
            c = t.count(e)
            if c > 0:
                raw += 1
            else:
                if tn is None:
                    tn = ns(t)
                c = tn.count(ns(e))
                if c > 0:
                    fb_ns += 1
                else:
                    c = 1; fb_one += 1
            d[e] = c
            ei = self.eidx.get(e)
            if ei is not None:
                inv.setdefault(ei, []).append((pi, c))
        rec.append(d)
    self._rec_cnt, self._rec_inv = rec, inv
    STATS.update({"기록_쌍": raw + fb_ns + fb_one, "원문에서_셈": raw, "공백지운글자로_셈": fb_ns, "1로_둠": fb_one})


def _build_graph(self):
    _records(self)
    self.ew = self._entity_weights()   # b0 이면 {}
    pnodes = [f"p::{p}" for p in self.pid]
    enodes = [f"e::{e}" for e in self.entities]
    names = pnodes + enodes
    self.g = E.ig.Graph(directed=False)
    self.g.add_vertices(names)
    self.name2v = {n: i for i, n in enumerate(names)}
    self.p_vidx = [self.name2v[n] for n in pnodes]
    edges, weights = [], []
    for pi, p in enumerate(self.passages):
        cnts = self._rec_cnt[pi]                                    # ← 바뀐 곳: 기록된 쌍과 그 횟수
        tot = sum(cnts.values()) or 1
        for e, c in cnts.items():
            if c > 0:
                edges.append((self.name2v[f"p::{p['id']}"], self.name2v[f"e::{e}"]))
                weights.append(c / tot * (1.0 + self.ew.get(e, 0.0)))
    idxed = []                                                       # 인접 문서 끈(wiki_ko): 원래 그대로
    for p in self.passages:
        t = p["text"].lstrip()
        if t[:20].split(":", 1)[0].isdigit():
            idxed.append((int(t.split(":", 1)[0]), p["id"]))
    idxed.sort()
    for a, b in zip(idxed, idxed[1:]):
        edges.append((self.name2v[f"p::{a[1]}"], self.name2v[f"p::{b[1]}"]))
        weights.append(1.0)
    self.g.add_edges(edges)
    self.g.es["weight"] = weights


def _passage_weights(self, qv, actived):
    """scripts/law/fast_pw.py 의 _passage_weights 와 같고, (문서, 횟수) 목록을 기록된 문서로만 만든다."""
    _records(self)
    pw = np.zeros(self.g.vcount())
    sims = self.pemb @ qv
    order = np.argsort(-sims)
    s = sims[order]
    rng = s.max() - s.min() or 1.0
    norm = {int(order[i]): (s[i] - s.min()) / rng for i in range(len(order))}
    bonus = [0.0] * len(self.passages)
    for ei, (sc, tier) in actived.items():
        div = tier if tier >= 1 else 1
        for pi, occ in self._rec_inv.get(ei, ()):                   # ← 바뀐 곳
            bonus[pi] += sc * math.log(1 + occ) / div
    for pi in range(len(self.passages)):
        score = E.PASSAGE_RATIO * norm[pi] + math.log(1 + bonus[pi])
        pw[self.p_vidx[pi]] = score * self.pnw
    return pw


def retrieve_one(self, q):
    """engine.LinearRAG.retrieve_one 과 같고, PRF(문장)의 문장 고르기만 문장의 추출 기록으로 한다."""
    qv = np.asarray(self.emb.encode(q, batch_size=1), dtype=np.float32)
    dense_order = list(np.argsort(-(self.pemb @ qv)))
    seed_idx, seed_scores = self._seed_entities(q)
    if not seed_idx:
        return [self.pid[i] for i in dense_order[:E.TOPK]]
    ent_w, actived = self._activate(qv, seed_idx, seed_scores)
    dsc = self._ppr_scores(qv, ent_w, actived)
    lin_order = list(np.argsort(-dsc))
    if self.prf_beta > 0:
        ctx = None
        if self.prf_sent:
            sents, keys = [], []
            for pi in lin_order[:3]:
                for s in self.ner.kiwi.split_into_sents(self.ptext[pi]):
                    st = s.text.strip()
                    if len(st) >= 10:
                        sents.append(st); keys.append(s.text)
            if sents:
                se = np.asarray(self.emb.encode(sents, batch_size=64), dtype=np.float32)
                se = se / (np.linalg.norm(se, axis=1, keepdims=True) + 1e-9)
                sim = se @ qv
                act = {self.entities[ei] for ei in actived}
                idxs = []
                for i, (k, st) in enumerate(zip(keys, sents)):
                    rec = self.s2e.get(k, self.s2e.get(st))
                    STATS["PRF_문장"] = STATS.get("PRF_문장", 0) + 1
                    if rec is None:
                        STATS["PRF_기록없는문장"] = STATS.get("PRF_기록없는문장", 0) + 1
                        continue
                    if act & set(rec):                                # ← 바뀐 곳
                        idxs.append(i)
                if not idxs:
                    idxs = list(range(len(sents)))
                idxs = sorted(idxs, key=lambda i: -sim[i])[:6]
                ctx = se[idxs].mean(axis=0)
        if ctx is None:
            ctx = self.pemb[lin_order[:3]]
            ctx = (ctx / (np.linalg.norm(ctx, axis=1, keepdims=True) + 1e-9)).mean(axis=0)
        qv2 = qv + self.prf_beta * ctx
        qv2 = (qv2 / (np.linalg.norm(qv2) + 1e-9)).astype(np.float32)
        dsc = self._ppr_scores(qv2, ent_w, actived)
        lin_order = list(np.argsort(-dsc))
    if self.rrf:
        return self._rrf(lin_order, dense_order)
    return [self.pid[i] for i in lin_order[:E.TOPK]]


def install():
    for k in ("_build_graph", "_passage_weights", "retrieve_one"):
        _ORIG.setdefault(k, getattr(E.LinearRAG, k))
    E.LinearRAG._build_graph = _build_graph
    E.LinearRAG._passage_weights = _passage_weights
    E.LinearRAG.retrieve_one = retrieve_one


def uninstall():
    for k, v in _ORIG.items():
        setattr(E.LinearRAG, k, v)
