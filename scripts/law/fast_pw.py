"""LinearRAG 검색의 _passage_weights 를 결과가 같게 빠르게 하는 덧씌우기 (2026-12-08). engine.py 는 고치지 않는다.
원래 함수는 질문마다 '모든 문서 × 활성 엔티티'에 대해 text.count(엔티티)를 다시 센다(파이썬 문자열 반복, 질문당 수백만 번).
여기서는 엔티티마다 처음 한 번만 모든 문서에서 text.count 를 세어 (문서, 횟수) 목록으로 기억해 두고 다시 쓴다.
같은 text.count 값을 쓰고, 문서마다 활성 엔티티를 더하는 순서(actived 의 순서)도 원래와 같아 부동소수점 결과까지 같다."""
import math
import numpy as np
import src.track_02.linearrag.engine as E


def install():
    def _passage_weights(self, qv, actived):
        cache = self.__dict__.setdefault("_occ_cache", {})
        pw = np.zeros(self.g.vcount())
        sims = self.pemb @ qv
        order = np.argsort(-sims)
        s = sims[order]
        rng = s.max() - s.min() or 1.0
        norm = {int(order[i]): (s[i] - s.min()) / rng for i in range(len(order))}
        bonus = [0.0] * len(self.passages)
        for ei, (sc, tier) in actived.items():
            occ_list = cache.get(ei)
            if occ_list is None:
                e = self.entities[ei]
                occ_list = [(pi, c) for pi, t in enumerate(self.ptext) for c in (t.count(e),) if c > 0]
                cache[ei] = occ_list
            div = tier if tier >= 1 else 1
            for pi, occ in occ_list:
                bonus[pi] += sc * math.log(1 + occ) / div
        for pi in range(len(self.passages)):
            score = E.PASSAGE_RATIO * norm[pi] + math.log(1 + bonus[pi])
            pw[self.p_vidx[pi]] = score * self.pnw
        return pw
    E.LinearRAG._passage_weights = _passage_weights
