"""scripts/law/l1_index_nollm.py 의 CompSpNER 를 그대로 옮긴 것(import 해도 아무것도 실행하지 않는다). 원본은 scripts/explore_compsp/run_compsp.py."""
import src.track_02.linearrag.engine as E


class CompSpNER(E.KiwiNER):
    """scripts/explore_compsp/run_compsp.py 의 CompSpNER 를 글자 그대로 옮긴 것.
    (2026-12-08: 처음에는 그 파일을 import 했는데, 그 파일은 모듈 수준에서 행정문서 compsp 실험을 실행하므로 옮겨 적었다.)"""
    def __init__(self):
        super().__init__('comp')

    def _toks_to_ents(self, tokens):
        ents, run = [], []

        def flush():
            if not run: return
            ents.append(''.join(t.form for t in run))
            segs = [[run[0]]]
            for a, b in zip(run, run[1:]):
                if b.start > a.start + a.len: segs.append([b])
                else: segs[-1].append(b)
            if len(segs) > 1:
                ents.extend(''.join(t.form for t in s) for s in segs)
        for t in tokens:
            if t.tag in self.NOUN: run.append(t)
            else: flush(); run.clear()
        flush()
        return E._dedup(ents)
