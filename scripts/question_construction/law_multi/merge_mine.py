# [공개본] 작업 PC의 절대 경로를 저장소 기준 경로로 바꿨다. 그 밖은 원고 쪽 도구 그대로이다.
"""원고 쪽이 직접 쓴 2판 질문(시험 0~11 + 묶음 12~711)을 모아 규칙 검사·중복 제거를 하고, 점검용 묶음을 만든다.
사용: merge_mine.py merge     -> tools/law_v2/cand_v2.json, chk/nodoc_*.txt, chk/aonly_*.txt, chk/form_*.txt
      merge_mine.py select    -> chk/ans_*.json(점검자 답), chk/formres_*.json(형식 판정)을 읽어 data/law_ko/questions_law_v2.json
"""
import json, sys, glob
from collections import Counter
from pathlib import Path
sys.path.insert(0, 'scripts/question_construction/law_multi'); sys.path.insert(0, '.')
from q_v2 import check, check_v2, cases, seeds, D          # noqa: E402
from src.track_02.data.synthesize_law import nz             # noqa: E402
from src.track_01.common.evaluation import contain_acc      # noqa: E402

H = Path('scripts/question_construction/law_multi'); K = H / 'chk'
S = {s['seed_no']: s for s in seeds}
WRITER = 'claude-opus-5-5 (원고 쪽 Claude Code 세션과 하위 작업자가 직접 작성)'
NODOC_N, AONLY_N, FORM_N = 150, 50, 300


def load_rows():
    rows = json.load(open(H / 'mine_pilot.json', encoding='utf-8'))
    for f in sorted(glob.glob(str(H / 'out' / 'o*.json'))):
        rows += json.load(open(f, encoding='utf-8'))
    return rows


def merge():
    rows = load_rows()
    cnt = Counter(r['seed_no'] for r in rows)
    want = set(range(712))
    miss = sorted(want - set(cnt)); dup = sorted(k for k, v in cnt.items() if v > 1); extra = sorted(set(cnt) - want)
    print(f'[merge] 행 {len(rows)}, 씨앗 0~711 가운데 빠짐 {len(miss)} {miss[:20]}, 중복 {dup[:20]}, 범위 밖 {extra[:20]}')
    seen_seed, out, why, seenq = set(), [], Counter(), set()
    for r in sorted(rows, key=lambda r: r['seed_no']):
        if r['seed_no'] in seen_seed or r['seed_no'] not in want: continue
        seen_seed.add(r['seed_no'])
        if not r.get('valid'): why['작성자가 valid=false'] += 1; continue
        s = S[r['seed_no']]; A, B = cases[s['a']], cases[s['b']]
        res = check(r, A['text_plain'], B['text_plain'], A['text_cited'], B['text_cited']) or check_v2(r, A, B)
        if res is None and nz(r['question']) in seenq: res = '질문 중복'
        if res: why[res] += 1; continue
        seenq.add(nz(r['question']))
        out.append({'id': f"law2_{s['seed_no']}", 'hops': 2, 'anchor': r['anchor'].strip(), 'docs': [s['a'], s['b']],
                    'supporting_facts': [s['a'], s['b']], 'question': r['question'].strip(), 'answer': r['answer'].strip(),
                    'question_type': 'multi-hop', 'source': 'law_citation_v2', 'seed_no': s['seed_no'], 'seed_tier': s['tier'],
                    'writer': WRITER})
    json.dump(out, open(H / 'cand_v2.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'[merge] 규칙 통과 {len(out)} | 탈락: ' + ', '.join(f'{k} {v}' for k, v in why.most_common()))
    K.mkdir(exist_ok=True)
    for f in K.glob('*.txt'): f.unlink()
    for i in range(0, len(out), NODOC_N):
        part = out[i:i + NODOC_N]
        (K / f'nodoc_{i // NODOC_N:02d}.txt').write_text(''.join(f"### {q['id']}\n질문: {q['question']}\n\n" for q in part), encoding='utf-8')
    for i in range(0, len(out), AONLY_N):
        part = out[i:i + AONLY_N]
        (K / f'aonly_{i // AONLY_N:02d}.txt').write_text(''.join(
            f"### {q['id']}\n[판례]\n{cases[q['docs'][0]]['text_cited']}\n질문: {q['question']}\n\n" for q in part), encoding='utf-8')
    for i in range(0, len(out), FORM_N):
        part = out[i:i + FORM_N]
        (K / f'form_{i // FORM_N:02d}.txt').write_text(''.join(
            f"### {q['id']}\n질문: {q['question']}\n정답: {q['answer']}\n\n" for q in part), encoding='utf-8')
    print('[merge] 점검 묶음:', sorted(p.name for p in K.glob('*.txt')))


def load_ans(pat):
    d = {}
    for f in sorted(K.glob(pat)):
        for r in json.load(open(f, encoding='utf-8')): d[r['id']] = r
    return d


def select():
    cand = json.load(open(H / 'cand_v2.json', encoding='utf-8'))
    nd, ao, fm = load_ans('ans_nodoc_*.json'), load_ans('ans_aonly_*.json'), load_ans('formres_*.json')
    rows, why = [], Counter()
    for q in cand:
        n, a, f = nd.get(q['id']), ao.get(q['id']), fm.get(q['id'])
        cn = None if n is None else bool(contain_acc(str(n.get('prediction', '')), q['answer']))
        ca = None if a is None else bool(contain_acc(str(a.get('prediction', '')), q['answer']))
        form = None if f is None else str(f.get('verdict', '')).strip().upper().startswith('YES')
        ok = cn is False and ca is False and form is True
        if cn is None or ca is None or form is None: why['점검 답 없음'] += 1
        elif cn: why['문서 없이 맞힘'] += 1
        elif ca: why['A만 보고 맞힘'] += 1
        elif not form: why['형식 NO'] += 1
        rows.append({**q, 'check_contain': {'none': cn, 'a': ca}, 'check_form': form,
                     'check_form_reason': (f or {}).get('reason', ''), 'check_pass': ok})
    json.dump(rows, open(D / 'questions_law_v2_cand.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    keep = [{k: v for k, v in r.items() if not k.startswith('check_')} for r in rows if r['check_pass']]
    json.dump(keep, open(D / 'questions_law_v2.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'[select] 규칙 통과 {len(rows)}, 최종 {len(keep)} | 탈락: ' + ', '.join(f'{k} {v}' for k, v in why.most_common()))
    print(f"[select] 문서 없이 맞힘 {sum(r['check_contain']['none'] is True for r in rows)}, A만 보고 맞힘 {sum(r['check_contain']['a'] is True for r in rows)}, "
          f"형식 NO {sum(r['check_form'] is False for r in rows)}")


if __name__ == '__main__':
    {'merge': merge, 'select': select}[sys.argv[1]]()
