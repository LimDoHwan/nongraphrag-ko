# nongraphRAG-ko

**관계 없는 그래프 RAG의 한국어 엔티티 추출 방식별 비용-효과 분석 — LLM 색인 투자는 어디에서 성능으로 이어지는가**의 재현 저장소입니다.

관계 추출 없이 엔티티만으로 그래프를 만드는 LinearRAG(Zhuang et al., 2026)를 한국어 코퍼스 두 개(영어 위키 기원 `wiki_ko`, AI-Hub 행정문서 `admin`)에 적용했습니다. 이 저장소로 다음 세 가지를 비교·재현할 수 있습니다.

- 엔티티 추출 방식(고유명사·명사 전체·복합명사 결합·통계 사전·LLM 증류 사전)
- LLM 관계 그래프(HippoRAG2)와의 성능·색인 비용
- 검색 조정(dense-seed, PRF)의 효과

**전체 결과는 [`RESULTS.md`](RESULTS.md)의 통합 결과표**(51개 시스템 × 4개 집합 × GPT-Acc·R@5·Contain)에서 바로 볼 수 있습니다.

## 재현 수준

| 수준 | 무엇을 | 필요한 것 | 방법 |
|:--|:--|:--|:--|
| ① 표 재생성 | 논문의 결과표, 가설 검정(p값·신뢰구간), 비용 표 | Python만 (GPU·LLM·원천 데이터 불필요) | [표 재생성](#1-표-재생성) |
| ② 검색 재실행 | R@5와 검색 결과 | 임베딩 모델(bge-m3), admin은 AI-Hub 원천 | [검색 재실행](#2-검색-재실행) |
| ③ 전체 재실행 | 응답 생성·판정, HippoRAG2 색인, 증류 사전 | vLLM 서버(gemma-4-31B-it, gemma-4-E4B-it), OpenAI API | [전체 재실행](#3-전체-재실행) |

같은 코드와 설정으로 다시 실행했을 때 검색 결과는 동일하게 재현되었습니다(admin 24개 실행의 R@5 전부 일치, wiki_ko 3개 실행의 1,000문항 검색 결과 전부 일치). LLM 생성(질의 합성, 번역, 응답)은 temperature 0이어도 서빙 환경에 따라 달라질 수 있으므로, 합성 질의·번역본·문항별 결과를 파일로 함께 제공합니다.

## 저장소 구성

```
RESULTS.md       통합 결과표 (analysis/integrated_table.py가 생성)
THIRD_PARTY_NOTICES.md  제3자 라이선스 고지 (HippoRAG, MIT)
analysis/        표 재생성 스크립트, 시스템 목록(systems.csv), 논문 수록값(reference/),
                 탐색 실험 목록(systems_explore.csv)·분석(explore_compsp.py)
data/
  2wiki_ko/      wiki_ko: 2WikiMultiHopQA 한국어 번역본 (Apache-2.0, LICENSE·NOTICE 참조)
  wiki_ko/       wiki_ko 엔티티 사전
  admin_ko/      admin: 합성 질의, 엔티티 사전, 코퍼스 문서 ID 목록, 체크섬 (원문 없음)
results/track_02/  시스템×데이터셋별 eval.json, predictions.json (41개 시스템 × 4개 집합 + hard2k 5개)
                 LinearRAG 계열의 wiki_ko 결과는 {시스템}_wiki_ko_v2/ (아래 "wiki_ko_v2" 참조)
scripts/         데이터 구축·복원, 시스템 실행, 보조 분석
src/track_02/    실험 코드 (LinearRAG 재구현, HippoRAG2 재구현, Vanilla RAG, 데이터 합성)
src/track_01/    공용 모듈 (임베딩, LLM 클라이언트, 평가)
```

## 환경

- Python 3.12, Ubuntu 22.04에서 실행했습니다. 패키지 버전은 `requirements.lock.txt`에 있습니다.
- 형태소 분석기 kiwipiepy 0.23.1(모델 0.23.0), 임베딩 BAAI/bge-m3, LLM 서빙 vLLM 0.27.1을 썼습니다.

```bash
pip install -r requirements.lock.txt
cp .env.example .env            # 수준 ②·③에서 필요한 값만 채운다
```

## 1. 표 재생성

GPU와 원천 데이터 없이, 저장소에 든 문항별 결과만으로 논문의 표를 다시 만듭니다.

```bash
cd analysis
python integrated_table.py     # 통합 결과표 RESULTS.md: 41개 시스템 + 탐색 실험 10개 행 (원고 제4장 제1절이 가리키는 표)
python master_table.py        # 통합 결과표의 41개 시스템 행 × 4개 집합, 기준값(reference/appendix_b.csv)과 자동 대조 (탐색 조건 10행은 explore_compsp.py·integrated_table.py)
python hypothesis_tests.py    # 제4장 <표 21> H1 보조 비교(noun 대 nnp)·<표 22> 복합명사 결합과 통계 사전의 효과, <표 25>·<표 26>(H3 (가)), <표 29>, 부록 B <표 64>(H5 관련, 본문은 제4장 제5절 제3항: 검색 조정 대 comp, 다중 도약)·<표 63>의 single 대 comp 열(단일 도약, R@5 값은 <표 65>): 정확 McNemar 검정, 95% 신뢰구간
python h1_vanilla_tests.py   # 제4장 <표 21> H1 검정 결과와 추출 범위의 보조 비교(Vanilla RAG와의 비교 행, 2026-10-31 추가): nnp·noun·comp·gazcomp(PMI)·compsp·대표 구성 대 Vanilla RAG, 정확 McNemar, 보정 없는 원 p값
python item_level_csv.py      # 제출용 문항별 결과 CSV 3개(통합 결과표 51행 × 4개 집합, 문단 가중 계수 스윕, 스윕 확인용)와 데이터 딕셔너리 → item_level/ (2026-11-02 추가)
python cost.py                # 부록 D <표 73> 토큰, 제4장 <표 31> GPU-시간·화폐 환산, <표 36> ICER, <표 34> 비용 구조
python supplementary_analysis.py  # 부록 E 보완 분석: <표 78> 필터 통과·제거 문항 대조, <표 81> 판정 비교의 지표별 검정, <표 82> GPT-Acc와 Contain의 일치, <표 83> 집합별 최고와의 격차 (2026-11-22 추가, 7절)
```

- **스크립트와 원고 표의 대응**(2026-11-22 원고 30단계 기준. 원고 29·30단계에서 표 번호를 <표 1>~<표 83>으로, 부록을 A~E로 다시 매겼습니다. 이전 번호와의 관계는 7절 끝의 "원고 판과 표 번호")
  - `integrated_table.py` → `RESULTS.md`: 통합 결과표 전체(41개 시스템 + 탐색 조건 10행). 원고는 이 표를 싣지 않고 제4장 제1절에서 이 파일을 가리킵니다
  - `hypothesis_revision_tests.py`: <표 27>(wiki noun 행), <표 33>, <표 39>·부록 B <표 63>(H5 보조), 부록 B <표 58>, <표 60>(H5 관련 추가 분석), 제4장 제5절 제5항 본문
  - `pnw_sweep.py`: <표 37>의 최고 계수·①·③ 열, <그림 4>, 계수별 R@5 원자료(단일 도약·다중 도약 혼합·탐색 필수 집합의 R@5 곡선. 원고에는 싣지 않고 이 스크립트의 출력이 원자료) (H5)
  - `h5_tests.py`: H5 단일 도약 대 Vanilla 검정, H5 판정표, 정점 위치 부트스트랩 (2026-10-28 추가): <표 37>(H5 판정, ③의 2.0·5.0 비교, ④ 다중 도약 유지 포함), <표 38>(부트스트랩)
  - `h1_vanilla_tests.py`: <표 21> H1 검정 결과와 추출 범위의 보조 비교의 Vanilla RAG와의 비교 행 (2026-10-31 추가). 판정용 4개 비교는 comp·gazcomp(PMI) × wiki_ko·admin full GPT-Acc(0.05/4). 보고용 compsp·대표 구성 블록은 원고 미수록
  - `explore_compsp.py`: <표 24> H2 검정 결과(compsp 대 comp·noun, GPT-Acc), 통합 결과표(`RESULTS.md`)의 ☆ 행, 부록 B <표 59>, <표 61>
  - `item_level_csv.py`: 문항별 결과의 긴 형식 CSV(한 행 = 집합 × 시스템 × 문항, 질의·정답 문장 없이 문항 ID로 식별). 집계하면 제4장 <표 20>, 통합 결과표(`RESULTS.md`), 문단 가중 계수 스윕의 계수별 R@5(6절)가 되며, 쓴 뒤 통합 결과표 기준값과 자동 대조. 열 설명은 `item_level_data_dictionary.md`
  - `scripts/measure_query_llm.py`(결과 `results/track_02/query_llm_usage/`): <표 32>
  - `supplementary_analysis.py`: 부록 E <표 78>, <표 81>, <표 82>, <표 83>과 제4장 제6절의 판정 지표 교차 확인 수치 (2026-11-22 추가, 7절)
- `analysis/systems.csv`: 논문의 시스템 이름과 결과 폴더, 실행 설정, 사용한 엔티티 사전 파일을 잇는 목록입니다. `wiki_dataset` 열은 wiki_ko 결과 폴더의 접미사(`wiki_ko` 또는 `wiki_ko_v2`)입니다. `main10 = 1`은 가설 검정에 쓴 10개 비교 시스템(응답 생성 조건 동일)입니다.
- `analysis/reference/appendix_b.csv`: 통합 결과표 41개 시스템 행의 기준값입니다(원고 28단계까지 부록 B에 실었던 값이라 파일 이름에 appendix_b가 남아 있습니다). wiki_ko 재실행으로 바뀐 LinearRAG 계열 74칸과 원고의 이중 반올림 6칸을 수정한 값(2026-10-15)이며, `master_table.py`는 이 값과 모두 일치해야 합니다.
- `results/track_02/graph_connectivity.csv`: 제4장 <표 23>의 추출 방식별 그래프 연결성 지표(고유·다리 엔티티 수, 허브 끈 비율, 끈 없는 언급 비율, 고립 문서 비율, 문서당 엔티티 수와 끈 수). `scripts/graph_connectivity.py`의 출력이며, 입력인 색인 캐시는 원문 조각이 들어 있어 공개하지 않으므로 결과를 파일로 제공합니다. wiki_ko는 `wiki_ko_v2` 색인 기준입니다.
- 비용 표의 입력(`analysis/cost_inputs.csv`)에 대한 설명은 다음과 같습니다.
  - 입력 토큰: 실제 요청을 재구성해 센 정확값
  - 출력 토큰: 저장된 추출 결과로 계산한 하한값
  - 처리 시간: 동시 16요청 기준의 잠정치(논문 제3장 제4절)

## 2. 검색 재실행

### wiki_ko

번역본이 저장소에 있으므로 바로 실행할 수 있습니다. LinearRAG 계열 38개 시스템은 `wiki_ko_v2`(아래)로 검색합니다.

```bash
huggingface-cli download BAAI/bge-m3 --local-dir models/bge-m3
python scripts/rerun_wiki_v2.py retrieve        # LinearRAG 계열 38개, 상위 5개 → cache/track_02/rerun_wiki_v2/retrieved/
python scripts/run_system.py --system "HippoRAG2 (31B 그래프)" --dataset wiki_ko   # HippoRAG2·Vanilla RAG
```

**wiki_ko_v2.** wiki_ko 문서는 원래 "번호:본문" 형태입니다. 원 LinearRAG 구현은 이 번호로 앞뒤 문서를 인접 문단 간선(무게 1.0)으로 잇고, 번호가 붙은 채로 문서를 임베딩합니다. 처음 실험한 로더(`wiki_ko`)는 번호를 떼어 이 간선이 생기지 않았기 때문에, 번호를 유지하는 `wiki_ko_v2`로 LinearRAG 계열을 다시 실행했고 논문의 wiki_ko 결과는 이것입니다(2026-10-15). 응답 생성에 넣는 지문은 두 판 모두 번호 없는 본문이므로 바뀌는 것은 검색뿐입니다. `scripts/run_system.py`로 LinearRAG를 wiki_ko에서 돌리면 이전 로더가 쓰이므로 `--legacy-wiki`를 붙여야만 실행됩니다.

### admin (AI-Hub 원천 필요)

행정문서 원문은 AI 허브 데이터 이용정책상 재배포할 수 없어, 이 저장소에는 **문서 ID 목록과 체크섬만** 있습니다. 다음 순서로 같은 코퍼스를 복원합니다.

1. [AI-Hub](https://aihub.or.kr)에서 「행정 문서 대상 기계독해 데이터」(데이터셋 번호 569)를 신청해 내려받습니다. [AI 허브 데이터 이용정책](https://aihub.or.kr/intrcn/guid/usagepolicy.do)상 국외에 소재하는 법인·단체·개인은 수행기관 등 및 한국지능정보사회진흥원과 별도의 합의가 있어야 이용할 수 있습니다.
2. span_extraction 라벨링 데이터 두 파일을 아래 위치에 둡니다. 두 분할은 같은 문단 10,654개를 서로 다른 질의응답과 함께 중복 수록하고 있어, 문서 레코드는 75,917건이지만 고유 문단은 65,263개입니다. 복원 스크립트는 Training → Validation 순으로 읽어 같은 ID는 Validation 레코드를 씁니다(실험과 동일).

   | 경로 | MD5 |
   |:--|:--|
   | `data/admin_ko/raw/1.Training/라벨링데이터/TL_span_extraction.zip` | `74213aa4441d402aa5436686f2ba20cf` |
   | `data/admin_ko/raw/2.Validation/라벨링데이터/VL_span_extraction.zip` | `8824dd82d8a9c29e7c913bb2c592a903` |

3. 원천을 문서 단위로 풀고, 문서 ID 목록으로 코퍼스와 admin single 질의를 복원합니다.

   ```bash
   python -m src.track_02.data.load_raw
   python scripts/build_corpus_from_ids.py     # 체크섬이 모두 "일치"여야 한다
   ```

4. 시스템을 실행합니다.

   ```bash
   python scripts/run_system.py --system "comp +dense0.5 +PRF(문장)" --dataset admin_hard
   ```

검색 지표만 볼 때는 `src.track_02.linearrag.engine`에 `--retrieval-only`를 붙이면 응답 생성 없이 R@5를 계산합니다.

## 3. 전체 재실행

응답 생성, HippoRAG2의 OpenIE, 증류 사전 구축에는 LLM 서버가 필요합니다(`.env`).

| 단계 | 명령 | 비고 |
|:--|:--|:--|
| 응답 생성·판정 | `scripts/run_system.py` 실행 결과에 대해 `python -m src.track_02.common.unify_qa` → `python -m src.track_02.common.rejudge_gpt4o` | 10개 비교 시스템은 공통 프롬프트·출력 한도 2,000토큰으로 응답을 통일. 판정은 gpt-4o |
| wiki_ko LinearRAG 계열 | `python scripts/rerun_wiki_v2.py retrieve` → `qa --urls <31B 서버 주소…>` → `judge` → `assemble` | 생성 조건은 다른 시스템과 같음(◆ 출력 한도 2,000, 나머지 256, temperature 0). 결과는 `results/track_02/{시스템}_wiki_ko_v2/`. `validate`(원 저장소 코드 결과 대조)는 그 결과 파일이 저장소에 없어 건너뜀 |
| HippoRAG2 (31B) | `python scripts/run_system.py --system "HippoRAG2 (31B 그래프)" --dataset admin_full` | OpenIE를 문서당 2회 호출 (admin full 21,108회) |
| HippoRAG2 (4B) | `python -m src.track_02.graphrag.openie_4b --dataset admin_full` 후 run_system | wiki_ko는 `openie_4b_rerun.py`로 다시 추출한 판(`4bv2`) 사용 |
| LLM 증류 사전 | `python -m src.track_02.data.distill_glossary --openie <OpenIE 캐시> --mode nerre --out <사전>` | HippoRAG2의 OpenIE 결과에서 엔티티 표층형만 회수. 검색 코퍼스 전체(정답 문서 포함)의 OpenIE 결과를 쓰며, 질의·정답 정보는 사용하지 않음 |
| 통계(PMI) 사전 | `python -m src.track_02.data.build_glossary` | AI 허브 원천 문서 풀(학습·검증 분할)에서 예비실험 질의(`questions_admin.json`, 240문항)의 정답 문서 326개를 뺀 풀로 구축. 질의·정답 정보는 사용하지 않음(admin single·full·hard 평가 집합의 정답 문서는 빼지 않았으며, 326개와 겹치는 7개만 빠짐) |

### admin full·hard 질의 합성 (참고)

합성 질의는 `data/admin_ko/`에 파일로 들어 있으므로 다시 만들 필요가 없습니다. 만든 절차는 다음과 같습니다.

```bash
python -m src.track_02.data.build_bridge_index     # 연속 명사 결합으로 연결어 후보 색인
python -m src.track_02.data.synthesize_anchored     # 문서쌍 선택(규칙) + 질의 작성(gemma-4-31B-it) + 규칙 검증
python -m src.track_02.data.filter_adversarial --distractors 10000 --topk 5   # 밀집 검색이 정답 문서를 못 찾는 질의만 → hard
```

- 연결어 후보는 실험 조건 comp와 같은 규칙(연속 명사 결합)으로 뽑았습니다. 이 점이 결과에 주는 영향은 `scripts/bridge_strata.py`로 확인할 수 있습니다(논문 제4장 추가 분석).
- 방해 문서는 원천 풀에서 무작위로 뽑았습니다(시드 42).

## 4. 탐색적 추가 실험: compsp·gazcompsp·compsp + 검색 조정

논문의 가설 검정을 마친 뒤 결과를 보고 설계한 **탐색적 실험**입니다(2026-10-17~18). 원고에서는 제4장 H2·H3 (나)·H5와 부록 B에 **탐색적 결과로 보고**합니다(사전 등록된 확증 검정이 아님). 통합 결과표의 41개 시스템과 분리해 `analysis/systems_explore.csv`에 따로 두었고, 논문 표 재생성(`master_table.py`)에는 들어가지 않습니다.

**동기.** comp는 연속 명사를 띄어쓰기와 상관없이 묶습니다. 행정문서의 붙여 쓴 복합명사("농업재해보험심의회")에는 유리하지만, 위키의 띄어 쓴 이름("미망인 마로지아")을 "미망인마로지아"로 붙여 다른 문서의 "마로지아"와 끊어 버립니다. 그래서 wiki_ko에서 comp가 noun보다 크게 낮았습니다.

**추출 규칙.**

| 이름 | 규칙 | 예 |
|:--|:--|:--|
| compsp | comp 엔티티 + 공백으로 나뉜 어절 조각 | "미망인 마로지아" → 미망인마로지아, 미망인, 마로지아 / "농업재해보험심의회" → 그대로 하나 |
| gazcompsp | gazcomp(사전 최장 일치 우선) + 사전에 안 잡힌 명사에 compsp 규칙 | 사전은 논문의 PMI·4B 증류·31B 증류 사전 |
| compsp + 조정 | compsp에 comp와 같은 검색 조정 6종(dense-seed 0.5/1.0 × PRF 없음/문서/문장, β = 0.6) | — |

**조건.** `engine.py`는 바꾸지 않고 추출기만 바꿔 끼웠습니다. 같은 경로로 comp와 gazcomp(PMI)를 다시 돌려 저장된 결과와 상위 5개가 103/103, 102/103 일치함을 확인했습니다(다른 1문항도 R@5는 같음). 검색 설정은 논문 기본값이고, 응답 생성과 판정은 10개 비교 시스템(◆)과 같습니다(gemma-4-31B-it, QA_SYS, 출력 한도 2,000, gpt-4o). compsp + 조정 6종의 출력 한도는 짝이 되는 comp + 조정 행과 같게 했습니다(dense0.5 + PRF(문장)만 2,000, 나머지 256). 그래서 이 5개 행의 GPT-Acc는 같은 조정의 comp와만 비교하고, compsp 기본과는 R@5로 비교합니다. 조정 실행 전에 같은 경로로 comp + dense1.0 + PRF(문서)를 다시 돌려 admin_hard 상위 5개가 103/103 일치함을 확인했습니다.

**결과 재생성.**

```bash
cd analysis
python explore_compsp.py      # GPT-Acc·Contain·R@5 표, 정확 McNemar 짝 비교, 검색 조정 6종 비교, 연결성 지표
```

**요약 (GPT-Acc).**

| 시스템 | wiki_ko | admin single | admin full | admin hard |
|:--|--:|--:|--:|--:|
| compsp | 0.785 | 0.923 | 0.710 | 0.427 |
| gazcompsp(PMI) | 0.784 | 0.910 | 0.706 | 0.437 |
| compsp + dense0.5 + PRF(문장) | 0.786 | 0.937 | 0.720 | 0.417 |
| comp + dense0.5 + PRF(문장) | 0.625 | 0.907 | 0.710 | 0.427 |
| comp | 0.632 | 0.877 | 0.674 | 0.369 |
| noun | 0.796 | 0.873 | 0.602 | 0.330 |
| HippoRAG2 (31B 그래프) | 0.793 | 0.933 | 0.652 | 0.233 |

- compsp는 wiki_ko에서 comp보다 15.3%p 높고(p = 1.2×10⁻²⁹) noun·HippoRAG2와는 유의한 차이가 확인되지 않았습니다. admin에서는 comp보다 3.6~5.8%p 높습니다(single만 유의).
- 공백 조각의 효과는 사전이 약할수록 큽니다. 같은 사전의 gazcomp 대비 wiki_ko에서는 세 사전 모두 유의하게 높지만, admin hard에서는 PMI +4.9%p, 4B·31B 증류 −3.9%p입니다(모두 유의하지 않음).
- gazcompsp에서는 통계 사전과 증류 사전의 차이가 wiki_ko에서도 유의하지 않습니다(−0.8%p).
- 검색 조정 6종 모두에서 compsp는 같은 조정의 comp보다 wiki_ko GPT-Acc가 16~18%p 높습니다(모두 p < 10⁻³⁰). admin에서는 single이 조금 높고(dense0.5 + PRF(문장)만 +3.0%p로 유의) full·hard는 차이가 유의하지 않습니다.
- 조정은 compsp의 단일 도약 R@5만 올립니다(기본 대비 +3.3~4.3%p, 모두 유의). hard R@5는 모두 내려가고, dense1.0 계열에서 크게 내려갑니다(−7.8~−8.7%p).
- compsp + dense0.5 + PRF(문장)은 compsp 기본과 네 집합 모두 차이가 유의하지 않으며(−1.0~+1.3%p), admin full GPT-Acc 0.720은 전체 시스템 중 가장 높습니다.

**다시 실행하기** (`scripts/explore_compsp/`)

| 순서 | 명령 | 하는 일 |
|:--|:--|:--|
| 1 | `python scripts/explore_compsp/conn_pieces.py wiki_ko_v2 admin_full` | comp 대 compsp 연결성 지표 (CPU, Kiwi만) |
| 2 | `python scripts/explore_compsp/run_compsp.py` | 검증(comp 재실행) 후 compsp admin 3개 집합 색인·검색 |
| 3 | `python scripts/explore_compsp/run_compsp_wiki.py` | compsp wiki_ko_v2 색인·검색 |
| 4 | `python scripts/explore_compsp/run_compsp_stack_all.py` | 검증(comp + 조정 재실행) 후 compsp + 검색 조정 6종 × 4개 집합 검색 (`run_compsp_stack.py`는 첫 1종만 하던 이전 판) |
| 5 | `python scripts/explore_compsp/run_gazcompsp.py` | 검증(gazcomp 재실행) 후 gazcompsp 사전 3종 × 4개 집합 색인·검색 |
| 6 | `LLM_URLS=<31B 서버 주소들> SYSN=<compsp\|gazcompsp\|gazcompsp_llm4b\|gazcompsp_llm> [STACK=<pnw0.5-prf0.6sent 등> MAXTOK=<2000\|256>] python scripts/explore_compsp/compsp_eval.py qa <집합...>` | 응답 생성 (조정 행은 STACK·MAXTOK 지정) |
| 7 | `SYSN=… python scripts/explore_compsp/compsp_eval.py judge <집합...>` → `report <집합...>` | gpt-4o 판정, 결과 폴더 작성 |

2~5는 bge-m3 임베딩이 필요합니다(GPU 권장). 색인은 기존 comp·gazcomp 캐시의 문장 임베딩을 재사용하므로 그 캐시가 먼저 있어야 합니다(수준 ② 검색 재실행으로 생성). 6은 기존 결과와 질문·상위 5개가 같은 문항의 답을 재사용하므로, 공개 저장소에서 처음부터 돌리면 모든 답을 새로 생성합니다.

**주의.** 논문 가설 검정 이후 결과를 보고 설계한 실험이라 사전에 정한 검정이 아니며, 비교 수가 많아 다중 비교 보정을 하지 않았습니다. 논문에 인용할 때는 탐색적 결과로 표기해야 합니다.

## 5. 가설 재정리용 추가 검정·측정 (2026-10-18)

논문 가설을 H1~H5로 다시 정리하면서 추가한 짝 검정과 비용 실측입니다. 원고 제4장(H3 (나)·H4·H5 보조·H5 관련 추가 분석)과 부록 B 8절에 탐색적 결과로 들어갑니다. 새 응답 생성이나 판정 없이 기존 결과만 씁니다(측정 제외).

```bash
cd analysis
python hypothesis_revision_tests.py    # compsp·noun 대 증류 사전, 증류 사전 대 HippoRAG2, 검색 조정 대 조정 없음(H5 관련 추가 분석), comp+조정 대 HippoRAG2(H5 보조, 관계 그래프 대비)
```

- 정확 McNemar(양측)와 95% 신뢰구간(짝지은 비율 차이의 정규 근사)을 냅니다. GPT-Acc는 두 조건 모두 출력 한도 2,000일 때만 내고, 256토큰 행이 끼면 "비교 불가"로 표시합니다.
- compsp가 들어간 비교는 4절의 탐색적 실험 결과를 쓰므로 확증 검정이 아닙니다.

**질의 1건당 생성형 LLM 사용량** (`scripts/measure_query_llm.py`, 결과 `results/track_02/query_llm_usage/`). admin_full 표본 50문항, 31B 서버 한 대에 동시 1건으로 측정했습니다.

| 단계 | 질의당 호출 | 입력 토큰(평균) | 출력 토큰(평균) | 시간(평균, 초) |
|:--|--:|--:|--:|--:|
| HippoRAG2 필터: 원본 프롬프트(지시문 + 예시 10개), 현재 결과표의 값을 낸 방식. 2026-12-06 측정, `filter_orig_summary.json` | 1 | 3,066~3,068 | 55~56 | 2.5~2.6 |
| HippoRAG2 필터: 이전 구현의 자작 프롬프트(2026-10-18 측정, `summary.json`) | 1 | 232 | 35 | 1.6 |
| 응답 생성(방식별 범위) | 1 | 2,023~2,119 | 196~241 | 9.2~11.2 |
| LinearRAG 검색(PRF 포함) | 0 | — | — | — |

다시 측정하려면 OpenAI 호환 vLLM 서버(`gemma-4-31B-it`)가 필요합니다(`.env`의 `GEMMA_URL`·`GEMMA_MODEL`·`GEMMA_COOKIE`).

## 6. H5: dense 가중치(pnw) 스윕 (2026-10-18~19, admin R@5)

원고 제4장 제5절 1항(<표 37>, <그림 4>)의 근거이며, 계수별 R@5 원자료는 원고에 싣지 않고 이 저장소에 둡니다(아래 `pnw_sweep.py`가 계열마다 계수 11단계의 single·full·hard R@5 표를 냅니다. 원고 28단계까지는 부록 F에 실었습니다). 2026-10-28 가설 재정의로 **H5의 주 근거**가 되었습니다(5절의 검색 조정 대 HippoRAG2 검정은 H5 보조). LinearRAG의 PPR 시작 벡터에서 문서 쪽 점수에 곱하는 가중치 `passage_node_weight`(pnw)를 0~5.0의 11개 값으로 바꿔 가며 R@5를 쟀습니다. 대상은 추출 방식 6종(comp, noun, gazcomp(PMI), 4B·31B 증류 사전, compsp)이고, PRF(문장)를 켠 스윕은 comp·4B 증류 사전만 했습니다. 검색만 하므로 LLM 호출은 없습니다. 확인용으로 comp·4B의 몇 개 점에서만 ◆ 조건 GPT-Acc를 냈습니다.

```bash
cd analysis
python pnw_sweep.py    # R@5 곡선, 추출 방식별 full 최고 pnw, 정확 McNemar(최고점 대비·0.05 대비), 확인용 GPT-Acc
python h5_tests.py     # H5: pnw별 single R@5 대 Vanilla, 확인용 GPT-Acc 대 Vanilla ◆, H5 판정표, ④ full 최고점 대 0.05(full·hard, 2026-11-01 추가), full 최고 pnw 부트스트랩 분포
```

`h5_tests.py`(2026-10-28)는 새 검색·응답 생성 없이 위 스윕 결과와 Vanilla RAG 문항별 결과만 씁니다.

- 대상: 8개 계열(위 6종 + PRF(문장)을 켠 comp·4B 증류 사전) × pnw 11개
- 판정용 점: 계열별 full R@5 최고 pnw(같은 값이면 가장 작은 pnw). 이 점을 결과를 보고 골랐으므로 검정은 탐색적이며, 다중 비교 보정은 하지 않았습니다.
- 판정표 열: ① 최고점 single 대 0.05, ② 최고점 single 대 Vanilla RAG(차이·95% CI·p), ③-1 full 2.0·5.0 대 full 최고점, ③-2 hard 정점(같은 규칙)과 hard 2.0·5.0 대 hard 정점
- 정점 위치의 불확실성: admin_full 문항 단위 부트스트랩 2,000회(시드 20261028)에서 각 pnw가 full 최고점이 된 비율. 판정에는 쓰지 않습니다.

다시 실행하기:

| 명령 | 하는 일 |
|:--|:--|
| `python scripts/pnw_sweep/pnw_sweep.py <추출> <집합> [--prf]` | 한 추출 방식·집합의 pnw 11개 스윕(문항별 상위 5개 저장). `engine.py`는 바꾸지 않고, 질문당 시드·활성화·엔티티 보너스를 한 번 계산한 뒤 PPR만 pnw별로 반복 |
| `python scripts/pnw_sweep/validate.py` | 같은 설정의 저장 결과와 문항 단위 대조 |

- 스윕 결과: `results/track_02/pnw_sweep/{추출}[_prf]_{집합}.json`
- 확인용 GPT-Acc 결과: `results/track_02/linearrag-new-{comp,gazcomp_llm4b}-sweep-pnw*_admin_*/`
- **2026-10-19 수정:** 통합 결과표의 `gazcomp(4B·31B 증류 NER+RE) +dense0.5/+dense1.0` 4개 행은 처음 실행 때 admin full·hard의 질문 엔티티를 single용 증류 사전으로 뽑았습니다(문서 쪽 색인은 올바름). 이 스윕 검증에서 발견해 올바른 사전으로 검색·응답(256토큰)·판정을 다시 냈고, 해당 결과 폴더와 `analysis/reference/appendix_b.csv`(24칸)를 고친 값으로 바꿨습니다.

## 7. 심사 의견 반영: 보완 분석과 원고의 판정 표기 (2026-11-21~22)

원고 28~30단계(2026-11-21)에서 심사 의견을 반영하며 추가한 계산과, 원고가 결과를 적는 방식의 변화입니다. 새 실험이나 모델 호출, 판정 호출은 없고 저장소의 문항별 결과와 공개된 질의 파일만 씁니다.

```bash
cd analysis
python supplementary_analysis.py
```

| 출력 | 원고 | 내용 |
|:--|:--|:--|
| 0. 검산 | 제4장 본문 | 원고 수치 4건을 같은 함수로 다시 계산해 일치를 확인 |
| 1. 판정 비교의 지표별 검정 | 부록 E <표 81>, 제4장 제6절 | 가설 판정에 쓴 34개 비교(비교쌍 × 집합)를 GPT-Acc, Contain, R@5(admin만)로 각각 검정. GPT-Acc와 Contain의 유의성 판정은 34개 모두 같고, 차이의 방향이 다른 3개는 두 지표 모두에서 유의하지 않음 |
| 2. GPT-Acc와 Contain의 문항 단위 일치 | 부록 E <표 82> | 10개 비교 시스템의 응답 16,820건의 2×2 건수, 일치율 0.872, Cohen의 카파 0.723. wiki_ko의 예·아니오 정답 110문항을 빼면 0.891, 0.762 |
| 3. 적대적 필터 통과 문항과 제거 문항 | 부록 E <표 78> | admin full 279문항을 필터 통과 103문항과 제거 176문항으로 나눈 질의 특성과 시스템별 GPT-Acc·R@5. 검정하지 않은 서술적 대조 |
| 4. 집합별 최고 정답률과의 격차 | 부록 E <표 83> | 세 다중 도약 집합에서 10개 비교 시스템의 최고 정답률과 벌어진 격차. 검정하지 않은 서술적 관찰 |

- **분석의 성격.** 원고는 확증적 가설 검증에 해당하는 비교가 없다고 밝히고, 비교를 두 가지로 나누어 표기합니다. 사전 지정 비교는 결과를 보기 전에 대표 조건을 정해 둔 H3 (가)의 대표 조건 비교이고, 그 밖의 비교(H1, H2, H3 (나), H4, H5)는 결과를 본 뒤 정한 탐색적 비교입니다(원고 제3장 제5절 <표 19>).
- **판정 표기.** 검정 결과는 우위 확인, 차이 미확인, 열세 확인으로 적습니다. 유의한 차이가 없다는 결과를 동등이나 비열등으로 해석하지 않으며, 95% 신뢰구간의 하한은 자료가 배제하지 못한 열세의 최대 크기로 읽습니다. 차이가 없음을 예측한 가설은 "지지"가 아니라 "기각되지 않음"으로 판정합니다. 이 저장소의 스크립트는 차이·신뢰구간·p만 내고, 판정은 원고가 합니다.
- **비용의 범위.** `cost.py`와 `scripts/measure_query_llm.py`가 다루는 비용은 생성형 LLM 비용(호출 수, 토큰, GPU-시간)이며 조직의 총운영비용이 아닙니다(원고 부록 E <표 79>). 증류 사전의 문서 추가 비용 0은 사전을 갱신하지 않고 재사용한다는 가정에서의 값입니다.
- **문항 대응.** `questions_anchored.json`(admin full)과 `questions_admin_hard.json`(admin hard)에는 서로를 가리키는 ID가 없어, 문항 ID를 뺀 나머지 필드가 모두 같은 문항을 짝지었습니다. 103문항이 모두 하나씩 대응합니다.

### 원고 판과 표 번호

원고 29·30단계(2026-11-21)에서 분량을 줄이며 표와 부록을 다시 매겼습니다. 이 저장소의 표 번호는 모두 30단계 번호(<표 1>~<표 83>, 부록 A~E)입니다. 이전 판의 원고나 이 저장소의 이전 커밋과 견줄 때는 다음을 참고하세요.

| 28단계까지의 원고 | 30단계 원고 | 이 저장소 |
|:--|:--|:--|
| 부록 B 통합 결과표 (전체 시스템의 성능) | 싣지 않음. 제4장 제1절이 저장소를 가리킴 | `RESULTS.md` (`analysis/integrated_table.py`) |
| 부록 F 문단 가중 계수 스윕의 계수별 R@5 표 3개 | 싣지 않음. 제3장 제3절이 저장소를 가리킴 | `python analysis/pnw_sweep.py`의 계열별 표, `results/track_02/pnw_sweep/` |
| 부록 E의 구현 파일 해시 표, 데이터 체크섬 표 | 싣지 않음. 부록 D 5절이 저장소를 가리킴 | 아래 "구현 파일 해시와 데이터 체크섬", `data/admin_ko/CHECKSUMS.json` |
| 부록 C 보조 실험, 부록 D 예비실험 상세, 부록 E 비용 원자료와 재현 정보 | 부록 B, 부록 C, 부록 D | — |
| (없음) | 부록 E 보완 분석 | `analysis/supplementary_analysis.py` |
| 제4장 제5절의 검색 조정 보조 결과 표 3개 | 부록 B 10절 <표 63>~<표 65> | `analysis/hypothesis_tests.py`, `analysis/hypothesis_revision_tests.py` |

## 8. HippoRAG2 질의 단계를 원 저장소 방식에 맞춰 다시 냄 (2026-12-05~07)

통합 결과표(`RESULTS.md`)의 HippoRAG2 두 행은 2026-12-07부터 이 절의 방식으로 다시 낸 값입니다. 그래프와 OpenIE 추출 결과는 그대로이고 질의 단계만 바뀌었습니다.

**경위.** HippoRAG2 재구현의 질의 단계를 원 저장소(OSU-NLP-Group/HippoRAG `src/hipporag/`, 커밋 `d437bfb`, 2025-09-04, 구현할 때 받은 사본의 `main` 끝)와 대조해 보니 세 곳이 달랐습니다.

| 항목 | 원 저장소(`d437bfb`) | 이전 구현(`--stage qa`) | 지금 쓰는 방식(`--stage retrieve-orig`) |
|:--|:--|:--|:--|
| 사실 필터 프롬프트 | DSPy 지시문과 예시 10개(영어) | 예시 없는 한국어 지시문 | 원 저장소의 지시문과 예시 10개를 영어 원문 그대로(`hipporag2_filter_prompt.json`) |
| PPR 출발 엔티티 가중치 | 사실 점수(min-max 정규화)를 엔티티가 나오는 문서 수로 나누고 여러 사실에 나오면 평균, 상위 5개 엔티티만 | 질의–사실 코사인 값을 그대로 더함, 개수 제한 없음 | 원 저장소와 같음 |
| 사실 간선의 무게 | (주어, 목적어)와 (목적어, 주어)를 모두 등록해 문서–엔티티 간선의 2배 | 1배 | 2배 |

**값의 변화**(이전 구현 → 지금, 정답률은 gpt-4o 판정).

| 시스템 | wiki_ko 정답률 | admin single 정답률 / R@5 | admin full 정답률 / R@5 | admin hard 정답률 / R@5 |
|:--|:--|:--|:--|:--|
| HippoRAG2 (31B 그래프) | 0.793 → 0.800 | 0.933 → 0.940 / 0.927 → 0.933 | 0.652 → 0.667 / 0.545 → 0.584 | 0.233 → 0.252 / 0.194 → 0.214 |
| HippoRAG2 (4B 그래프) | 0.750 → 0.784 | 0.917 → 0.937 / 0.923 → 0.937 | 0.649 → 0.659 / 0.509 → 0.556 | 0.262 → 0.272 / 0.175 → 0.214 |

- 새 결과 폴더는 `results/track_02/graphrag-org-fix_*`, `graphrag-4b-fix_admin_*`, `graphrag-4bv2-fix_wiki_ko`이고 `analysis/systems.csv`가 이 폴더를 가리킵니다. 이전 구현의 폴더(`graphrag-org_*`, `graphrag-4b_admin_*`, `graphrag-4bv2_wiki_ko`)도 그대로 두었습니다. `analysis/reference/appendix_b.csv`의 두 행 22칸도 새 값으로 바꿨습니다(`master_table.py` 불일치 0칸).
- 가설 검정 표(`hypothesis_tests.py`, `hypothesis_revision_tests.py`, `explore_compsp.py`, `supplementary_analysis.py`, `cost.py`)의 HippoRAG2 대비 행은 새 값으로 계산됩니다. 원고의 해당 표는 이 값으로 바꾸는 중이므로, 그 전 원고의 수치와는 다를 수 있습니다.
- 필터 프롬프트가 길어져 질의 1건당 필터 입력 토큰이 약 232개에서 약 3,067개로 늘었습니다(5절의 표, `results/track_02/query_llm_usage/filter_orig_summary.json`).

**실행 순서**(색인 캐시가 있어야 합니다).

```bash
python -m src.track_02.graphrag.hipporag2 --dataset admin_full --stage retrieve-orig --workers 8      # 검색만. 31B 그래프. --variant 4b / 4bv2 로 4B 그래프
python -m src.track_02.common.p1_gen_answers --groups D E    # 검색 결과에 공통 조건(QA_SYS, 출력 한도 2,000, 온도 0)으로 응답 생성. D = admin, E = wiki_ko
python -m src.track_02.common.p1_judge --names graphrag-org-fix graphrag-4b-fix --sets 'admin_*'      # gpt-4o-2024-08-06 판정. 같은 (질문, 정답, 답)의 기존 판정은 다시 쓰지 않고 가져다 씀
python -m src.track_02.common.p1_judge --names graphrag-org-fix graphrag-4bv2-fix --sets 'wiki_ko*'   # wiki_ko
```

- `p1_gen_answers.py`와 `p1_judge.py`는 실험 때 쓴 그대로이며, 공개하지 않은 2026-12 탐색 실험의 입력 경로도 들어 있습니다(입력이 없는 묶음은 건너뜁니다). 응답과 검색 결과를 결과 폴더 형식(`predictions.json`, `eval.json`)으로 묶은 일회용 스크립트는 넣지 않았고 결과 폴더를 제공합니다.

**원 저장소와 여전히 다른 점과 그 영향.**

- 원 저장소는 커밋 `2f52a86`(2026-08-23)부터 사실 간선을 한 번만 등록합니다(현재 `main` 끝 `d5c8329`도 같음). 이 저장소의 값은 구현 당시 판인 `d437bfb`의 동작(2배)을 따릅니다.
- 유사어 간선: 원 저장소는 영숫자(A-Za-z0-9)가 3자 이상인 엔티티에서만 유사어 간선을 냅니다(유사도 0.8 이상, 최대 100개). 이 구현은 모든 엔티티에서 상위 5개(0.8 이상)를 냅니다. 한글만으로 된 엔티티에서 유사어 간선이 나가지 않는 원 규칙을 그대로 따르지 않은 것입니다.
- 이 두 가지를 바꿔 admin 세 집합을 다시 재 보았습니다(결과 폴더는 넣지 않았습니다). 조건은 (가) 이 저장소의 값, (나) 유사어 간선은 그대로 두고 사실 간선만 1배, (다) 유사어 간선까지 원 규칙으로 맞춘 `d437bfb` 재현, (라) 유사어 간선까지 원 규칙으로 맞춘 `d5c8329` 재현입니다.

| 그래프 | 집합 | (가) 정답률 / R@5 | (나) | (다) | (라) |
|:--|:--|:--|:--|:--|:--|
| 31B | full | 0.667 / 0.584 | 0.685 / 0.599 | 0.652 / 0.566 | 0.659 / 0.566 |
| 31B | hard | 0.252 / 0.214 | 0.291 / 0.262 | 0.214 / 0.184 | 0.252 / 0.194 |
| 31B | single | 0.940 / 0.933 | 0.937 / 0.930 | 0.933 / 0.927 | 0.933 / 0.923 |
| 4B | full | 0.659 / 0.556 | 0.677 / 0.570 | 0.656 / 0.548 | 0.659 / 0.548 |
| 4B | hard | 0.272 / 0.214 | 0.311 / 0.272 | 0.291 / 0.204 | 0.291 / 0.233 |
| 4B | single | 0.937 / 0.937 | 0.927 / 0.927 | 0.930 / 0.937 | 0.923 / 0.933 |

- 그래프 행 자체의 정답률은 (가)와 나머지 세 조건 사이에 유의한 차이가 없습니다(정확 McNemar 양측, 18개 비교 모두 p ≥ 0.125).
- LinearRAG와의 짝 검정에서 조건에 따라 유의성이 달라지는 칸이 있습니다. LLM을 쓰지 않는 구성(comp, 통계 사전)이 hard에서 31B 그래프보다 높다는 결과는 (가)·(다)·(라)에서 유의하고(정답률 p = 0.0009~0.029) (나)에서만 유의하지 않습니다(p = 0.099~0.17). 4B 그래프에 대해서는 hard 정답률 차이가 (가)의 통계 사전에서만 유의합니다(p = 0.043). 증류 사전과 compsp가 hard에서 두 그래프보다 높다는 결과는 네 조건 모두에서 유의합니다(정답률 p ≤ 0.043).

## 공개하지 않은 것

| 항목 | 이유 | 대신 제공하는 것 |
|:--|:--|:--|
| AI-Hub 원문, 원문이 든 검색 코퍼스 | AI 허브 데이터 이용정책: 원본·단순 전처리본 재배포 금지 | 코퍼스별 문서 ID 목록 + 체크섬, 복원 스크립트 |
| admin single 질의·정답 텍스트와 모델 출력 | AI-Hub 원본 질의응답의 부분집합. 맞힌 모델 출력은 원본 정답과 같은 문자열이라, 문항 ID 목록과 합치면 원본 정답이 복원됨 | (문항 ID, 문서 ID, 원본 QA 순번) 목록. 결과 파일의 정오 판정(`gpt4o`, `contain`)과 검색 결과는 그대로. 출력 12,300건은 `prediction: null`, `prediction_withheld: true` |
| admin full·hard·hard2k 결과 중 추론 과정이 든 긴 모델 출력 (1,958건) | 출력 한도에 걸려 최종 답 없이 추론 과정만 남은 출력으로, 원문 인용이 들어 있을 수 있음. 기준: 200자 초과 또는 "Thought" 포함 | 정오 판정은 그대로. 해당 항목은 `prediction: null`, `prediction_withheld: true`. full·hard·hard2k의 나머지 단답 14,219건과 wiki_ko 출력 41,000건은 공개 |
| 색인 캐시(OpenIE 결과, 임베딩) | 원문 조각 포함, 용량 | 재실행으로 생성 |

## 알려진 제약

- **admin single의 선별 스크립트가 없습니다.** 300문항의 목록(`questions_admin_single_ids.json`)으로 정확히 복원할 수는 있지만, 고른 규칙은 코드로 남아 있지 않습니다. 데이터로 확인되는 사실은 다음과 같습니다. 300문항 모두 Validation 분할의 원본 질의응답이며, 문서당 1문항입니다. 카테고리 구성은 Validation 분할의 구성 비율을 따릅니다. 방해 문서 10,000개는 정답 문서를 뺀 원천 풀에서 뽑았습니다.
- **증류 사전 구축 스크립트(`distill_glossary.py`)는 복원본입니다.** 원 스크립트가 남아 있지 않아 산출물을 대조해 규칙을 복원했습니다. wiki_ko 4B 사전은 (낱말, 빈도) 집합까지 같게 재현됩니다.
- **실행 시 어떤 사전을 썼는지는 기록되지 않았습니다.** `systems.csv`의 사전 파일은 색인 캐시를 각 후보 사전으로 다시 추출해 정확히 일치하는 것을 찾아 정했습니다. compdict(admin)만은 표본 문서에서 `glossary.json`과 거의 같은 `glossary_clean.json`이 구별되지 않아, 다른 PMI 조건과 같은 `glossary.json`으로 두었습니다.
- **HippoRAG2는 공식 패키지가 아니라 원논문을 따라 재구현했습니다**(`src/track_02/graphrag/hipporag2.py`, `src/track_01/graph_rag/hipporag2_korean.py`). OpenIE 프롬프트와 질의응답 프롬프트는 원 저장소(OSU-NLP-Group/HippoRAG, MIT)의 템플릿을 한국어로 번역한 것입니다(`THIRD_PARTY_NOTICES.md`). 질의 단계(사실 필터 프롬프트, PPR 출발 엔티티 가중치, 사실 간선 무게)는 2026-12-07부터 원 저장소 커밋 `d437bfb`의 동작에 맞춘 `--stage retrieve-orig`의 결과를 씁니다. 원 저장소와 여전히 다른 점(유사어 간선을 내는 규칙, 원 저장소가 2026-08-23에 바꾼 사실 간선 등록 방식)과 그 영향은 8절에 적었습니다.
- **LinearRAG도 원 저장소 코드가 아니라 원 저장소(DEEP-PolyU/LinearRAG) 구현을 따라 재구현했습니다**(`src/track_02/linearrag/engine.py`).
  - 라이선스: LinearRAG 원 저장소(DEEP-PolyU/LinearRAG, 커밋 5da5262, 2026-06-11 취득, GPL-3.0)의 코드를 참고해 계산식과 기본값을 맞추었으나, 원 코드를 복사하지 않고 새로 작성했습니다. 원 저장소 코드는 이 저장소에 포함되어 있지 않습니다.
  - 같은 점: 씨앗 엔티티 선택, 문장 단위 활성화 전파, 문서 점수(정규화 유사도 × passage_ratio + log(1 + 엔티티 보너스)), 문서–엔티티 끈 무게(등장 횟수 비율), 개인화 페이지랭크(prpack)의 계산식이 원 저장소와 같습니다. 설정값 7개(top-5, 반복 3, 문장 1, passage_ratio 1.5, passage_node_weight 0.05, damping 0.5, 임계값 0.5)는 원 저장소 `config.py`의 기본값입니다. 원 저장소의 2wiki 실행 스크립트는 임계값 0.4·passage_ratio 0.05를 쓰는데, 이 연구는 두 코퍼스 모두 기본값을 썼습니다.
  - 입력 처리: 처음 실험한 wiki_ko 로더는 문서 앞의 번호를 떼어 원 구현의 인접 문단 간선이 생기지 않았습니다. 이를 바로잡은 `wiki_ko_v2`로 LinearRAG 계열을 다시 실행했고, 논문과 이 저장소의 wiki_ko 결과는 모두 `wiki_ko_v2` 결과입니다(위 "wiki_ko_v2"). admin 문서는 번호로 시작하지 않아 원 저장소에서도 이 간선이 생기지 않으므로 영향이 없습니다.
  - 남은 차이: 원 저장소는 엔티티 등장 횟수를 셀 때 소문자로 바꿔 셉니다(한국어에는 영향이 거의 없음). 2wiki 전용 실행값(임계값 0.4·passage_ratio 0.05)은 쓰지 않았습니다.
  - 대조: 원 저장소 코드로 낸 wiki_ko 검색 결과(같은 bge-m3·고유명사 추출·2wiki 실행값)와 상위 5개 문서를 1,000문항에서 비교했습니다. `wiki_ko_v2`에서 849문항이 순서까지 같았고 평균 겹침은 96.8%입니다. 번호를 뗀 이전 로더에서는 64문항(평균 겹침 70%)이었습니다. 계산식은 원 저장소와 같고, 차이는 입력 처리에서 왔다는 뜻입니다.
- **gpt-4o 판정자는 모델 별칭으로 호출했습니다.** 응답 모델을 확인한 것은 2026-09-14~15 판정분(`gpt-4o-2024-08-06`)뿐입니다. 판정은 문항별로 비어 있는 것만 채우고 같은 (질의, 정답, 응답)의 판정은 다시 쓰므로, 10개 비교 시스템의 최종 판정에는 2026-06-18 무렵(최초 판정), 08-15, 09-14~15, 10-14(wiki_ko 재실행, 512건)의 판정이 섞여 있습니다.

## 구현 파일 해시와 데이터 체크섬

원고 부록 D 5절이 가리키는 구현 파일의 해시와 데이터 체크섬입니다. 원고 28단계까지는 원고의 부록에 표로 실었고, 29단계(2026-11-21)부터는 원고에 싣지 않아 이 절이 원본입니다.

### 주요 구현 파일과 모델 가중치의 해시

해시는 SHA-256 앞 12자리입니다. "원고에 실었던 해시"는 공개본의 해시입니다. 실험 당시 작업본과 해시가 다른 두 파일은 "차이" 열에 이전 값과 바뀐 이유를 적었습니다.

| 파일 | 공개본 경로 | 원고에 실었던 해시 | 공개본 해시 | 차이 |
|:--|:--|:--|:--|:--|
| `hipporag2_korean.py` | `src/track_01/graph_rag/hipporag2_korean.py` | `9d2fd188b65e` | `9d2fd188b65e` | 같음 |
| `graphrag/hipporag2.py` | `src/track_02/graphrag/hipporag2.py` | `efdb985ef65e` | `fa2971550cfc` | 다름(2026-12-07). 원본 방식 검색 단계 `--stage retrieve-orig`(함수 `orig_filter_template`, `orig_filter_kept`, `run_retrieve_orig`)와 2026-12 탐색 실험용 `--variant` 선택지를 더해 해시가 바뀌었다. 이전 구현의 검색·응답 함수(`run_retrieval_qa`, `--stage qa`)는 그대로이다. 함께 쓰는 프롬프트 파일 `src/track_02/graphrag/hipporag2_filter_prompt.json`의 해시는 `32b0f416e01e`이다. `efdb985ef65e`에 대한 이전 설명: 처음 기록한 해시는 `50f83806b21c`(2026-09-14)이다. 그 뒤 wiki_ko의 4B 재추출판을 돌리려고 실행 옵션 `--variant 4bv2`를 추가했다. 바뀐 곳은 캐시·결과 경로, 결과 폴더 이름 표기, 옵션 선택지, OpenIE 단계 실행 조건 4곳뿐이다. 이 4곳을 되돌리면 `50f83806b21c`가 그대로 나온다. 검색 함수(`run_retrieval_qa`)는 바뀌지 않았으므로 31B·4B 그래프 결과는 변경 전 코드와 같다. 공개본은 실험 작업본과 같은 파일이다 |
| `linearrag/engine.py` | `src/track_02/linearrag/engine.py` | `74c3c47ee54f` | `74c3c47ee54f` | 같음 |
| `vanillarag/run.py` | `src/track_02/vanillarag/run.py` | `351787976145` | `351787976145` | 같음 |
| `openie_4b.py` | `src/track_02/graphrag/openie_4b.py` | `abf34607b72a` | `abf34607b72a` | 같음. 실험 작업본의 해시는 `f841466e0c45`이다. 공개 정제로 내부 서버 주소를 환경변수 `OPENIE_4B_URL`로 바꾸고 `import os`를 추가했다. 그 밖에는 같다 |
| `rejudge_gpt4o.py` | `src/track_02/common/rejudge_gpt4o.py` | `43287b60c14c` | `43287b60c14c` | 같음 |
| BAAI/bge-m3 `pytorch_model.bin` (2026-06-08 확보) | (포함하지 않음, Hugging Face에서 내려받음) | `b5e0ce3470ab` | — | — |

위 표에 없는 파일 중 공개 정제로 바뀐 것은 두 개입니다.

| 파일 | 실험 작업본 해시 | 공개본 해시 | 바뀐 것 |
|:--|:--|:--|:--|
| `src/track_02/graphrag/openie_4b_rerun.py` | `e756567b8ec7` | `dcac9e661cda` | 내부 서버 주소를 환경변수 `OPENIE_4B_BASE`로, 서버 실행 옵션에서 호스트 주소 제거, `import os` 추가 |
| `scripts/translate_dataset.py` | — | `5ad23c372a16` | 원 영어 데이터 다운로드 경로를 `resolve/main`에서 취득 시점 커밋 `resolve/f7971bb84fe205d0c080df5f48b1393d9f580c68`로 고정 |

### 원천 데이터와 실험 데이터의 체크섬

실험에 쓴 파일 자체의 MD5입니다. AI 허브 원천은 MD5 전체, 나머지는 MD5 앞 16자리입니다.

| 구분 | 파일 | 체크섬 |
|:--|:--|:--|
| AI 허브 원천 (MD5) | `1.Training/라벨링데이터/TL_span_extraction.zip` (37,990,651바이트) | `74213aa4441d402aa5436686f2ba20cf` |
| | `2.Validation/라벨링데이터/VL_span_extraction.zip` (7,293,572바이트) | `8824dd82d8a9c29e7c913bb2c592a903` |
| admin 검색 코퍼스 (MD5 앞 16자리) | `chunks_single.json` | `1fcf97b176c84289` |
| | `chunks_full.json` | `651629394422e882` |
| | `chunks_hard.json` | `5a8f14ae71575ace` |
| | `chunks_hard2k.json` | `cf9bece0d9885de1` |
| admin 질의 (MD5 앞 16자리) | `questions_admin_single.json` (single) | `93f63e83408c27ba` |
| | `questions_anchored.json` (full) | `ea11e0cd1d440400` |
| | `questions_admin_hard.json` (hard) | `98d996e4fe9a42e6` |
| | `questions_admin.json` (예비실험 240문항) | `9b07029081081373` |
| wiki_ko 영어 원본 | Hugging Face `Zly0523/linear-rag`의 `2wikimultihop` 서브셋, 커밋 | `f7971bb84fe205d0c080df5f48b1393d9f580c68` |
| wiki_ko (MD5 앞 16자리) | `_source_en/chunks.json` (영어 원본) | `1a34e6b74b2b14d9` |
| | `_source_en/questions.json` (영어 원본) | `2be9a091cd633bf8` |
| | `chunks.json` (한국어 번역) | `ba623291d81319ba` |
| | `questions.json` (한국어 번역) | `fc79bf5e7f3e5b8e` |

- 검색 코퍼스(`chunks_*.json`)와 `questions_admin_single.json`은 AI 허브 데이터 이용정책에 따라 공개하지 않으므로, 위 값은 "2. 검색 재실행"의 절차로 복원한 파일을 확인하는 데 씁니다.
- 복원 스크립트(`scripts/build_corpus_from_ids.py`)는 파일 MD5가 아니라 항목의 열쇠 순서와 공백에 영향을 받지 않는 정규화 MD5(`data/admin_ko/CHECKSUMS.json`)로 일치 여부를 확인합니다. 실제 원천 데이터를 내려받아 복원했을 때 정규화 MD5는 모두 일치했습니다. 복원한 `chunks_hard.json`과 `chunks_hard2k.json`은 항목의 열쇠 순서가 달라 파일 MD5는 위 값과 다릅니다.

## 인용

이 저장소를 사용하면 다음 논문을 인용해 주세요. `CITATION.cff`에도 같은 정보가 있습니다.

> 임도환 (2027). 관계 없는 그래프 RAG의 한국어 엔티티 추출 방식별 비용-효과 분석 — LLM 색인 투자는 어디에서 성능으로 이어지는가. 경희대학교 경영학 석사학위논문.
>
> Lim, D. (2027). *A Cost-Effectiveness Analysis of Entity Extraction Methods for Korean in Relation-Free Graph RAG: Where Does Investment in LLM-Based Indexing Translate into Performance?* Master's thesis, Kyung Hee University.

```bibtex
@mastersthesis{lim2027nongraphrag,
  author = {임도환},
  title  = {관계 없는 그래프 RAG의 한국어 엔티티 추출 방식별 비용-효과 분석 — LLM 색인 투자는 어디에서 성능으로 이어지는가},
  school = {경희대학교},
  type   = {경영학 석사학위논문},
  year   = {2027},
  url    = {https://github.com/LimDoHwan/nongraphrag-ko}
}
```

## 데이터 출처와 라이선스

- **wiki_ko**: 2WikiMultiHopQA(Ho et al., 2020, Apache-2.0)의 1,000문항 서브셋을 LinearRAG 배포본(`Zly0523/linear-rag`, 커밋 `f7971bb8`)에서 받아 한국어로 기계 번역했습니다. `data/2wiki_ko/LICENSE`와 `NOTICE`를 참조하세요.
- **admin**: 이 연구는 과학기술정보통신부의 재원으로 한국지능정보사회진흥원의 지원을 받아 구축된 '행정 문서 대상 기계독해 데이터'를 활용하여 수행된 연구입니다. 본 연구에 활용된 데이터는 AI 허브(aihub.or.kr)에서 다운로드할 수 있습니다.
  This research used datasets from 'The Open AI Dataset Project (AI-Hub, S. Korea)'. All data information can be accessed through 'AI-Hub (www.aihub.or.kr)'.
- **코드**: Apache License 2.0 (`LICENSE`). HippoRAG(MIT)의 OpenIE·질의응답 프롬프트를 번역해 쓴 부분은 원 저작권 고지와 MIT 라이선스 전문을 `THIRD_PARTY_NOTICES.md`에 두었습니다. 데이터의 라이선스는 위 출처별 조건을 따릅니다. 특히 admin 관련 파일(합성 질의, 사전, 결과)을 쓸 때는 AI-Hub 출처 표기가 필요합니다.
