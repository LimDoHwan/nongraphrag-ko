# nongraphRAG-ko

**한국어 관계 추출 생략형 Graph RAG의 비용-효과 분석: 엔티티 추출 방식과 LLM 색인 투자 전략을 중심으로**의 재현 저장소입니다.

관계 추출 없이 엔티티만으로 그래프를 만드는 LinearRAG(Zhuang et al., 2026)를 한국어 코퍼스 네 개(영어 위키 기원 `wiki_ko`, AI-Hub 행정문서 `admin`, AI-Hub 금융·법률 문서 `finlaw_ko`, AI-Hub 민사 판례 `law_ko`)에 적용했습니다. 금융·법률 문서와 판례는 원고 33단계(2026-12-10)에서 더했으며 [9절](#9-금융법률-문서와-판례-2026-12-10-원고-33단계)에 따로 정리했습니다. **행정문서의 다중 도약 집합(admin full·hard)은 원고 39단계(2026-12-12)에서 금융·법률 문서와 같은 방법으로 다시 만든 새 집합(312·87문항)으로 바뀌었습니다**([10절](#10-행정문서-다중-도약을-새-집합으로-바꿈-2026-12-12-원고-39단계)). 이 저장소로 다음 세 가지를 비교·재현할 수 있습니다.

- 엔티티 추출 방식(고유명사·명사 전체·복합명사 결합·통계 사전·LLM 증류 사전)
- LLM 관계 그래프(HippoRAG2)와의 성능·색인 비용
- 검색 조정(dense-seed, PRF)의 효과

**LinearRAG 결과는 2026-12-14에 문서–엔티티 연결 규칙을 보정한 뒤의 값입니다**([11절](#11-linearrag-연결-규칙-보정-2026-12-14-원고-41단계)). 띄어 쓴 복합명사를 붙인 엔티티가 자기 문단과 이어지지 않던 문제를 추출 기록 기준의 연결로 바로잡고, LinearRAG 결과를 모두 다시 냈습니다. 보정 뒤 다시 내지 않은 24개 시스템과 탐색 5행은 뺐고, 원 연결 규칙의 결과는 `results/track_02/linkfix/`와 git 이력(fae4298 까지)에 있습니다.

**wiki_ko와 행정문서의 전체 결과는 [`RESULTS.md`](RESULTS.md)의 통합 결과표**(17개 시스템 + 탐색 6행 × 4개 집합 × GPT-Acc·R@5·Contain. admin full·hard는 새 집합에서 실행한 시스템만)에서 바로 볼 수 있습니다. 금융·법률 문서와 판례의 시스템별 결과는 `python analysis/corpora_tables.py`가 냅니다(9절).

이 안내문의 표 번호·부록 글자·가설 번호는 원고 42단계(2026-12-16) 번호(<표 1>~<표 55>, 부록 A~D, 가설 H1~H4: H2는 compsp + 조각 몫 나눔, H4는 "실질적 차이만큼 낮지 않음", 문단 가중 계수는 부록 A 제4절의 탐색 분석)입니다. 4~10절은 그 절을 쓴 날의 기록이라, 그 안의 표 번호·가설 번호와 LinearRAG 값은 그때의 것(연결 규칙 보정 전)이고, 4~9절의 admin full·hard 값은 옛 집합(279·103문항) 기준입니다(각 절 머리의 표시 참조). 옛 집합의 질의·문항별 결과·스크립트는 현재 트리에서 뺐고 git 이력(커밋 d33fc60 까지)에 있습니다.

## 재현 수준

| 수준 | 무엇을 | 필요한 것 | 방법 |
|:--|:--|:--|:--|
| ① 표 재생성 | 논문의 결과표, 가설 검정(p값·신뢰구간), 비용 표 | Python만 (GPU·LLM·원천 데이터 불필요) | [표 재생성](#1-표-재생성) |
| ② 검색 재실행 | R@5와 검색 결과 | 임베딩 모델(bge-m3), admin·금융·법률 문서·판례는 AI-Hub 원천 | [검색 재실행](#2-검색-재실행), 9절 |
| ③ 전체 재실행 | 응답 생성·판정, HippoRAG2 색인, 증류 사전 | vLLM 서버(gemma-4-31B-it, gemma-4-E4B-it), OpenAI API | [전체 재실행](#3-전체-재실행) |

LLM 생성(질의 합성, 번역, 응답)은 temperature 0이어도 서빙 환경에 따라 달라질 수 있으므로, 합성 질의·번역본·문항별 결과를 파일로 함께 제공합니다. 검색의 재현성은 다음과 같습니다.

- **행정문서 새 집합(admin full·hard)의 값은 모두 질의를 하나씩 차례로 처리한 한 스레드 계산**입니다(작업자 1, 수치 라이브러리 스레드 4, bge-m3 GPU). 같은 설정으로 세 번 돌려 312문항의 상위 5가 모두 같았습니다(comp + 검색 조정). 여러 질의를 동시에 처리한 처음 실행(작업자 4)과는 LinearRAG 일부 시스템에서 문항 0~21개의 상위 5가 달랐고, 원인은 확인하지 못했습니다(10절).
- 같은 한 스레드 계산에서도 igraph의 개인화 페이지랭크는 출력이 1e-16 정도로 달라질 수 있어, 점수가 거의 같은 문단이나 본문이 같은 문단의 순서가 바뀔 수 있습니다(문단 가중 계수 0 같은 칸, 10절).
- 2026-12-14 연결 규칙 보정 뒤의 LinearRAG 값은 모든 코퍼스에서 질의를 하나씩 처리한 한 스레드 계산입니다(11절). Vanilla RAG·HippoRAG2의 wiki_ko, admin single, 금융·법률 문서, 판례 값은 처음 실행의 저장값입니다. 아래 점검은 보정 전의 것입니다: LinearRAG 8개 시스템을 한 스레드로 다시 계산했을 때 64개 시스템·집합 가운데 13개 문항의 상위 5가 바뀌었지만 정답 판정과 R@5는 모두 같았습니다(`results/track_02/seq1_check/`, 10절).
- 관계 그래프의 행은 질의마다 31B 필터를 한 번 부른 결과입니다. 같은 입력으로 다시 부르면 50문항 가운데 1문항꼴로 상위 5가 바뀝니다(10절).

## 저장소 구성

```
RESULTS.md       통합 결과표 (analysis/integrated_table.py가 생성)
THIRD_PARTY_NOTICES.md  제3자 라이선스 고지 (HippoRAG, MIT)
analysis/        표 재생성 스크립트, 시스템 목록(systems.csv), 논문 수록값(reference/),
                 가설 2·4와 RQ3 방식 선택, 연결 규칙 보정 전후 비교(h2_piecewt_tests.py, h4_noninferiority.py, rq3_selection.py,
                 linkfix_before_after.py, 공용 linkfix_common.py) (11절)
                 탐색 실험 목록(systems_explore.csv)·분석(explore_compsp.py),
                 금융·법률 문서와 판례의 표(corpora_*.py, four_corpora.py, law_*.py)와 시스템 목록(systems_corpora.csv) (9절)
docs/literature_details.md  선행연구 상세 정리 (원고 제2장 <표 4>의 문헌별 상세, 원고 33단계까지의 부록 A)
data/
  2wiki_ko/      wiki_ko: 2WikiMultiHopQA 한국어 번역본 (Apache-2.0, LICENSE·NOTICE 참조)
  wiki_ko/       wiki_ko 엔티티 사전
  admin_ko/      admin: 다중 도약 질의(새 집합, 원 질문 문장 제외), 엔티티 사전, 코퍼스 문서 ID 목록, single ID 목록, 체크섬 (원문 없음)
  finlaw_ko/     금융·법률 문서: 문단 ID 목록, 다중 도약 질의(원 질문 문장 제외), 단일 도약 ID 목록, 사전, 체크섬 (원문 없음)
  law_ko/        판례: 판례 ID 목록, 다중 도약 질의, hard ID 목록, 단일 도약 ID 목록, 사전, 사건 부호, 체크섬 (원문 없음)
results/track_02/  시스템×데이터셋별 eval.json, predictions.json (17개 시스템과 탐색 6행 × wiki_ko·admin single,
                 금융·법률 문서 36개, 판례 28개), 계수 11단계 시험(pnw_sweep_*), 색인 사용량(index_usage),
                 카테고리 분포(category_distribution.csv), 그래프 연결성(graph_connectivity.csv, explore_compsp_connectivity.csv)
                 LinearRAG 계열의 wiki_ko 결과는 {시스템}_wiki_ko_v2/ (아래 "wiki_ko_v2" 참조)
  admin2_seq1/   행정문서 다중 도약 새 집합의 문항별 결과(한 스레드 값, 10절)
  p1_retrieval_seq1/, pnw_sweep_admin2_seq1/, pnw_sweep_seq1/  새 집합의 한 스레드 검색 결과와 계수 시험 (10절)
  seq1_check/    다른 코퍼스의 한 스레드 점검 (10절)
  query_llm_usage/  질의 단계 31B 사용량 측정(새 집합, admin2_*) (10절)
  linkfix/       원 연결 규칙의 문항별 결과 CSV, 두 규칙의 그래프 연결성, 조각 몫 나눔 실행 기록 (11절)
scripts/         데이터 구축·복원, 시스템 실행, 보조 분석
  admin2/        행정문서 다중 도약 새 집합의 실행·집계 스크립트 (10절)
  linkfix/       LinearRAG 연결 규칙 보정 코드(link_exact.py)와 다시 낸 실행·답·판정 스크립트 (11절)
  finlaw/ law/   금융·법률 문서와 판례의 실행 스크립트 (9절)
  question_construction/  금융·법률 문서와 판례 다중 도약 질의의 작성 절차와 코드 (참고 자료, 9절)
  corpus_signals/         코퍼스의 문서 통계 (재현 수준 ②, 9절)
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

GPU와 원천 데이터 없이, 저장소에 든 문항별 결과만으로 논문의 표를 다시 만듭니다. 행정문서 다중 도약(admin full·hard)은 모든 스크립트에서 새 집합(312·87문항)을 읽습니다(`analysis/common.py`).

```bash
cd analysis
python integrated_table.py     # 통합 결과표 RESULTS.md: 17개 시스템 + 탐색 실험 6개 행 (원고 제4장 제1절이 가리키는 표)
python master_table.py        # 통합 결과표의 17개 시스템 행 × 4개 집합, 기준값(reference/appendix_b.csv)과 자동 대조
python h1_vanilla_tests.py    # 제4장 <표 20> H1 검정과 추출 범위의 보조 비교(Vanilla RAG와의 비교 행), <표 29>의 wiki_ko·admin full 열
python hypothesis_tests.py    # <표 20> noun 대 nnp, 복합명사 결합과 통계 사전의 효과(제4장 제2절), <표 22>·<표 23>(H3 (가)), <표 24>(H3 (나)),
                              # 구축 LLM 규모(제4장 제3절 4항), 부록 A 제3절 본문의 검색 조정 구성 대 comp(R@5 값은 부록 A <표 40>)
python h2_piecewt_tests.py    # <표 21>·<표 30> H2 검정(compsp + 조각 몫 나눔 대 comp·noun·compsp)과 판정
python explore_compsp.py      # compsp 대 comp·noun(<표 21>의 함께 보고 행), 통합 결과표의 ☆ 행, 부록 A <표 38>(gazcompsp), 그래프 연결성(comp 대 compsp)
python hypothesis_revision_tests.py  # 부록 A <표 37>(compsp 대 증류 사전), 증류 사전 대 관계 그래프(제4장 제4절 3항), 부록 A 제3절 본문의 대 HippoRAG2 비교
python h4_noninferiority.py   # <표 26> H4 판정(HippoRAG2 − 경량 추출의 95% 상한 대 실질적 차이 10%·5%)
python rq3_selection.py       # <표 34> RQ3 방식 선택(선택 규칙 1~4단계)
python linkfix_before_after.py  # 제4장 제1절의 연결 규칙 보정 전후(먼저 item_level_csv.py)
python cost.py                # 부록 B <표 44> 토큰, GPU-시간·화폐 환산(제4장 제4절 1항), wiki_ko·행정문서 full의 증분 비용-효과비(제4장 제4절 3항), <표 25>
python pnw_sweep.py           # 부록 A <표 41>의 최고 계수, <그림 4>, 계수별 R@5 원자료, 최고점의 정답률 확인(부록 A 제4절)
python h5_tests.py            # 부록 A <표 41> 계열별 결과(①~④), 정점 위치 부트스트랩(부록 A 제4절)
python supplementary_analysis.py  # 부록 C <표 49> 필터 통과·제거 문항, 판정 비교의 지표별 검정(41단계 전의 비교 목록 34개), 3.2절 GPT-Acc와 Contain의 일치, 3.3절 격차(세 집합)
python contain_check.py       # 부록 C <표 51> 판정 비교 100개의 GPT-Acc·Contain 검정, H4를 Contain으로 판정(제4장 제5절), 문항 단위 일치(부록 C 3.2절)(먼저 item_level_csv.py)
python category_distribution.py   # 제3장 제2절 2항의 카테고리 분포(서로 다른 정답 문서 기준). 복원한 원천 문서가 없으면 저장된 집계를 보여 줌
python item_level_csv.py      # 제출용 문항별 결과 CSV 3개와 데이터 딕셔너리 → item_level/
```

금융·법률 문서와 판례를 포함한 네 코퍼스의 표(<표 27>~<표 32>, 부록 A <표 42>, 제4장 제6절, 부록 D)는 9절의 `corpora_tables.py`·`corpora_h4.py`·`four_corpora.py`·`corpora_ch5.py`·`law_gain_compare.py`가 냅니다. 이 가운데 행정문서 열(<표 29>·<표 30>, 부록 A <표 42>, 새로 맞힘·잃음, 코퍼스 사이 이득 비교, 일곱 집합 격차)도 새 집합에서 셉니다.

- **스크립트와 원고 표의 대응**(원고 42단계, 2026-12-16)
  - `integrated_table.py` → `RESULTS.md`: 통합 결과표 전체(17개 시스템 + 탐색 조건 6행).
  - `h2_piecewt_tests.py`: <표 21>·<표 30>(H2: compsp + 조각 몫 나눔 대 comp·noun·compsp)과 141.6 규칙의 판정. `h4_noninferiority.py`: <표 26>(H4). `rq3_selection.py`: <표 34>(RQ3 방식 선택). `linkfix_before_after.py`: 제4장 제1절의 연결 규칙 보정 전후(11절) 원고는 이 표를 싣지 않고 제4장 제1절에서 이 파일을 가리킵니다. 원고 <표 19>의 행은 모두 이 표에 있습니다
  - `h1_vanilla_tests.py`: <표 20>의 Vanilla RAG와의 비교 행, <표 29>의 wiki_ko·admin full 열. 판정용 비교는 comp·gazcomp(PMI) × wiki_ko·admin full GPT-Acc(코퍼스마다 0.05/2). 보고용 compsp·대표 구성 블록은 원고 미수록
  - `hypothesis_tests.py`: <표 20>의 noun 대 nnp 행, <표 22>·<표 23>·<표 24>, 복합명사 결합과 통계 사전의 효과·구축 LLM 규모(원고에서 빠진 표, 본문은 제4장 제2절 2항·제3절 4항), 부록 A 제3절 본문의 검색 조정 구성 대 comp, <표 40>의 single 열
  - `explore_compsp.py`: <표 21>의 compsp 대 comp·noun(함께 보고), `RESULTS.md`의 ☆ 행, 부록 A <표 38>
  - `hypothesis_revision_tests.py`: 부록 A <표 37>, <표 24>의 wiki noun 행, 증류 사전 대 HippoRAG2 그래프(제4장 제4절 3항, 원고에서 빠진 표), 부록 A 제3절 본문의 검색 조정 구성 대 HippoRAG2
  - `cost.py`: 부록 B <표 44>, 제4장 제4절 1항·3항의 환산 금액과 증분 비용-효과비(행정문서 full: 대표 조건 대비 초기 색인 1,470~3,636회, 필터 66~164회), <표 25>
  - `pnw_sweep.py`·`h5_tests.py`: 부록 A <표 41>, <그림 4>, 부록 A 제4절의 정답률 확인과 부트스트랩 비율(파일 이름은 옛 가설 번호 그대로. 계수는 41단계부터 가설이 아니라 탐색 분석)
  - `supplementary_analysis.py`: 부록 C <표 49>, 3.2절·3.3절의 문단(원고에서 빠진 표 둘)과 판정 지표 교차 확인 수치. 1절의 지표별 검정은 41단계 전의 비교 목록 34개이며, 원고 42단계 <표 51>의 목록은 `contain_check.py`가 낸다
  - `contain_check.py`: 부록 C <표 51>(원고 42단계)과 3.1·3.2절, 제4장 제5절의 H4를 Contain으로 판정한 결과, 제4장 제7절 2항의 판정 지표 확인 수치(100개 가운데 88개)
  - `category_distribution.py`: 제3장 제2절 2항 "카테고리 분포" 문단
  - `item_level_csv.py`: 문항별 결과의 긴 형식 CSV(한 행 = 집합 × 시스템 × 문항, 질의·정답 문장 없이 문항 ID로 식별). 집계하면 <표 19>·<표 27>·<표 28>, `RESULTS.md`, 계수별 R@5(부록 A <표 41>·<표 42>)가 되며, 쓴 뒤 기준값(`analysis/reference/`)과 자동 대조. 열 설명은 `item_level_data_dictionary.md`
  - `scripts/admin2/a13_query_usage.py`(결과 `results/track_02/query_llm_usage/admin2_*`): 질의 1건당 31B 사용량(제4장 제4절 1항 "질의 단계 비용" 문단)
  - `results/track_02/graph_connectivity.csv`·`explore_compsp_connectivity.csv`(`scripts/graph_connectivity.py`): 제4장 제2절 2항의 다리 엔티티 수(보정 뒤 행정문서 noun 17,942, comp 46,396, compsp 58,807. 두 규칙의 값은 `results/track_02/linkfix/graph_connectivity_two_rules.csv`, 셈은 `scripts/linkfix/graph_connectivity_exact.py`)
  - `scripts/corpus_signals/`: 제3장 제2절과 제4장 제6절의 코퍼스 신호(행정문서 고유명사 비율 7.0%, 서로 다른 명사 34,916, 연결어가 31B 관계 그래프의 노드인 질의 59% = 185/312). 복원한 코퍼스와 색인 캐시가 필요(재현 수준 ②)
  - `scripts/admin2/a17_tables_seq1.py`·`a18_tables_seq1_more.py`: 제4장 제3절 4항의 연결어 보유율과 동등 조건 질의의 비교(114·78문항), hard의 문단 B 검색 비율. 색인 캐시가 필요(재현 수준 ②·③). 출력은 공유 문서용 기록이라 저장소에는 없음
  - 부록 C <표 52>(관계 그래프 구현 설정 민감도): `scripts/admin2/a31_appendix_tables.py`(입력 `results/track_02/admin2_seq1/graphrag-*`, 10절)

**원고에서 빠진 표.** (2026-12-14) 아래 목록 가운데 41단계에서 저장소에서도 지운 행(24개 시스템과 탐색 5행, 11절)을 가리키는 칸, 곧 <표 57>~<표 59>, <표 62>, 34단계 <표 37>·<표 38>·<표 42>·<표 43>의 값은 이제 git 이력(fae4298 까지)과 `results/track_02/linkfix/문항별결과_시스템_원연결규칙.csv`에만 있습니다. 41단계에서는 39·40단계 부록 A <표 40>·<표 41>(검색 조정 구성 대 관계 그래프·comp)이 빠져 범위만 부록 A 제3절 본문에 남았습니다(`hypothesis_revision_tests.py`, `hypothesis_tests.py`).

원고는 34단계(2026-12-10)와 39단계(2026-12-12)에 분량을 줄이며 아래 표들을 빼고 결론 문장만 본문에 남겼습니다. 빠진 표의 값은 이 저장소에서만 볼 수 있으며, 오른쪽 열의 스크립트나 파일이 그 값을 냅니다. 첫 열은 빠지기 전의 번호이고, 나머지 열의 장·절과 표 번호는 39단계 번호입니다.

34단계에서 빠진 표(첫 열은 33단계 번호):

| 33단계 번호 | 표 제목 | 원고에 남은 곳 (39단계) | 값을 내는 곳 (이 저장소) |
|:--|:--|:--|:--|
| <표 10> | 평가 집합의 카테고리 분포 (정답 근거 문서 기준) | 제3장 제2절 2항 "카테고리 분포" 문단(admin full의 값만) | `analysis/category_distribution.py` → `results/track_02/category_distribution.csv`(새 집합, 서로 다른 정답 문서 기준. admin hard·single 포함. 다시 세려면 2절에서 복원한 문서 파일의 `doc_class`가 필요: 재현 수준 ②) |
| <표 22> | 복합명사 결합과 통계 사전의 효과 | 제4장 제2절의 문장 | `analysis/hypothesis_tests.py` |
| <표 23> | 추출 방식별 그래프 연결성 | 제4장 제2절의 다리 엔티티 수 문단 | `results/track_02/graph_connectivity.csv`, `explore_compsp_connectivity.csv`(둘 다 `scripts/graph_connectivity.py`의 출력. 다시 만들려면 색인 캐시가 필요) |
| <표 28> | 연결어 보유 조건을 맞춘 비교 | 제4장 제3절 4항(동등 조건 질의 114·78문항) | `scripts/admin2/a17_tables_seq1.py`·`a18_tables_seq1_more.py`(색인 캐시가 필요: 재현 수준 ②·③). 옛 집합의 같은 분석(`scripts/bridge_strata.py`와 출력 `results/track_02/bridge_strata/`)은 옛 집합과 함께 뺐다 |
| <표 29> | 구축 LLM 규모(4B 대 31B)에 따른 성능 차이 | 제4장 제3절 4항 "구축 모델의 규모" 문단 | `analysis/hypothesis_tests.py`, 네 코퍼스는 `analysis/corpora_ch5.py` |
| <표 30> | 색인 단계의 생성형 LLM 호출 수 | 제4장 제4절 1항(호출 수는 <표 19>의 열), 실제 호출과의 차이는 부록 B 제3절 | `analysis/cost.py`(부록 B <표 44>의 호출 열) |
| <표 31> | admin 코퍼스의 색인 LLM 비용 | 제4장 제4절 1항(admin single 코퍼스의 값은 원고에서 빠짐) | `analysis/cost.py` |
| <표 32> | 질의 1건당 생성형 LLM 사용량 | 제4장 제4절 1항 "질의 단계 비용" 문단 | `scripts/admin2/a13_query_usage.py` → `results/track_02/query_llm_usage/admin2_*` |
| <표 33> | 증류 사전 대 HippoRAG2 그래프 | 제4장 제4절 3항, 비교별 값은 부록 C <표 51> | `analysis/hypothesis_revision_tests.py` |
| <표 35> | 비용-효과 판정 결과 | 제4장 제4절 3항, 제7절 <표 34>의 비용 분석 행 | 없음(판정을 정리한 표. 근거 값은 `analysis/hypothesis_revision_tests.py`, `analysis/cost.py`) |
| <표 36> | wiki_ko의 증분 비용-효과비 | 제4장 제4절 3항 | `analysis/cost.py`(행정문서 full의 값도 냄) |
| <표 38> | full 최고점이 되는 문단 가중 계수의 부트스트랩 분포 | 제4장 제5절 1항 "적정 구간은 어디인가" 문단(계열별 값은 원고에서 빠짐) | `analysis/h5_tests.py`(R7) |
| <표 39> | 대표 구성과 관계 그래프의 비교 | 제4장 제5절 2항, 여섯 구성의 값은 부록 A <표 40> | `analysis/hypothesis_revision_tests.py` |
| <표 47> | 코퍼스별 문서 통계와 밀집 검색 대비 득실 | 제4장 제6절의 문단(wiki_ko의 득실과 일부 문서 통계는 원고에서 빠짐) | `analysis/four_corpora.py`(득실), `scripts/corpus_signals/`(문서 통계, 본문과 색인 캐시가 필요) |
| <표 51>~<표 56> | 선행연구 상세 정리(옛 부록 A) | 제2장 제5절 <표 4>(요약) | `docs/literature_details.md` |
| <표 57> | 사전 적용 방식별 성능 | 39단계에서 문단도 빠짐 | `RESULTS.md`의 dict, compdict, gazet(PMI), gazcomp-sparse(PMI) 행(wiki_ko·admin single) |
| <표 58> | 증류 사전의 구성에 따른 성능 | 39단계에서 문단도 빠짐 | `RESULTS.md`의 증류 NER 행과 NER+RE 행(wiki_ko·admin single) |
| <표 59> | 병합 사전의 성능 | 39단계에서 문단도 빠짐 | `RESULTS.md`의 병합 사전 행(wiki_ko·admin single) |
| <표 62> | 추출 방식별 검색 조정 결과 (R@5) | 39단계에서 문단도 빠짐 | `RESULTS.md`의 +dense·+PRF 행(admin single) |
| <표 63> | 방식별 연결어 보유율 | 제4장 제3절 4항, 제3장 제2절의 문장(새 집합) | `scripts/corpus_signals/compare_corpora.py index`(형태소 규칙·그래프 노드), `scripts/admin2/a18_tables_seq1_more.py`(증류 사전 포함). 둘 다 색인 캐시가 필요 |
| <표 65> | 통계 사전 대 LLM 증류 사전의 층별 비교 | 39단계에서 옛 집합의 표와 함께 빠짐 | 새 집합의 같은 꼴 비교는 `scripts/admin2/a18_tables_seq1_more.py`(색인 캐시가 필요) |
| <표 88> | 문서 증가량과 질의량에 따른 한 해의 생성형 LLM 비용 | 부록 C 2.2절 문단 | OpenIE 쪽은 `analysis/cost.py`의 "문서 규모별 GPU 비용". 필터 쪽은 질의 1건당 평균(`results/track_02/query_llm_usage/admin2_filter_summary.json`)에 건수를 곱한 값이라 스크립트 없음 |
| <표 90> | 정답률(GPT-Acc)과 Contain의 문항 단위 일치 | 부록 C 3.2절 문단 | `analysis/supplementary_analysis.py`(2) |
| <표 91> | 집합별 최고 정답률과의 격차 | 부록 C 3.3절 문단, 제5장(일곱 집합) | `analysis/supplementary_analysis.py`(4), 일곱 집합은 `analysis/corpora_ch5.py`(앞 블록, 반올림하지 않은 정답률) |
| <표 92> | 구현 설정에 따른 관계 그래프의 성능 | 부록 C 제4절 문단(새 집합의 31B·4B 그래프 값) | `analysis/supplementary_analysis.py`(5). wiki_ko의 (나)는 8절의 표 |
| <표 95> | 금융·법률 문서의 문단 가중 계수 판정 | 부록 D 제2절 문단 | `analysis/corpora_h4.py` |
| <표 96> | 판례의 문단 가중 계수 판정 | 부록 D 제2절 문단 | `analysis/corpora_h4.py` |

39단계에서 빠진 표(첫 열은 34단계 번호. 34단계 부록 B "예비실험 상세"가 통째로 빠져 부록이 A~D가 되었고, 부록 A의 제1~3절이 빠져 옛 제4~6절이 제1~3절이 됨):

| 34단계 번호 | 표 제목 | 값을 내는 곳 (이 저장소) |
|:--|:--|:--|
| <표 37> | 키프레이즈 추출의 선별 개수에 따른 성능 | `RESULTS.md`의 kw 행(wiki_ko·admin single. 옛 집합의 full·hard 값은 git 이력) |
| <표 38> | 단일 도약 약점에 대한 검색 단계 조치의 R@5 (gazcomp(PMI) 기준) | `RESULTS.md`의 gazcomp(PMI) +dense·+PRF 행의 admin single 열 |
| <표 39> | 호출 0회 구성 대 HippoRAG2(31B 그래프)의 층별 비교 | 옛 집합의 분석이라 자료와 함께 뺐다(git 이력의 `scripts/bridge_strata.py`). 새 집합의 동등 조건 비교는 제4장 제3절 4항(위 <표 28> 행) |
| <표 42> | 검색 조정의 효과: 조정 구성 대 조정 없음 (R@5 차이) | `analysis/hypothesis_revision_tests.py`의 요청 4(wiki_ko·admin single. 새 집합에서는 사전 계열의 검색 조정을 실행하지 않음) |
| <표 43> | compsp의 검색 조정 효과 | `analysis/explore_compsp.py`(wiki_ko·admin single. 새 집합에서는 compsp + dense0.5 + PRF(문장)만 실행) |
| <표 48>~<표 53> | 예비실험(240문항·49문항) | 저장소에 자료 없음(예비실험의 질의·결과는 처음부터 공개하지 않았고 체크섬만 실었다. 39단계에 함께 뺐다) |

- `analysis/systems.csv`: 논문의 시스템 이름과 결과 폴더, 실행 설정, 사용한 엔티티 사전 파일을 잇는 목록입니다. `wiki_dataset` 열은 wiki_ko 결과 폴더의 접미사(`wiki_ko` 또는 `wiki_ko_v2`)입니다. `main10 = 1`은 가설 검정에 쓴 10개 비교 시스템(응답 생성 조건 동일)입니다. `glossary_admin_full`·`glossary_admin_hard` 열은 새 집합의 사전이며, 새 집합에서 실행하지 않은 시스템은 빈칸입니다.
- `analysis/reference/appendix_b.csv`: 통합 결과표 17개 시스템 행의 기준값입니다(2026-12-14: 지운 24행을 빼고, 연결 규칙 보정 뒤 다시 낸 LinearRAG 행은 이 저장소 결과에서 센 값으로 바꿨다. 그래서 그 행의 대조는 회귀 점검이고, 원고와의 대조는 원고 41단계 <표 19>와 11절의 대조가 맡는다. 아래 설명은 그 밖의 행에 대한 것이다)(원고 28단계까지 부록 B에 실었던 값이라 파일 이름에 appendix_b가 남아 있습니다). wiki_ko·admin single 열은 2026-10-15 수정값(wiki_ko 재실행 74칸, 이중 반올림 6칸)이고, admin full·hard 열은 새 집합의 10개 비교 시스템 값(원고 39단계 <표 19>와 공유 문서 128.4의 Contain, `scripts/appendix_b_admin2.json`을 export가 넣음)입니다. `master_table.py`는 이 값과 모두 일치해야 합니다.
- `analysis/reference/corpora_tables.csv`: 원고 41단계 제4장 <표 27>(금융·법률 문서)·<표 28>(판례)의 GPT-Acc·R@5 156칸(compsp + 조각 몫 나눔 행 포함)입니다. 원고 표에서 옮긴 값이라 연결 규칙 보정 뒤 결과와의 독립 대조입니다. `item_level_csv.py`가 문항별 CSV를 집계해 이 값과 대조합니다.
- `results/track_02/graph_connectivity.csv`: 추출 방식별 그래프 연결성 지표(고유·다리 엔티티 수, 허브 끈 비율, 끈 없는 언급 비율, 고립 문서 비율, 문서당 엔티티 수와 끈 수). `explore_compsp_connectivity.csv`는 comp 대 compsp(문장 층의 다리 포함)입니다. 둘 다 `scripts/graph_connectivity.py`의 출력에 2026-12-14 연결 규칙 보정 뒤의 값(`scripts/linkfix/graph_connectivity_exact.py`, 문장 층은 원래도 추출 기록 기준이라 그대로)을 넣은 것이며, 입력인 색인 캐시는 원문 조각이 들어 있어 공개하지 않으므로 결과를 파일로 제공합니다. wiki_ko는 `wiki_ko_v2` 색인, 행정문서는 새 코퍼스(`admin2_full`, 11,072문단) 기준입니다(2026-12-12).
- 비용 표의 입력(`analysis/cost_inputs.csv`)에 대한 설명은 다음과 같습니다.
  - 입력 토큰: 실제 요청을 재구성해 센 정확값. admin full은 기존 10,554문서(`admin_full`)와 2026-12에 따로 추출한 새 정답 문서 518개(`admin_full_new`)로 나누어 적음
  - 출력 토큰: 저장된 추출 결과로 계산한 하한값(새 정답 문서는 서버 실측)
  - 처리 시간: 동시 16요청 기준의 잠정치(논문 제3장 제4절). 새 정답 문서는 장비·부하가 달라 환산에 넣지 않음

## 2. 검색 재실행

> **연결 규칙(2026-12-14).** 이 절과 3절의 명령(`run_system.py`, `rerun_wiki_v2.py`, `src.track_02.linearrag.engine`, `scripts/admin2/`)은 엔진의 원래 연결 규칙(본문에서 엔티티 글자 세기)으로 검색하므로, LinearRAG 값은 **보정 전 값**(`results/track_02/linkfix/문항별결과_시스템_원연결규칙.csv`)과 맞습니다. 저장소의 LinearRAG 결과(보정 뒤)를 다시 내려면 보정 코드(`scripts/linkfix/link_exact.py`)를 엔진에 덧씌우는 `scripts/linkfix/`의 스크립트를 씁니다(11절). Vanilla RAG·HippoRAG2는 연결 규칙과 무관합니다.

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

3. 원천을 문서 단위로 풀고, 문서 ID 목록으로 코퍼스와 admin single 질의를 복원합니다. 다중 도약 새 집합의 `hop1`·`hop2` 원 질문 문장도 원천의 질문 ID로 채워 따로 씁니다.

   ```bash
   python -m src.track_02.data.load_raw
   python scripts/build_corpus_from_ids.py     # 체크섬이 모두 "일치"여야 한다
   ```

   산출: `chunks_single.json`(10,300문서, admin single), `chunks_full2.json`(11,072문서, admin full·hard 공용. 앞 10,554문서는 옛 `chunks_full.json`과 순서까지 같음), `questions_admin_single.json`, `questions_admin2_{full,hard}_with_hops.json`(저장소의 질의 파일에 원 질문 문장을 채운 것. 실행에는 저장소의 질의 파일만 있으면 됨). 2026-12-12에 원천 라벨링 데이터로 실제 복원해 다섯 파일의 정규화 MD5가 모두 일치함을 확인했습니다.

4. 시스템을 실행합니다. `--dataset admin_full`·`admin_hard`는 새 집합(실험 코드의 `admin2_full`·`admin2_hard`)이며, 원고 값과 같은 한 스레드 계산을 위해 작업자 수 기본값이 1입니다.

   ```bash
   python scripts/run_system.py --system "comp +dense0.5 +PRF(문장)" --dataset admin_hard
   ```

   원고 39단계의 새 집합 값(연결 규칙 보정 전)을 낸 실행은 `scripts/admin2/a10_seq_main.py`(검색, 수치 라이브러리 스레드 4)와 `a12_seq_answers.py`(답·판정)입니다(10절). 보정 뒤 값은 `scripts/linkfix/run_all.py`(검색)와 `answers.py`·`judge.py`(답·판정)가 냈습니다(11절).

검색 지표만 볼 때는 `src.track_02.linearrag.engine`에 `--retrieval-only`를 붙이면 응답 생성 없이 R@5를 계산합니다.

## 3. 전체 재실행

응답 생성, HippoRAG2의 OpenIE, 증류 사전 구축에는 LLM 서버가 필요합니다(`.env`). LinearRAG의 연결 규칙은 2절 머리의 설명과 같습니다.

| 단계 | 명령 | 비고 |
|:--|:--|:--|
| 응답 생성·판정 | `scripts/run_system.py` 실행 결과에 대해 `python -m src.track_02.common.unify_qa` → `python -m src.track_02.common.rejudge_gpt4o` | 10개 비교 시스템은 공통 프롬프트·출력 한도 2,000토큰으로 응답을 통일. 판정은 gpt-4o |
| wiki_ko LinearRAG 계열 | `python scripts/rerun_wiki_v2.py retrieve` → `qa --urls <31B 서버 주소…>` → `judge` → `assemble` | 생성 조건은 다른 시스템과 같음(◆ 출력 한도 2,000, 나머지 256, temperature 0). 결과는 `results/track_02/{시스템}_wiki_ko_v2/`. `validate`(원 저장소 코드 결과 대조)는 그 결과 파일이 저장소에 없어 건너뜀 |
| LinearRAG (연결 규칙 보정 뒤, 2026-12-14) | `scripts/linkfix/run_all.py`·`run_explore.py`·`run_single_variants.py`·`run_piecewt.py`·`sweep_exact*.py`(검색) → `answers.py`(31B 답) → `judge.py`(gpt-4o-2024-08-06) | 실행한 판 그대로이며 실험 작업 폴더의 경로를 씀. 색인 캐시와 31B 서버가 필요(11절) |
| HippoRAG2 (31B) | `python scripts/run_system.py --system "HippoRAG2 (31B 그래프)" --dataset admin_full` | OpenIE를 문서당 2회 호출(admin full 11,072문서 22,144회). 실험에서는 기존 10,554문서의 2026-06 추출을 그대로 쓰고 새 정답 문서 518개만 2026-12에 추출함(`scripts/admin2/a1_openie.py`, `a1_graph.py`) |
| HippoRAG2 (4B) | `python -m src.track_02.graphrag.openie_4b --dataset admin2_full` 후 run_system | 위와 같음. wiki_ko는 `openie_4b_rerun.py`로 다시 추출한 판(`4bv2`) 사용 |
| LLM 증류 사전 | `python -m src.track_02.data.distill_glossary --openie <OpenIE 캐시> --mode nerre --out <사전>` | HippoRAG2의 OpenIE 결과에서 엔티티 표층형만 회수. 검색 코퍼스 전체(정답 문서 포함)의 OpenIE 결과를 쓰며, 질의·정답 정보는 사용하지 않음. 새 집합의 사전 `glossary_{llm,llm4b}_full2.json`은 `scripts/admin2/a1_glossary.py`(같은 규칙으로 옛 사전을 먼저 재현해 확인) |
| 통계(PMI) 사전 | `python -m src.track_02.data.build_glossary` | AI 허브 원천 문서 풀(학습·검증 분할)에서 예비실험 질의(240문항)의 정답 문서 326개를 뺀 풀로 구축. 질의·정답 정보는 사용하지 않음(평가 집합의 정답 문서는 빼지 않았음). 새 집합도 같은 사전(`glossary.json`)을 씀 |

### admin full·hard 질의 구성 (참고)

새 집합의 질의는 `data/admin_ko/questions_admin2_{full,hard}.json`에 들어 있으므로 다시 만들 필요가 없습니다. 금융·법률 문서(9절)와 같은 방법(MuSiQue식)으로 원고 쪽에서 만들었습니다(원고 제3장 제2절 <표 9>).

1. 사람이 쓴 AI 허브 단일 도약 질의 두 개를, 첫 질의의 답(연결어)이 다른 문서의 둘째 질의와 둘째 문단에 글자 그대로 있는 짝으로 잇는다(36,396짝, 연결어 4,303개). admin single의 정답 문서와 옛 질의 집합의 정답 문서는 후보에서 뺀다.
2. 연결어마다 한 짝씩 무작위로 1,500짝을 뽑아, LLM 작업자(Claude Opus 5.5, 비교 시스템에 쓰이지 않는 모델)가 판정하고 한 문장의 질의로 합친다(411) → 규칙 검증(408) → 문서 없이 맞히거나 연결어를 드러낸 문항을 빼 312문항.
3. hard는 밀집 검색(bge-m3) 상위 5에 문단 B가 없는 87문항이다(`hard` 표시, 코퍼스는 full과 같음).

- 연결어는 첫 질의에 사람이 단 정답이며 추출 규칙으로 고르지 않았습니다. 질의 파일의 `hop1`·`hop2`에는 원 질문 ID와 문단 ID만 있습니다(원 질문 문장·정답은 AI 허브 원본이라 뺐고, 정답은 `bridge`·`answer`와 같은 문자열). 작성 모델은 각 문항의 `writer`입니다. 질의를 만든 도구는 원고 쪽에 있고 이 저장소에는 넣지 않았습니다.
- 코퍼스는 정답 문서 620개와 방해 문서 10,452개(원천 풀에서 무작위로 뽑은 9,898개, 시드 42 + 옛 질의 집합의 정답 문서이던 554개)를 합친 11,072문서입니다(원고 제3장 제2절). 원천에는 같은 본문이 다른 문서 번호로 실린 경우가 있어 정답 문서 가운데 27개(질의 27문항)는 코퍼스의 다른 문서와 본문이 같습니다. R@5는 문서 번호로 세며, 본문 기준 R@5(`r5_text`)도 문항별 결과에 함께 있습니다.
- 옛 집합(279·103문항, `src/track_02/data/synthesize_anchored.py`·`filter_adversarial.py`로 합성)은 저장소 현재 트리에서 뺐습니다(git 이력 d33fc60 까지). 합성 코드는 `src/`에 남아 있습니다.

## 4. 탐색적 추가 실험: compsp·gazcompsp·compsp + 검색 조정

> **옛 집합 기준의 기록.** 이 절의 admin full·hard 값과 그 집합의 파일은 옛 행정문서 다중 도약 집합(279·103문항, hard2k) 기준이며, 그 자료는 2026-12-12에 저장소에서 뺐습니다(git 이력 d33fc60 까지). 새 집합의 값은 1절의 스크립트가 내고, 바뀐 점은 [10절](#10-행정문서-다중-도약을-새-집합으로-바꿈-2026-12-12-원고-39단계)에 있습니다. 표 번호는 그 절을 쓴 때의 번호입니다(39단계와의 대응은 7절 끝).

논문의 가설 검정을 마친 뒤 결과를 보고 설계한 **탐색적 실험**입니다(2026-10-17~18). 원고에서는 제4장 H2·H3 (나)·H4와 부록 A에 **탐색적 결과로 보고**합니다(사전 등록된 확증 검정이 아님). 통합 결과표의 41개 시스템과 분리해 `analysis/systems_explore.csv`에 따로 두었고, 논문 표 재생성(`master_table.py`)에는 들어가지 않습니다.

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

> **옛 집합 기준의 기록.** 이 절의 admin full·hard 값과 그 집합의 파일은 옛 행정문서 다중 도약 집합(279·103문항, hard2k) 기준이며, 그 자료는 2026-12-12에 저장소에서 뺐습니다(git 이력 d33fc60 까지). 새 집합의 값은 1절의 스크립트가 내고, 바뀐 점은 [10절](#10-행정문서-다중-도약을-새-집합으로-바꿈-2026-12-12-원고-39단계)에 있습니다. 표 번호는 그 절을 쓴 때의 번호입니다(39단계와의 대응은 7절 끝).

논문 가설을 다시 정리하면서(2026-10-18, 당시 H1~H5) 추가한 짝 검정과 비용 실측입니다. 가설 번호는 원고 34단계 번호로 적습니다(7절 끝). 원고 제4장(H3 (나)·비용 분석·H4 보조·H4 관련 추가 분석)과 부록 A 4절에 탐색적 결과로 들어갑니다. 새 응답 생성이나 판정 없이 기존 결과만 씁니다(측정 제외).

```bash
cd analysis
python hypothesis_revision_tests.py    # compsp·noun 대 증류 사전, 증류 사전 대 HippoRAG2, 검색 조정 대 조정 없음(H4 관련 추가 분석), comp+조정 대 HippoRAG2(H4 보조, 관계 그래프 대비)
```

- 정확 McNemar(양측)와 95% 신뢰구간(짝지은 비율 차이의 정규 근사)을 냅니다. GPT-Acc는 두 조건 모두 출력 한도 2,000일 때만 내고, 256토큰 행이 끼면 "비교 불가"로 표시합니다.
- compsp가 들어간 비교는 4절의 탐색적 실험 결과를 쓰므로 확증 검정이 아닙니다.

**질의 1건당 생성형 LLM 사용량** (`scripts/measure_query_llm.py`, 결과 `results/track_02/query_llm_usage/`). admin_full 표본 50문항, 31B 서버 한 대에 동시 1건으로 측정했습니다. 옛 집합의 이 측정(스크립트와 `summary.json`·`calls.jsonl`·`filter_orig_*`)은 2026-12-12에 뺐고, 새 집합의 측정은 `scripts/admin2/a13_query_usage.py` → `query_llm_usage/admin2_*`입니다(10절).

| 단계 | 질의당 호출 | 입력 토큰(평균) | 출력 토큰(평균) | 시간(평균, 초) |
|:--|--:|--:|--:|--:|
| HippoRAG2 필터: 원본 프롬프트(지시문 + 예시 10개), 현재 결과표의 값을 낸 방식. 2026-12-06 측정, `filter_orig_summary.json` | 1 | 3,066~3,068 | 55~56 | 2.5~2.6 |
| HippoRAG2 필터: 이전 구현의 자작 프롬프트(2026-10-18 측정, `summary.json`) | 1 | 232 | 35 | 1.6 |
| 응답 생성(방식별 범위) | 1 | 2,023~2,119 | 196~241 | 9.2~11.2 |
| LinearRAG 검색(PRF 포함) | 0 | — | — | — |

다시 측정하려면 OpenAI 호환 vLLM 서버(`gemma-4-31B-it`)가 필요합니다(`.env`의 `GEMMA_URL`·`GEMMA_MODEL`·`GEMMA_COOKIE`).

## 6. H4: dense 가중치(pnw) 스윕 (2026-10-18~19, admin R@5)

> **옛 집합 기준의 기록.** 이 절의 admin full·hard 값과 그 집합의 파일은 옛 행정문서 다중 도약 집합(279·103문항, hard2k) 기준이며, 그 자료는 2026-12-12에 저장소에서 뺐습니다(git 이력 d33fc60 까지). 새 집합의 값은 1절의 스크립트가 내고, 바뀐 점은 [10절](#10-행정문서-다중-도약을-새-집합으로-바꿈-2026-12-12-원고-39단계)에 있습니다. 표 번호는 그 절을 쓴 때의 번호입니다(39단계와의 대응은 7절 끝).

원고 제4장 제5절 1항(<표 26>, <그림 4>)의 근거이며, 계수별 R@5 원자료는 원고에 싣지 않고 이 저장소에 둡니다(아래 `pnw_sweep.py`가 계열마다 계수 11단계의 single·full·hard R@5 표를 냅니다. 원고 28단계까지는 부록 F에 실었습니다). 2026-10-28 가설 재정의로 **H4의 주 근거**가 되었습니다(5절의 검색 조정 대 HippoRAG2 검정은 H4 보조). LinearRAG의 PPR 시작 벡터에서 문서 쪽 점수에 곱하는 가중치 `passage_node_weight`(pnw)를 0~5.0의 11개 값으로 바꿔 가며 R@5를 쟀습니다. 대상은 추출 방식 6종(comp, noun, gazcomp(PMI), 4B·31B 증류 사전, compsp)이고, PRF(문장)를 켠 스윕은 comp·4B 증류 사전만 했습니다. 검색만 하므로 LLM 호출은 없습니다. 확인용으로 comp·4B의 몇 개 점에서만 ◆ 조건 GPT-Acc를 냈습니다.

```bash
cd analysis
python pnw_sweep.py    # R@5 곡선, 추출 방식별 full 최고 pnw, 정확 McNemar(최고점 대비·0.05 대비), 확인용 GPT-Acc
python h5_tests.py     # H4: pnw별 single R@5 대 Vanilla, 확인용 GPT-Acc 대 Vanilla ◆, H4 판정표, ④ full 최고점 대 0.05(full·hard, 2026-11-01 추가), full 최고 pnw 부트스트랩 분포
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

> **옛 집합 기준의 기록.** 이 절의 admin full·hard 값과 그 집합의 파일은 옛 행정문서 다중 도약 집합(279·103문항, hard2k) 기준이며, 그 자료는 2026-12-12에 저장소에서 뺐습니다(git 이력 d33fc60 까지). 새 집합의 값은 1절의 스크립트가 내고, 바뀐 점은 [10절](#10-행정문서-다중-도약을-새-집합으로-바꿈-2026-12-12-원고-39단계)에 있습니다. 표 번호는 그 절을 쓴 때의 번호입니다(39단계와의 대응은 7절 끝).

원고 28~30단계(2026-11-21)에서 심사 의견을 반영하며 추가한 계산과, 원고가 결과를 적는 방식의 변화입니다. 새 실험이나 모델 호출, 판정 호출은 없고 저장소의 문항별 결과와 공개된 질의 파일만 씁니다.

```bash
cd analysis
python supplementary_analysis.py
```

| 출력 | 원고 | 내용 |
|:--|:--|:--|
| 0. 검산 | 제4장 본문 | 원고 수치 4건을 같은 함수로 다시 계산해 일치를 확인 |
| 1. 판정 비교의 지표별 검정 | 부록 D <표 62>, 제4장 제7절 | 가설 판정에 쓴 34개 비교(비교쌍 × 집합)를 GPT-Acc, Contain, R@5(admin만)로 각각 검정. GPT-Acc와 Contain의 유의성 판정은 34개 모두 같고, 차이의 방향이 다른 3개는 두 지표 모두에서 유의하지 않음 |
| 2. GPT-Acc와 Contain의 문항 단위 일치 | 부록 D 3.2절(원고에서 빠진 표) | 10개 비교 시스템의 응답 16,820건의 2×2 건수, 일치율 0.872, Cohen의 카파 0.723. wiki_ko의 예·아니오 정답 110문항을 빼면 0.891, 0.762 |
| 3. 적대적 필터 통과 문항과 제거 문항 | 부록 D <표 60> | admin full 279문항을 필터 통과 103문항과 제거 176문항으로 나눈 질의 특성과 시스템별 GPT-Acc·R@5. 검정하지 않은 서술적 대조 |
| 4. 집합별 최고 정답률과의 격차 | 부록 D 3.3절(원고에서 빠진 표) | 세 다중 도약 집합에서 10개 비교 시스템의 최고 정답률과 벌어진 격차. 검정하지 않은 서술적 관찰 |

- **분석의 성격.** 원고는 확증적 가설 검증에 해당하는 비교가 없다고 밝히고, 비교를 두 가지로 나누어 표기합니다. 사전 지정 비교는 결과를 보기 전에 대표 조건을 정해 둔 H3 (가)의 대표 조건 비교이고, 그 밖의 비교(H1, H2, H3 (나), 비용 분석, H4)는 결과를 본 뒤 정한 탐색적 비교입니다(원고 제3장 제5절 <표 18>).
- **판정 표기.** 검정 결과는 우위 확인, 차이 미확인, 열세 확인으로 적습니다. 유의한 차이가 없다는 결과를 동등이나 비열등으로 해석하지 않으며, 95% 신뢰구간의 하한은 자료가 배제하지 못한 열세의 최대 크기로 읽습니다. 차이가 없음을 예측한 가설은 "지지"가 아니라 "기각되지 않음"으로 판정합니다. 이 저장소의 스크립트는 차이·신뢰구간·p만 내고, 판정은 원고가 합니다.
- **비용의 범위.** `cost.py`와 `scripts/measure_query_llm.py`가 다루는 비용은 생성형 LLM 비용(호출 수, 토큰, GPU-시간)이며 조직의 총운영비용이 아닙니다(원고 부록 D <표 61>). 증류 사전의 문서 추가 비용 0은 사전을 갱신하지 않고 재사용한다는 가정에서의 값입니다.
- **문항 대응.** `questions_anchored.json`(admin full)과 `questions_admin_hard.json`(admin hard)에는 서로를 가리키는 ID가 없어, 문항 ID를 뺀 나머지 필드가 모두 같은 문항을 짝지었습니다. 103문항이 모두 하나씩 대응합니다.

### 원고 판과 표 번호

이 안내문의 머리말·1~3절·11절과 `analysis/`의 스크립트는 원고 42단계(2026-12-16) 번호(<표 1>~<표 55>, 부록 A~D, 가설 H1~H4. 41단계와 다른 번호는 <표 35>·<표 36>뿐이고 스크립트는 이 두 표를 가리키지 않으므로, 머리글에 41단계로 적힌 번호도 그대로 맞음)이고, 4~10절은 쓴 때의 번호(대부분 34단계, 10절은 39단계)입니다. 이전 판의 원고나 이 저장소의 이전 커밋과 견줄 때는 다음을 참고하세요.

| 원고 판 | 바뀐 것 | 이 저장소 |
|:--|:--|:--|
| 29·30단계 (2026-11-21) | 분량을 줄이며 표 번호를 <표 1>~<표 83>, 부록을 A~E로 다시 매김 (아래 표) | 2026-11-22 커밋부터 30단계 번호 |
| 32단계 (2026-12-08) | 부록 E 제4절에 관계 그래프 구현 설정의 민감도 표 둘(당시 <표 84>·<표 85>, 34단계에서 앞의 표는 원고에서 빠지고 뒤의 표는 <표 63>)을 더함. 앞 번호는 그대로 | 8절의 (가)~(라) 표 |
| 33단계 (2026-12-10) | 금융·법률 문서와 판례를 더함. 제4장 제6절에 새 <표 40>~<표 47>, 종합은 제7절 <표 48>, 새 부록 F(<표 94>~<표 98>). 옛 <표 40>~<표 85>가 <표 48>~<표 93>이 됨(40번 아래는 그대로). 가설이 넷이 되어 옛 H5(문단 가중 계수)가 H4, 옛 H4(관계 그래프의 비용-효과)는 가설에서 내려 "비용 분석" | 9절. 파일 이름 `analysis/h5_tests.py`는 원고가 그 이름으로 가리키므로 그대로 둠 |
| 35~38단계 (2026-12-10~11) | 표 번호와 부록 글자는 그대로 | — |
| 39단계 (2026-12-12) | 행정문서 다중 도약을 원고 전체에서 새 집합(312·87문항, 한 스레드 값)으로 바꿈. 부록 B(예비실험 상세)와 부록 A 제1~3절을 빼 부록을 A~D(옛 C·D·E → B·C·D), 부록 A의 옛 제4~6절을 제1~3절로, 표를 <표 1>~<표 55>로 다시 매김: 34단계 <표 40>·<표 41> → <표 37>·<표 38>, <표 44>~<표 47> → <표 39>~<표 42>, <표 54>~<표 66> → <표 43>~<표 55>(36번 아래는 그대로), <표 37>·<표 38>·<표 39>·<표 42>·<표 43>·<표 48>~<표 53>은 빠짐(1절 "원고에서 빠진 표") | 2026-12-12 커밋(10절) |
| 40단계 (2026-12-13) | 표 번호는 그대로. 39단계 값의 검산 반영 | — |
| 41단계 (2026-12-14) | LinearRAG 연결 규칙 보정(값만 바뀜)과 가설 재구성: H2 = compsp + 조각 몫 나눔, H4 = 실질적 차이만큼 낮지 않음(새 <표 26>), 문단 가중 계수는 부록 A 제4절 탐색 분석, RQ3 = 방식 선택표(새 <표 34>). 39·40단계 <표 26> → 부록 A <표 41>, <표 33> → 부록 A <표 42>, <표 34> → <표 33>, 부록 A <표 42> → <표 40>, 부록 A <표 40>·<표 41>은 빠짐(부록 A 제3절 본문). 나머지 번호는 그대로 | 2026-12-14 커밋(11절) |
| 42단계 (2026-12-16) | 표 번호는 <표 1>~<표 55> 그대로. 제5장에 새 <표 35>(도입 의사결정 틀)가 들어가 41단계 <표 35> → <표 36>이 되고 41단계 <표 36>은 빠짐. 부록 C <표 51>에 11행을 더함. 결과 값은 그대로, 논문 제목이 바뀜 | 2026-12-16 커밋(`analysis/contain_check.py` 추가) |
| 34단계 (2026-12-10) | 분량을 줄이며 표 32개와 선행연구 상세 부록을 원고에서 빼 이 저장소로 옮기고, 표를 <표 1>~<표 66>, 부록을 A~E로 다시 매김(옛 부록 B~F가 A~E). 옛 부록 B의 절은 여섯으로 합침(옛 1~4절 → 1절, 5 → 2, 7 → 3, 6·8 → 4, 9 → 5, 10 → 6). 제4장 제3절 4·5항이 4항, 제4절 다섯 항이 세 항, 제5절 2~5항이 2항이 됨 | 1절의 "원고에서 빠진 표", `docs/literature_details.md` |

29·30단계에서 옮긴 표는 다음과 같습니다(34단계 번호).

| 28단계까지의 원고 | 30단계 이후 원고 (34단계 번호) | 이 저장소 |
|:--|:--|:--|
| 부록 B 통합 결과표 (전체 시스템의 성능) | 싣지 않음. 제4장 제1절이 저장소를 가리킴 | `RESULTS.md` (`analysis/integrated_table.py`) |
| 부록 F 문단 가중 계수 스윕의 계수별 R@5 표 3개 | 싣지 않음. 제3장 제3절이 저장소를 가리킴 | `python analysis/pnw_sweep.py`의 계열별 표, 2026-12-12부터 `results/track_02/pnw_sweep_admin2_seq1/`·`pnw_sweep_seq1/`(한 스레드 계수 시험) |
| 부록 E의 구현 파일 해시 표, 데이터 체크섬 표 | 싣지 않음. 부록 C 5절(39단계: 부록 B 5절)이 저장소를 가리킴 | 아래 "구현 파일 해시와 데이터 체크섬", `data/admin_ko/CHECKSUMS.json` |
| 부록 C 보조 실험, 부록 D 예비실험 상세, 부록 E 비용 원자료와 재현 정보 | 부록 A, 부록 B, 부록 C | — |
| (없음) | 부록 D 보완 분석 | `analysis/supplementary_analysis.py` |
| 제4장 제5절의 검색 조정 보조 결과 표 3개 | 부록 A 6절 <표 45>~<표 47> (39단계: 부록 A 3절 <표 40>~<표 42>) | `analysis/hypothesis_tests.py`, `analysis/hypothesis_revision_tests.py` |

## 8. HippoRAG2 질의 단계를 원 저장소 방식에 맞춰 다시 냄 (2026-12-05~07)

> **옛 집합 기준의 기록.** 이 절의 admin full·hard 값과 그 집합의 파일은 옛 행정문서 다중 도약 집합(279·103문항, hard2k) 기준이며, 그 자료는 2026-12-12에 저장소에서 뺐습니다(git 이력 d33fc60 까지). 새 집합의 값은 1절의 스크립트가 내고, 바뀐 점은 [10절](#10-행정문서-다중-도약을-새-집합으로-바꿈-2026-12-12-원고-39단계)에 있습니다. 표 번호는 그 절을 쓴 때의 번호입니다(39단계와의 대응은 7절 끝).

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
- 가설 검정 표(`hypothesis_tests.py`, `hypothesis_revision_tests.py`, `explore_compsp.py`, `supplementary_analysis.py`, `cost.py`)의 HippoRAG2 대비 행은 새 값으로 계산됩니다. 원고 32단계(2026-12-08)에 반영되었습니다.
- 줄인 코퍼스의 hard(admin hard2k)도 31B 그래프 결과를 같은 방식으로 다시 낸 `graphrag-org-fix_admin_hard2k`로 바꿨습니다(2026-12-10). R@5 0.524 → 0.553, 그래프 경로로 검색한 질의 80 → 92문항(103문항 중)이고, 원고 32단계의 hard2k 서술(제3장 제3절, 제4장 제3절, 제5장 한계)이 이 값입니다. 이전 폴더 `graphrag-org_admin_hard2k`도 그대로 둡니다. 같은 서술의 통계 사전 R@5 0.660(68/103)은 `results/track_02/linearrag-new-gazcomp_admin_hard2k/predictions.json`에서 센 값입니다(이 폴더의 `eval.json`에는 R@5 칸이 없습니다).
- `scripts/bridge_strata.py`(연결어 보유 층별 비교, 원고 제4장 제3절 4항과 부록 A <표 39>)의 HippoRAG2 결과 폴더도 `graphrag-org-fix`로 바꿨습니다(2026-12-10).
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
- 이 두 가지를 바꿔 admin 세 집합을 다시 재 보았습니다(wiki_ko는 (나)만. 결과 폴더는 넣지 않았습니다). 조건은 (가) 이 저장소의 값, (나) 유사어 간선은 그대로 두고 사실 간선만 1배, (다) 유사어 간선까지 원 규칙으로 맞춘 `d437bfb` 재현, (라) 유사어 간선까지 원 규칙으로 맞춘 `d5c8329` 재현입니다.

| 그래프 | 집합 | (가) 정답률 / R@5 | (나) | (다) | (라) |
|:--|:--|:--|:--|:--|:--|
| 31B | wiki_ko | 0.800 | 0.804 | — | — |
| 31B | full | 0.667 / 0.584 | 0.685 / 0.599 | 0.652 / 0.566 | 0.659 / 0.566 |
| 31B | hard | 0.252 / 0.214 | 0.291 / 0.262 | 0.214 / 0.184 | 0.252 / 0.194 |
| 31B | single | 0.940 / 0.933 | 0.937 / 0.930 | 0.933 / 0.927 | 0.933 / 0.923 |
| 4B | wiki_ko | 0.784 | 0.782 | — | — |
| 4B | full | 0.659 / 0.556 | 0.677 / 0.570 | 0.656 / 0.548 | 0.659 / 0.548 |
| 4B | hard | 0.272 / 0.214 | 0.311 / 0.272 | 0.291 / 0.204 | 0.291 / 0.233 |
| 4B | single | 0.937 / 0.937 | 0.927 / 0.927 | 0.930 / 0.937 | 0.923 / 0.933 |

- wiki_ko는 R@5를 낼 수 없고 (나)만 재 보았습니다. 이 표는 원고 33단계의 부록 E <표 92>와 같은 값이며, 34단계에서 그 표가 원고에서 빠져 부록 D 제4절에는 31B 그래프의 admin full·hard 값만 문장으로 남았습니다.
- 그래프 행 자체의 정답률은 (가)와 나머지 조건 사이에 유의한 차이가 없습니다(정확 McNemar 양측, 20개 비교 모두 p ≥ 0.125. wiki_ko의 두 비교는 p = 0.48, 0.77).
- LinearRAG와의 짝 검정에서 조건에 따라 유의성이 달라지는 칸이 있습니다. LLM을 쓰지 않는 구성(comp, 통계 사전)이 hard에서 31B 그래프보다 높다는 결과는 (가)·(다)·(라)에서 유의하고(정답률 p = 0.0009~0.029) (나)에서만 유의하지 않습니다(p = 0.099~0.17). 4B 그래프에 대해서는 hard 정답률 차이가 (가)의 통계 사전에서만 유의합니다(p = 0.043). 증류 사전과 compsp가 hard에서 두 그래프보다 높다는 결과는 네 조건 모두에서 유의합니다(정답률 p ≤ 0.043).

## 9. 금융·법률 문서와 판례 (2026-12-10, 원고 33단계)

> 이 절의 표 번호는 원고 34단계 번호입니다. 39단계에서 부록 E가 부록 D, <표 64>~<표 66>이 <표 53>~<표 55>가 되었고 제4장의 <표 27>~<표 34>는 그대로입니다. 행정문서 열이 들어가는 스크립트(`corpora_h4.py`, `corpora_tables.py`의 행정문서 블록, `four_corpora.py`, `corpora_ch5.py`, `law_gain_compare.py`, `scripts/corpus_signals/`)는 2026-12-12부터 행정문서 다중 도약의 새 집합을 읽습니다(10절).

원고 제4장 제6절(<표 27>~<표 33>, 6항의 문장), 제7절(<표 34>), 부록 E(<표 64>~<표 66>, 제2절의 문장)의 근거입니다. 33단계의 <표 47>, 부록 F <표 95>·<표 96>은 34단계에서 원고에서 빠졌고 값은 아래 스크립트가 냅니다(1절의 "원고에서 빠진 표"). 행정문서와 같은 11개 시스템(10개 비교 시스템 + compsp)을 같은 설정으로 두 코퍼스에 적용했습니다. 원고가 쓰지 않은 실험(판례의 처음 다중 도약 424문항, 흔한 낱말 출발 무게 조정 등 탐색 조건, 필터를 뺀 그래프 등)은 넣지 않았습니다.

| 코퍼스 | 원천 | 검색 코퍼스 | 평가 집합 |
|:--|:--|:--|:--|
| 금융·법률 문서 `finlaw_ko` | AI 허브 「금융, 법률 문서 기계독해 데이터」(데이터셋 번호 71610)의 라벨링 데이터 | single: 정답 300 + 방해 10,000 = 10,300문단, full·hard: 정답 598 + 방해 10,000 = 10,598문단 (방해 문단은 원천에서 무작위, 시드 42) | finlaw single 300 (AI 허브 원 질문), finlaw full 303 (Claude가 원 질문 두 개를 이어 쓴 다중 도약), finlaw hard 104 (full 가운데 Vanilla RAG 상위 5에 문단 B가 없는 문항) |
| 판례 `law_ko` | AI 허브 「생성형AI 법률/규정 텍스트 분석 데이터 (고도화) - 상황에 따른 판례 데이터」(데이터셋 번호 71723)의 민사 판례 15,286건 | 판결요지가 있고 판시사항 + 판결요지가 200~2,000자인 판례 11,364건 전부. 본문 = 사건 표시 한 줄(법원, 선고일, 사건번호, 사건명) + 판시사항 + 판결요지 + 참조판례 | law single 300 (AI 허브 상황형 질의응답), law multi 422 (Claude가 참조판례 인용 쌍으로 쓴 다중 도약), law hard 260 |

**판례 hard의 정의.** law hard는 다른 코퍼스와 같은 정의로, law multi 가운데 Vanilla RAG 상위 5개에 판례 B(`docs[1]`)가 없는 260문항입니다(`data/law_ko/questions_law_hard_ids.json`, 만드는 스크립트 `scripts/law/make_law_hard.py`). 모든 law hard 값은 `law_multi` 결과 폴더에서 이 목록으로 잘라 냅니다. 실험 중에는 Vanilla RAG가 두 판례를 다 찾지 못한 280문항(실험 쪽 이름 `law_multi_hard`)도 만들었지만 원고는 쓰지 않으므로 넣지 않았고, 이 저장소의 데이터 불러오기 이름 `law_multi_hard`는 260문항을 가리킵니다(`src/track_02/common/datasets.py`).

**저장소에 든 것.**

| 위치 | 내용 |
|:--|:--|
| `data/finlaw_ko/` | 문단 ID 목록(`corpus_ids/multi.json`, `single.json`: AI 허브 context_id와 문서 ID), 다중 도약 질의(`questions_multi151_full.json`, `questions_multi151_hard.json`. `hop1`·`hop2`는 원 질문 ID와 문서 ID만), 단일 도약 ID 목록(`questions_single151_ids.json`), 통계 사전 34,278개(`glossary.json`), 4B·31B 증류 사전(`glossary_llm4b_{single,full}.json`, `glossary_llm_{single,full}.json`), 체크섬(`CHECKSUMS.json`) |
| `data/law_ko/` | 판례 ID 목록(`corpus_ids.json`: 판례일련번호), 다중 도약 질의(`questions_law_multi.json`), hard ID 목록, 단일 도약 ID 목록(`questions_law_single_ids.json`: 질의응답 ID, 정답 판례, 답 유형, 선택 단계, 문서 없이 맞힌 문항 표시, 선택 때의 점검 결과), 통계 사전 5,766개(`glossary.json`), 4B·31B 증류 사전(`glossary_llm4b.json`, `glossary_llm.json`), 사건 부호 51가지(`case_codes.json`), 부록 E <표 65>의 법적 판단을 묻는 203문항(`natural_multi_ids.json`), 체크섬 |
| `results/track_02/{시스템}_{finlaw_single,finlaw_full,finlaw_hard}/` | 11개 시스템 × 3개 집합 = 33개 결과 폴더 |
| `results/track_02/{시스템}_{law_single,law_multi}/` | 11개 시스템과 사건번호를 지운 대조 그래프 2개(`graphrag-31bnocase-fix`, `graphrag-4bnocase-fix`) × 2개 집합 = 26개 결과 폴더 |
| `results/track_02/p1_retrieval/law_linearrag-explore-{compcase,compspcase}_{law_single,law_multi}.json` | 사건번호 규칙을 더한 두 조건(comp + 사건번호, compsp + 사건번호)의 검색 결과. 답 생성을 하지 않았다 |
| `results/track_02/pnw_sweep_finlaw/`, `pnw_sweep_law/` | 문단 가중 계수 11단계 시험의 문항별 상위 5개 (8개 계열 × 집합. 판례 hard는 다중 도약 파일에서 잘라 쓴다) |
| `results/track_02/index_usage/` | 추출 호출마다의 단계·토큰·시간(`*_openie_usage_{4b,31b}.jsonl`), 관계 그래프 구축 시간, LinearRAG 색인 시간 |
| `analysis/systems_corpora.csv` | 시스템 이름, 결과 폴더, 사용한 사전 |

판정은 행정문서와 같이 gpt-4o(`gpt-4o-2024-08-06`)로 했고, 응답 생성 조건도 10개 비교 시스템과 같습니다(gemma-4-31B-it, `QA_SYS`, 출력 한도 2,000, temperature 0). law single의 정답은 문장형 설명이라 Contain을 쓰지 않습니다.

### ① 표 재생성

```bash
cd analysis
python corpora_tables.py       # <표 27>·<표 28> 시스템별 성능, <표 29>~<표 32> H1·H2 (가)·(나)·H3 (가)와 증류 사전 대 그래프, 제6절 4항의 (나) 비교
python corpora_h4.py           # <표 33>, 금융·법률 문서와 판례의 계열별 판정(부록 E 제2절, 원고에서 빠진 표 둘): 세 코퍼스(행정문서, 금융·법률 문서, 판례)의 문단 가중 계수 판정(H4)을 같은 규칙으로
python four_corpora.py         # 밀집 검색 대비 새로 맞힘/잃음 (네 코퍼스, 제4장 제6절 6항, 원고에서 빠진 표)
python corpora_misc.py         # 제6절 1항의 문단 B 검색 여부별 정답률(finlaw full), 제6절 2항과 본문의 p값
python corpora_ch5.py          # 제6절 4항의 구축 모델 규모(31B 대 4B), 제5장의 일곱 집합 격차
python law_natural_subsets.py  # 부록 E <표 65> 판례 다중 도약 질의의 두 부분집합
python law_gain_compare.py     # 제6절 4항 끝 문단: 관계 그래프 이득의 코퍼스 사이 비교(판례 다중 도약 대 행정문서 full. 새 집합 −10.9%p p = .005, −7.3%p p = .049; 옛 집합 −0.2%p p = .95, +0.6%p p = .87)
python corpora_index_usage.py  # 부록 E <표 66> 색인 사용량과 처리 시간, 판례의 같은 값
```

- 원고의 표 값은 원고 쪽 스크립트에서 나왔고, 위 스크립트는 그것을 저장소의 결과 폴더를 읽도록 옮긴 것입니다(공용 경로와 검정 함수는 `corpora_common.py`). `corpora_tables.py`·`corpora_h4.py`의 출력은 원고 쪽 출력 파일과, `four_corpora.py`·`corpora_misc.py`·`corpora_ch5.py`·`law_natural_subsets.py`의 출력은 원고 쪽 스크립트의 실행 출력과 글자까지 같습니다(2026-12-10 대조).
- 부록 E <표 64>(평가 집합의 단계별 문항 수)는 질의 구성 기록의 값입니다. finlaw full: 후보 45,638짝 → 판정 대상 2,500짝 → 합성 431 → 같은 원 질의 재사용 제외 427 → 문서 없이 맞힌 문항 제외 314 → 연결어 노출 제외 303. law multi: 씨앗 712쌍 → 작성·규칙 검증 661 → 문서 없이 또는 판례 A만으로 맞힌 문항(238)과 형식 탈락(1) 제외 422. law single: 질의응답 20,160 → 관련 판례가 코퍼스 안의 한 건인 질의 966 → 300(문서 없이는 틀리는 질의 261 + 나머지 39).
- 금융·법률 문서의 F1~F3 판정(실험 쪽 기록)은 `scripts/finlaw/f5_results.py`, `f6_h5.py`가 냈으며 값은 위 표 스크립트의 출력과 같습니다. 두 스크립트는 공개하지 않은 응답 파일(`results/track_02/p1_answers/`)을 읽어 결과 폴더를 만들므로 이 저장소에서는 참고용입니다(판례의 `scripts/law/l5_results.py`도 같음).

### ② 검색 재실행 (AI 허브 원천 필요)

1. AI 허브에서 두 데이터셋을 신청해 내려받고 아래 위치에 둡니다(국외 이용 조건은 "2. 검색 재실행"의 admin과 같습니다). 금융·법률 문서는 라벨링 데이터 10개만, 판례는 원천 데이터 두 개와 질의응답 묶음(`Other.zip`)을 씁니다.

   | 경로 | 바이트 | MD5 |
   |:--|--:|:--|
   | `data/finlaw_ko/raw/01-1.정식개방데이터/Training/02.라벨링데이터/TL_1.정답경계 추출형.zip` | 24,601,258 | `f3e5a60017b119de10c87edb624634ed` |
   | `…/Training/02.라벨링데이터/TL_2.YesNo 단문형.zip` | 8,072,296 | `be5e4282f42b6eb90ea7dc5819bf56da` |
   | `…/Training/02.라벨링데이터/TL_3.Table 정답 추출형.zip` | 9,349,678 | `124ebcec6f6ad7d43c6b5c63aecedcbc` |
   | `…/Training/02.라벨링데이터/TL_4.다지선다형.zip` | 8,509,343 | `a78a386e7cee68aa1789453fadd29a5f` |
   | `…/Training/02.라벨링데이터/TL_5.절차(방법)형.zip` | 17,295,941 | `d60791f913e03e7d4d6181cfa0f4b399` |
   | `…/Validation/02.라벨링데이터/VL_1.정답경계 추출형.zip` | 3,427,704 | `e848b5f845dee4f0b2ac1ef63e02821a` |
   | `…/Validation/02.라벨링데이터/VL_2.YesNo 단문형.zip` | 978,760 | `ce50426c799bcc8cbe79f747cbb5f068` |
   | `…/Validation/02.라벨링데이터/VL_3.Table 정답 추출형.zip` | 1,121,639 | `35cc709e96866386f8b57020fe88a186` |
   | `…/Validation/02.라벨링데이터/VL_4.다지선다형.zip` | 1,184,198 | `fa6bbefe0b83c242cd9033f031f45040` |
   | `…/Validation/02.라벨링데이터/VL_5.절차(방법)형.zip` | 2,690,539 | `baeb0adb2b7a21107a0b8ae099b4fcfe` |
   | `data/law_ko/raw/TS_1_판례_01_민사.zip` | 45,851,351 | `6fead96ef2f1c62088c72c4aa9610c03` |
   | `data/law_ko/raw/VS_1_판례_01_민사.zip` | 8,088,842 | `3c33b1765ee2074cac0b5c9a6bd86d8a` |
   | `data/law_ko/raw/Other.zip` | 17,958,801 | `05986fbeca7302b367fa782498f56878` |

2. ID 목록으로 코퍼스와 원 질문을 복원합니다. 끝에 "모두 일치"가 나와야 합니다.

   ```bash
   python scripts/build_corpora_from_ids.py      # finlaw: corpus_{multi,single}151.json, questions_single151.json / law: chunks_law.json, questions_law_single.json
   ```

   금융·법률 다중 도약의 `hop1`·`hop2` 원 질문 문장은 `questions_multi151_{full,hard}_with_hops.json`에 채워 따로 씁니다(저장소의 질의 파일은 그대로 둡니다). 복원한 파일은 `.gitignore`에 들어 있습니다.

3. 색인과 검색 (bge-m3, GPU 권장. 색인 캐시는 `cache/track_02/`):

   | 순서 | 금융·법률 문서 | 판례 |
   |:--|:--|:--|
   | LLM 없는 색인 (nnp·noun·comp·compsp, Vanilla RAG 문서 임베딩. 판례는 이 단계 뒤에 아래 hard 단계를 먼저) | `python scripts/finlaw/f1_index_nollm.py finlaw_full` (그리고 `finlaw_single`) | `python scripts/law/l1_index_nollm.py` |
   | 통계 사전과 그 색인 | `python scripts/finlaw/f1_glossary.py pmi` → `python scripts/finlaw/f1_index_gaz.py finlaw_full pmi` (그리고 `finlaw_single`) | `python scripts/law/l1_glossary.py pmi` → `python scripts/law/l1_index_gaz.py pmi` |
   | 증류 사전의 색인 (저장소의 사전 사용) | `python scripts/finlaw/f1_index_gaz.py <집합> llm4b`, `… llm31b` | `python scripts/law/l1_index_gaz.py llm4b`, `… llm31b` |
   | 검색 (LLM 없는 시스템) | `python scripts/finlaw/f2_retrieve_nollm.py finlaw_full` (그리고 `finlaw_single`) | `python scripts/law/l2_retrieve_nollm.py --multi` (그리고 인자 없이: 단일 도약) |
   | 사건번호 규칙 두 조건 (판례) | — | `python scripts/law/l3_explore.py B`, `… B --multi` (comp + 사건번호, 단일 도약·다중 도약), `python scripts/law/l10_compspcase.py` (compsp + 사건번호) |
   | 문단 가중 계수 11단계 시험 | `python scripts/finlaw/f4_pnw_sweep.py <계열> <집합>` → `python scripts/finlaw/f6_h5.py` | `python scripts/law/l4_pnw_sweep.py` (comp·comp + PRF), `python scripts/law/l11_pnw_sweep8.py <계열>` (나머지 여섯) → `python scripts/law/l12_h5.py` |
   | Vanilla RAG 다중 도약 검색과 hard ID 목록 (판례) | — | `python scripts/law/make_law_hard.py --retrieve` (다중 도약을 검색하고 hard를 다시 세어 저장소의 목록과 대조. 단일 도약의 Vanilla RAG는 `l2_retrieve_nollm.py`가 함께 검색) |

   검색 결과는 `results/track_02/p1_retrieval/`에 씁니다. 판례 스크립트는 `law_multi`를 검색한 뒤 `law_multi_hard`(이 저장소에서는 260문항)로 잘라 씁니다.

- 문서 통계(고유명사 비율·흔한 엔티티 수·드문 엔티티 비율과 연결어·질의 통계, 원고 제4장 제6절 6항. 앞의 셋은 33단계 <표 47>에 있었고 34단계에서 원고에서 빠진 표)는 본문과 색인 캐시가 필요합니다: `python scripts/corpus_signals/corpus_signals.py`, `compare_corpora.py stats|systems|index|qent|sweep`, `compare_mech.py`, `compare_tilt.py`(원고 쪽 스크립트를 경로만 바꿔 옮김. 행정문서는 "2. 검색 재실행"의 복원 파일을 씁니다). 원고 제4장 제6절 6항과 제5장 제2절의 "연결어가 두 정답 문단 모두에서 31B 관계 그래프의 노드인 질의"(새 집합의 행정문서 59% = 185/312, 금융·법률 문서 64% = 194/303. 옛 집합의 행정문서는 19% = 54/279)와 hard에서 31B 그래프가 문단 B를 찾은 비율(행정문서 새 집합 노드이면 35% = 17/49, 아니면 18% = 7/38; 금융·법률 문서 41%·20%)은 **그래프 노드 기준**입니다. 곧 그래프 구축이 실제로 만드는 노드(개체명 목록 + 사실의 주어·목적어, 소문자·공백 한 칸으로 맞춤)로 셉니다. `compare_corpora.py index`와 `compare_mech.py`의 1)은 이 값과 함께 사실의 주어·목적어만 공백을 지우고 맞춘 값(두 문단 모두에서 잡힌 질의: 행정문서 새 집합 61% = 189/312, 금융·법률 문서 62% = 188/303; hard에서 문단 B를 찾은 비율: 행정문서 33%·19%, 금융·법률 문서 40%·21%)도 출력합니다(2026-12-11, 공유 문서 112절. 행정문서 값은 2026-12-12의 새 집합). 2026-12-12부터 행정문서는 새 집합의 코퍼스(`chunks_full2.json`)와 색인 캐시(`*_admin2_full`)를 읽습니다(10절).

### ③ 전체 재실행

| 단계 | 금융·법률 문서 | 판례 |
|:--|:--|:--|
| OpenIE (31B, 4B) | `python scripts/finlaw/f1_openie.py 31b` / `4b --base <4B 서버>` (두 코퍼스의 합 10,898문단에 한 번) → `python scripts/finlaw/f1_split_openie.py <31b\|4b>` | `python scripts/law/l1_openie.py 31b` / `4b --base <4B 서버>` |
| 관계 그래프 | `python scripts/finlaw/f1_graph.py <31b\|4b> <집합>` | `python scripts/law/l1_graph.py <31b\|4b>`, 사건번호를 지운 대조 그래프 `python scripts/law/l1_nocase.py <31b\|4b>` (31B·4B 추출의 사건번호 엔티티 집계는 `l1_casenum_check.py`) |
| 증류 사전 | `python scripts/finlaw/f1_glossary.py <llm4b\|llm31b> <집합>` | `python scripts/law/l1_glossary.py <llm4b\|llm31b>` |
| 그래프 검색 (31B 필터 서버) | `python scripts/finlaw/f2_retrieve_graph.py <org\|4b> <집합> --workers 8` | `python scripts/law/l2_retrieve_graph.py <org\|4b\|31bnocase\|4bnocase> [--multi] --workers 8` |
| 응답 생성·판정 | `python -m src.track_02.common.p1_gen_answers --groups N` → `python -m src.track_02.common.p1_judge --names <시스템…> --sets 'finlaw_*'` | `python -m src.track_02.common.p1_gen_answers --groups L` → `p1_judge … --sets law_single`, `'law_multi*'` |

- 4B 추출은 원격 vLLM 서버(gemma-4-E4B-it)를 `--base` 또는 환경변수 `OPENIE_4B_BASE`로, 31B는 `.env`의 `GEMMA_URL`을 씁니다. 추출 조건은 각 스크립트 머리말에 적었습니다.
- `p1_gen_answers --groups N`이나 `--groups L`을 다시 돌리면 그 묶음의 응답 파일을 모두 새로 쓰므로 기존 판정 필드가 지워집니다. 판정 뒤에는 다시 돌리지 않습니다.
- 실행 스크립트는 실험 때 쓴 그대로이며, 공개본에서 바꾼 곳은 각 파일 머리의 `[공개본]` 줄에 적었습니다(내부 서버 주소 삭제, 원천 위치, 계수 시험 결과 폴더를 `results/`로).

### 질의 구성 (참고)

질의는 Claude Code 하위 작업자(Claude Opus 5.5)가 작성하고 점검했으므로 그대로 다시 돌릴 수는 없습니다. 절차와 코드만 둡니다(행정문서 새 집합은 같은 방법이지만 절차만 3절에 적고 도구는 넣지 않았습니다). 본문이나 원 질문 문장이 든 중간 파일(후보 풀, 작업 묶음, 작성·점검 원본)은 넣지 않았고, 작업 지침의 예시 가운데 AI 허브 원 질문·정답 문장은 가렸습니다.

| 집합 | 위치 | 내용 |
|:--|:--|:--|
| finlaw full·hard·single | `scripts/question_construction/finlaw/` | 후보 짝 만들기(`build_pool.py`, `build_full.py`), 작업 지침(`guide_compose.md`, `guide_full.md`), 점검·병합(`check_pilot.py`, `check_full.py`), 연결어 규칙 집계(`bridge_rules.py`), 단계별 수(`final_stats.py`) |
| law multi | `scripts/question_construction/law_multi/`, `scripts/law/l0_build.py` | 씨앗(인용 쌍) 만들기(`l0_build.py`), 규칙 검증과 점검(`q_v2.py`, `check_mine.py`), 병합(`merge_mine.py`), 작성·점검 지침(`writer_guide.md`, `checker_guide.md`) |
| law single | `scripts/law/l0_single_survey.py`, `l0_single_haiku.py`, `l0_single_select2.py` | 후보 추리기, Claude Haiku 5.5로 문서 없이·판례를 주고 답해 보기(`.env`의 `ANTHROPIC_KEY`), 선택 |

### 한계

- **질의를 사람이 검수하지 않았습니다.** finlaw full과 law multi의 질의, 짝의 판정, 점검은 모두 LLM(Claude Opus 5.5, law single 선택의 점검은 Claude Haiku 5.5)이 했습니다. 두 모델은 비교하는 시스템에 쓰이지 않습니다. finlaw full의 정답과 근거 사실은 원 데이터에서 사람이 단 것입니다.
- **판례 다중 도약 질의의 한계(원고 제3장 제2절 3항).** law multi는 형식상 두 판례가 있어야 답할 수 있지만 그래프 탐색의 필요를 재는 자료로는 약합니다. 판례는 대개 같은 법리를 따르려고 다른 판례를 인용하므로 그 법리는 인용한 판례 A에도 적혀 있고, 판례 B에만 있는 내용은 인용 이유와 무관한 사안의 사실인 경우가 많습니다(422문항 가운데 선례 사안의 사실을 묻는 질의 219문항, 부록 E <표 65>). 원천 데이터의 사람이 쓴 질의에도 코퍼스의 판례 두 건을 함께 드는 질의는 없었습니다. 원고는 판례에서 law single을 주된 근거로 삼고 law multi와 law hard를 보조로 읽습니다.
- **판례 본문의 꼴.** 본문에 사건 표시 줄과 참조판례 줄을 넣었고(판례가 사건번호로 서로를 가리키게 하려는 설계), 참조조문은 넣지 않았습니다. 구분 꼬리표(`[판시사항]` 등)는 모든 판례에 들어가 가장 흔한 엔티티가 되므로 뺐습니다.
- **사전의 구축 자료.** 통계 사전은 원천 전체(금융·법률은 원천 문단 전체, 판례는 민사 판례 15,286건)에서, 증류 사전은 검색 코퍼스 전체의 OpenIE 결과에서 행정문서와 같은 규칙으로 만들었습니다. 평가 집합의 정답 문서도 구축 자료에 들어 있습니다(행정문서와 같은 조건).

## 10. 행정문서 다중 도약을 새 집합으로 바꿈 (2026-12-12, 원고 39단계)

원고는 39단계에서 행정문서의 다중 도약 집합을 금융·법률 문서와 같은 방법으로 다시 만든 새 집합으로 바꾸었습니다. 원고의 "admin full"은 312문항(그 가운데 `bridge_required` 19문항은 연결어를 뺀 둘째 질의로 BM25(글자 2-gram) 검색했을 때 문단 B가 상위 5에 들지 않는, 연결어가 꼭 필요한 문항. 금융·법률 문서와 같은 정의), "admin hard"는 그 가운데 밀집 검색 상위 5에 문단 B가 없는 87문항이고, 코퍼스는 둘 다 11,072문서입니다. 실험 코드와 파일 이름은 `admin2_full`·`admin2_hard`이며, `analysis/`의 스크립트는 `admin_full`·`admin_hard`를 이 새 집합으로 읽습니다(`analysis/common.py`). 질의의 구성은 3절, 복원은 2절에 있습니다.

**값을 낸 방식.**

- LinearRAG 계열의 검색은 모두 질의를 하나씩 차례로 처리한 한 스레드 계산입니다(`scripts/admin2/a10_seq_main.py`, 작업자 1, 수치 라이브러리 스레드 4, bge-m3 GPU, 결과가 같은 속도 개선 `fast_pw`). 처음 20문항을 다시 돌려 확인했고, comp + 검색 조정은 세 번 돌려 312문항이 모두 같았습니다.
- 관계 그래프의 검색은 한 스레드로 다시 계산해도 처음 실행과 같아 처음 실행의 상위 5를 씁니다(질의 단계는 8절의 원본 방식). 필터를 통과한 사실이 없어 밀집 검색으로 넘어간 문항은 문항별 결과의 `mode`(`dense_fallback`)로 알 수 있습니다(31B 53문항, 4B 49문항).
- 응답은 10개 비교 시스템과 같은 조건(gemma-4-31B-it, `QA_SYS`, 출력 한도 2,000, temperature 0)이며 같은 (질의, 상위 5)의 응답은 다시 쓰고, 판정은 gpt-4o(`gpt-4o-2024-08-06` 지정)입니다(`a12_seq_answers.py`). 문항별 결과의 `judge_source`가 판정을 어디서 가져왔는지 적습니다.
- 문단 가중 계수 시험(H4)도 한 스레드로 다시 계산했습니다(`a11_seq_sweep.py`, admin single 포함). 같은 계산에서도 igraph의 개인화 페이지랭크가 호출마다 1e-16 정도 달라 점수가 거의 같은 문단의 순서가 뒤집힐 수 있어(계수 0 같은 칸), 다시 계산한 칸이 다르면 기록하고 PRF를 쓰지 않는 칸은 상대 점수 차이가 1e-9를 넘을 때만 멈추게 했습니다(각 파일의 `meta.recheck_first10`).

**여러 질의를 동시에 처리한 처음 실행과의 차이.** 처음 실행(작업자 4)의 LinearRAG 검색과 한 스레드 계산은 comp 4문항, comp + 검색 조정 21문항, 통계 사전 5문항, 4B 증류 사전 2문항, 31B 증류 사전 2문항의 상위 5가 달랐습니다(나머지 시스템 0). 동점 뒤집힘이 아닌 경우(한 스레드 점수의 상대 차이 1e-3~0.6, 한 스레드 749위였던 문단이 상위 5에 든 문항)도 있었고, 단계를 하나씩 떼어 다시 돌리면 차이가 재현되지 않아 원인을 확인하지 못했습니다. 원고와 이 저장소는 한 스레드 값만 씁니다. 가설 판정은 바뀌지 않았고, 비용 분석의 한 칸(4B 증류 사전 대 31B 그래프 full, p = 0.046 → 0.060)만 바뀌었습니다.

**다른 코퍼스의 한 스레드 점검**(`results/track_02/seq1_check/`, `a16_corpora_seq.py`, 답은 `a22_corpora_seq_answers.py`). wiki_ko·admin single·금융·법률 문서·판례의 LinearRAG 8개 시스템을 한 스레드로 다시 검색했습니다. 64개 시스템·집합 가운데 13문항의 상위 5가 바뀌었고, 바뀐 문항의 응답을 다시 생성해 판정해도 정답 판정과 R@5는 13문항 모두 같았습니다(Contain은 law2_203 한 문항만 0 → 1). 그래서 다른 코퍼스는 저장값을 그대로 둡니다. 각 파일은 문항별 상위 5(저장값과 다시 계산한 값)와 같은지 여부, 답 파일(`answers/`)은 바뀐 문항의 응답·판정입니다.

**저장소에 든 것.**

| 위치 | 내용 |
|:--|:--|
| `data/admin_ko/questions_admin2_{full,hard}.json` | 합성 질의(312·87). `hop1`·`hop2`는 원 질문 ID와 문단 ID만 |
| `data/admin_ko/corpus_ids/full2.json`, `CHECKSUMS.json` | 코퍼스 11,072문서의 ID 목록(문단 ID, 문서 ID, 역할 `gold`·`gold2`·`distractor`)과 정규화 MD5 |
| `data/admin_ko/glossary_{llm,llm4b}_full2.json` | 새 코퍼스의 31B·4B 증류 사전(통계 사전은 `glossary.json` 그대로) |
| `results/track_02/admin2_seq1/{폴더}_admin2_{full,hard}.json` | 문항별 결과(`question`, `answer`, `retrieved` 상위 5, `supporting`, `prediction`, `finish_reason`, `gpt4o`, `contain`, `r5`, `r5_text` 본문 기준 R@5, `judge_source`, 그래프는 `mode`). 10개 비교 시스템, compsp, compsp + dense0.5 + PRF(문장), 관계 그래프의 구현 설정 민감도(`graphrag-{org,4b}-{fix1x,syn437,syn5c8}`) |
| `results/track_02/admin2_seq1/*-sweepseq1-*`, `h4_peaks.json` | H4 확인용 정답률: 한 스레드 계수 시험의 full 최고 계수(comp 1.0, 4B 증류 사전 0.7)와 기본값 0.05(admin single 포함) |
| `results/track_02/p1_retrieval_seq1/` | 한 스레드 검색 결과(상위 5)와 처음 실행과 달라진 문항 목록(`diff_from_original`). comp + PRF(문서) 두 구성은 검색만 했다 |
| `results/track_02/pnw_sweep_admin2_seq1/`, `pnw_sweep_seq1/` | 문단 가중 계수 11단계 시험의 문항별 상위 5(8개 계열 × full·hard, admin single) |
| `results/track_02/seq1_check/` | 다른 코퍼스의 한 스레드 점검(위) |
| `results/track_02/query_llm_usage/admin2_*` | 질의 단계 31B 사용량(아래) |
| `scripts/admin2/` | 실행·집계 스크립트(아래). 실험 작업 폴더의 경로를 그대로 쓰므로 이 저장소에서 다시 돌리려면 복원 코퍼스와 색인 캐시가 필요하다 |

**스크립트.** 실행 순서대로 적습니다. `a0`~`a9`는 처음(4스레드) 실행과 그 점검, `a10` 이후가 원고 값을 낸 한 스레드 계산과 집계입니다. 돌리지 않은 `a19`(hard2k), `a21`(gazcompsp), `a25`(색인 변형), `a27`(hard2k 조건)은 넣지 않았습니다(원고에서 뺀 보조 실험).

| 스크립트 | 하는 일 |
|:--|:--|
| `a0_check.py` | 새 집합의 파일 점검 |
| `a1_openie.py`, `a1_graph.py` | 새 정답 문서 518개의 OpenIE(31B·4B)와 11,072문서의 관계 그래프 구축 |
| `a1_glossary.py`, `a1_index_gaz.py`, `a1_index_nollm.py` | 증류 사전 다시 만들기, LinearRAG 색인 |
| `a2_retrieve_graph.py`, `a2_retrieve_nollm.py`, `a4_pnw_sweep.py` | 처음 실행의 검색과 계수 시험(4스레드) |
| `a5_results.py`, `a6_h4.py`, `a7_seq_check.py`, `a8_seq_results.py`, `a9_aux_metrics.py` | 처음 실행의 집계, 한 스레드 재계산 점검과 그 집계, 보조 지표 |
| `a10_seq_main.py`, `a11_seq_sweep.py`, `a12_seq_answers.py` | 한 스레드 검색·계수 시험·답과 판정(원고 값) |
| `a13_query_usage.py` | 질의 단계 31B 사용량 측정 |
| `a14_results_seq1.py`, `a15_h4_seq1.py`, `a17_tables_seq1.py`, `a18_tables_seq1_more.py`, `a30_h4_confirm.py`, `a31_appendix_tables.py` | 원고 표의 집계(결과표, H4, 가설 비교, 연결어 보유율·동등 조건 비교, 기술 통계, 그래프 설정 민감도, comp 검색 조정 6개 구성) |
| `a16_corpora_seq.py`, `a22_corpora_seq_answers.py`, `a29_corpora_verdicts.py` | 다른 코퍼스 한 스레드 점검, 바뀐 문항의 답, 분석 스크립트 출력 비교 |
| `a20_graph_sens_export.py`, `a23_retrieval_variants.py` | 그래프 설정 민감도 검색 결과 옮기기, comp + PRF(문서) 두 구성의 검색 |
| `a24_diag_lock.py`, `a28_filter_diff.py` | 4스레드 차이의 단계별 재생 진단, 필터 재호출의 차이 점검 |
| `port31.py` | 31B 서버 두 대의 주소 선택(주소는 `.env`의 `GEMMA_URL`) |

**질의 단계 사용량**(`results/track_02/query_llm_usage/admin2_*`, 표본 50문항 = `random.Random(42).sample`, 31B).

| 단계 | 질의당 호출 | 입력 토큰(평균) | 출력 토큰(평균) | 시간(평균, 초) | 비고 |
|:--|--:|--:|--:|--:|:--|
| 필터, 31B 그래프 | 1 | 3,092 | 59.9 | 2.75 | 동시 1건. 상위 5가 저장값과 같음 49/50 |
| 필터, 4B 그래프 | 1 | 3,093 | 61.9 | 2.82 | 같음 49/50(필터는 그래프와 관계없이 31B) |
| 응답 생성 | 1 | 2,097~2,176 | 215~244 | 14.1~14.9 | 동시 16건(서버 두 대). 시간은 동시 요청 아래의 값이라 필터와 견줄 수 없음. 응답이 저장값과 글자까지 같음 40~48/50 |

필터 측정에서 상위 5가 달랐던 문항은 같은 입력(후보 사실 50문항 모두 같음)에 31B 필터의 응답이 호출마다 달라서입니다(`a28_filter_diff.py`). 동시 1건으로 시작했다 멈춘 응답 생성 측정의 기록은 넣지 않았습니다.

**관계 그래프 구현 설정 민감도**(원고 부록 C 제4절 <표 52>). 8절의 네 조건을 새 집합에서 다시 쟀습니다(필터 결과는 본문 검색의 것을 다시 써 31B 필터 호출 없음). `python analysis/supplementary_analysis.py`의 5절이 네 조건의 그래프 성능, 주요 비교, 그래프가 들어간 비교 48개의 판정이 조건마다 같은지(44개 같음)를 냅니다. 핵심 비교 comp 대 31B 그래프(full)는 네 조건 모두 31B 그래프가 유의하게 높았고(정답률 −9.9~−11.5%p, R@5 −15.4~−16.0%p), 4B 그래프는 본문 조건에서 가장 높았습니다(나머지 세 조건에서 full 정답률 2.2~3.8%p 유의하게 낮음).

**저장소에서 뺀 것**(커밋 d33fc60 까지의 git 이력에 있음).

- 옛 행정문서 다중 도약의 질의(`data/admin_ko/questions_anchored.json` 279문항, `questions_admin_hard.json` 103문항), 코퍼스 ID 목록(`corpus_ids/full.json`·`hard.json`·`hard2k.json`)과 그 체크섬, 옛 full·hard에만 쓴 사전(`glossary_llm_full.json`, `glossary_llm4b_full.json`, `glossary_llmner_full.json`, `glossary_llm4bner_full.json`, hard2k용 `glossary_llm.json`·`glossary_llm_ner.json`)
- 옛 full·hard·hard2k의 결과 폴더(41개 시스템, 탐색 조건 10개, 이전 구현의 그래프, hard2k 5개)
- 옛 4스레드 계수 시험(`results/track_02/pnw_sweep/`)과 그 확인용 결과 폴더(`*-sweep-pnw*`, admin single 포함. 한 스레드 계수 시험으로 대체)
- 옛 질의 단계 측정(`query_llm_usage/summary.json`·`calls.jsonl`·`filter_orig_*`)과 측정 스크립트 `scripts/measure_query_llm.py`
- 옛 연결어 보유 층별 비교(`scripts/bridge_strata.py`와 `results/track_02/bridge_strata/`)
- 예비실험(240문항·49문항): 자료는 처음부터 넣지 않았고, 체크섬 표의 줄만 뺐습니다

## 11. LinearRAG 연결 규칙 보정 (2026-12-14, 원고 41단계)

**무엇이 문제였나.** LinearRAG 재구현(`src/track_02/linearrag/engine.py`)은 원 저장소처럼 문서–엔티티 끈을 본문에서 엔티티 글자를 세어 정했습니다(0번이면 끈이 없음). 그런데 연속 명사를 붙인 엔티티(comp 계열, 예: '영화감독')는 본문에 띄어 쓰여 있으면('영화 감독') 글자 대조에 실패해 자기 문단과의 끈을 잃었습니다. 추출한 언급 가운데 끈을 잃은 비율은 wiki_ko comp 39.6%, 행정문서 comp 29.5%, compsp 24.2%·20.0%였고, nnp·noun은 0.4% 아래였습니다(`results/track_02/linkfix/graph_connectivity_two_rules.csv`).

**보정 규칙.** 엔진은 고치지 않고 덧씌웁니다(`scripts/linkfix/link_exact.py`).
- 대응: 문서와 엔티티는 그 문서의 추출 기록에 그 엔티티가 있을 때만 잇습니다. 문장도 그 문장의 추출 기록으로 판단합니다.
- 횟수: 원래처럼 본문에서 글자 수를 세고, 0번이면 공백을 지운 글자로, 그래도 0번이면 1로 둡니다.
- 적용하는 곳: 그래프의 문서–엔티티 끈, 활성 엔티티의 문단 점수, PRF(문장)의 문장 고르기. 질의 엔티티를 그래프 엔티티에 잇는 단계와 엔티티–문장 전파는 원래 그대로입니다.

**다시 낸 것.** LinearRAG 결과를 모두 보정 규칙으로 다시 검색했습니다(질의를 하나씩 처리한 한 스레드 계산). 답이 있는 행은 31B 답(QA_SYS, 출력 한도 2,000, temperature 0)과 gpt-4o-2024-08-06 판정을 다시 만들었고, (질문, 상위 5)가 같은 답은 그대로 썼습니다.
- 응답까지: wiki_ko·admin single·admin full·admin hard·금융·법률 문서·판례의 LinearRAG 비교 시스템 7개(nnp, noun, comp, gazcomp(PMI), 4B·31B 증류 사전, comp + dense0.5 + PRF(문장)), 탐색 행 compsp·compsp + dense0.5 + PRF(문장)·gazcompsp 셋
- 검색만: comp 검색 조정 다섯 구성(admin single·full·hard), 판례 사건번호 두 조건, 계수 11단계 시험(세 코퍼스, 8계열)
- 그대로: Vanilla RAG, HippoRAG2, dict, gazet(연결 규칙과 무관)

**지운 것**(공유 문서 138.3·139절). 보정 뒤 다시 내지 않은 행입니다. 모두 출력 한도 256의 참고 행이었고 원고 본문에 없습니다.
- 24개 시스템: compdict, gazcomp-sparse(PMI), 31B·4B 증류 NER 단독, kw 넷, 병합 사전 둘, 통계 사전·증류 사전의 검색 조정 열넷
- 탐색 5행: compsp +dense0.5, +dense1.0, +dense0.5 +PRF(문서), +dense1.0 +PRF(문서), +dense1.0 +PRF(문장)
- comp 검색 조정 다섯 구성(+dense0.5, +dense1.0, +PRF(문서) 둘, +dense1.0 +PRF(문장))은 행을 남기고 응답 칸만 지웠습니다. wiki_ko 결과 폴더는 빼고, admin single은 새 상위 5만 두고 `gpt4o`·`contain`을 `null`로 두었습니다.
- `analysis/systems.csv`의 번호는 41개 순서 그대로라 빈 번호가 있습니다. 지운 행의 원래 값은 git 이력(fae4298 까지)과 `results/track_02/linkfix/문항별결과_시스템_원연결규칙.csv`에 있습니다.

**더한 것.**
- **compsp + 조각 몫 나눔**(H2 판정 조건): 질의의 이어진 명사 덩어리가 띄어쓰기 조각 k개로 나뉘면 조각 엔티티의 출발 점수에 1/k를 곱합니다(붙인 엔티티와 나뉘지 않은 엔티티는 그대로). 문서 쪽은 compsp와 같습니다. 실행 `scripts/linkfix/run_piecewt.py`(공유 문서 141.3에서 고정한 판, sha256 `9cca28d3…`), 결과 `results/track_02/linearrag-new-compsp-piecewt_*`, `admin2_seq1/linearrag-new-compsp-piecewt_admin2_{full,hard}.json`, 실행 기록 `results/track_02/linkfix/linkfix_piecewt*.json`(무게를 모두 1로 둔 재현 확인과 다시 돌린 확인. 다시 돌린 행정 두 실행은 상위 5의 문서가 모두 같고, 본문이 같은 두 문단의 순서만 1문항에서 바뀌어 답·판정은 같음).
- **분석:** `analysis/h2_piecewt_tests.py`(<표 21>·<표 30>), `h4_noninferiority.py`(<표 26>), `rq3_selection.py`(<표 34>), `linkfix_before_after.py`(제4장 제1절의 보정 전후. 먼저 `item_level_csv.py`).
- **`results/track_02/linkfix/`:** 원 연결 규칙의 문항별 결과 CSV 두 개(시스템, 계수 시험), 두 규칙의 그래프 연결성, 조각 몫 나눔 실행 기록.
- **`scripts/linkfix/`:** 보정 코드와, 보정 뒤 결과를 낸 실행·답·판정 스크립트(실행한 판 그대로). 실험 작업 폴더의 경로(`results/track_02/linkfix_exact/…`, `cache/track_02/…`)를 그대로 쓰므로 다시 돌리려면 색인 캐시와 31B 서버가 필요합니다(재현 수준 ②·③). 이 경로의 결과를 저장소 결과 폴더로 옮긴 것은 내보내기 스크립트입니다.

**바뀐 것.**
- 문단 가중 계수 시험의 혼합 집합 최고 계수: 행정문서 comp 1.0 → 0.1(0.1·0.2 동률), 4B 증류 사전 0.7 → 2.0. 정답률 확인 점(`admin2_seq1/*-sweepseq1-*`)과 `h4_peaks.json`을 새 최고점으로 바꿨습니다. 0.05 점은 기본 설정으로 다시 검색한 주 실행의 답입니다. 계수 시험의 0.05 상위 5와는 comp admin full의 1문항(adm2_092)이 다릅니다. 본문이 같은 두 문단의 5위 순서라 R@5만 0.718(주 실행) 대 0.721(계수 시험)입니다.
- 출력 한도(2,000토큰)에 닿은 답은 10개 비교 시스템의 16,990건 가운데 8건(0.05%)입니다(보정 전 같은 셈 5건, `scripts/linkfix/len_hits.py`, 답 캐시가 필요).
- 원고 41단계의 가설: H1·H3 그대로, H2 = compsp + 조각 몫 나눔(코퍼스마다 혼합 집합에서 comp·noun 가운데 낮은 쪽보다 유의하게 높은가), H4 = 경량 추출이 HippoRAG2 31B보다 실질적 차이(정답률의 10%)만큼 낮지 않은가. 계수는 가설에서 빼 부록 A 제4절의 탐색 분석으로, RQ3는 방식 선택 규칙으로 답합니다.

**검증.**
- 저장소 결과로 다시 센 값이 원고 41단계 <표 19>와 <표 27>·<표 28>(156칸, `analysis/reference/corpora_tables.csv`)과 같습니다. 계수 범위도 원고 부록 A <표 42>와 같습니다(`item_level_csv.py`).
- 분석 스크립트의 출력은 실험 쪽 재계산(공유 문서 140·143·144·146·147절)과 같습니다. 원고 쪽도 따로 계산해 같음을 확인했습니다(145.2).
- 내보낸 결과는 실험 쪽 새 값과 문항마다 같고(검색 결과·판정·R@5), 공개 기준(단일 도약 출력 가림, 다중 도약의 긴 출력 가림)을 지킵니다.

## 공개하지 않은 것

| 항목 | 이유 | 대신 제공하는 것 |
|:--|:--|:--|
| AI-Hub 원문, 원문이 든 검색 코퍼스 | AI 허브 데이터 이용정책: 원본·단순 전처리본 재배포 금지 | 코퍼스별 문서 ID 목록 + 체크섬, 복원 스크립트 |
| admin single 질의·정답 텍스트와 모델 출력 | AI-Hub 원본 질의응답의 부분집합. 맞힌 모델 출력은 원본 정답과 같은 문자열이라, 문항 ID 목록과 합치면 원본 정답이 복원됨 | (문항 ID, 문서 ID, 원본 QA 순번) 목록. 결과 파일의 정오 판정(`gpt4o`, `contain`)과 검색 결과는 그대로. 출력 7,500건(결과 폴더 25개 × 300: 17개 시스템, 탐색 6행, 이전 구현 그래프 2개)은 `prediction: null`, `prediction_withheld: true` |
| admin full·hard(새 집합)의 `hop1`·`hop2` 원 질문 문장과 원 정답 | AI 허브 원본 질의 | 원 질문 ID와 문단 ID. 복원 스크립트(`scripts/build_corpus_from_ids.py`)가 원천에서 채움. 원 정답은 `bridge`·`answer`와 같은 문자열 |
| admin full·hard(새 집합) 결과 중 200자를 넘거나 "Thought"가 든 모델 출력 (2026-12-14 보정 뒤 0건, 보정 전 4건) | 원문 인용이 들어 있을 수 있음 | 정오 판정은 그대로. 해당 항목은 `prediction: null`, `prediction_withheld: true`. 9,177건(`results/track_02/admin2_seq1/`의 다중 도약 파일 46개)은 공개. 같은 폴더의 admin single 확인용 응답 1,200건은 single 기준으로 모두 가림 |
| 다른 코퍼스 한 스레드 점검의 답 파일(`results/track_02/seq1_check/answers/`) | 위와 같은 기준 | 단일 도약 세 집합은 질문·정답·두 출력을 모두 가림(14,400건), 다중 도약은 긴 출력 20건만 가림 |
| 금융·법률 문서와 판례의 원문, 원문이 든 검색 코퍼스 | AI 허브 데이터 이용정책 | 문단·판례 ID 목록 + 체크섬, 복원 스크립트(`scripts/build_corpora_from_ids.py`) |
| finlaw single·law single 질의·정답 텍스트(판례는 해설 포함)와 모델 출력 | AI 허브 원본 질의응답. 맞힌 출력이 원본 정답과 같은 문자열일 수 있음 | 문항 ID 목록(원 질문 ID, 정답 문서). 출력 7,800건은 `prediction: null`, `prediction_withheld: true` |
| finlaw full·hard의 `hop1`·`hop2` 원 질문 문장 | AI 허브 원본 질의 | 원 질문 ID와 문서 ID. 복원 스크립트가 원천에서 채움 |
| finlaw full·hard, law multi 결과 중 200자를 넘거나 "Thought"가 든 모델 출력 (2026-12-14 보정 뒤 17건) | 행정문서 다중 도약과 같은 기준 | 정오 판정은 그대로. 해당 항목은 `prediction: null`, `prediction_withheld: true` |
| 판례 실험 중 원고가 쓰지 않은 것 | 원고 범위 밖 | 처음 다중 도약 424문항, 실험 쪽 hard 280문항의 결과 폴더와 계수 시험 파일, 탐색 조건(흔한 낱말 출발 무게 등)과 필터를 뺀 그래프의 결과는 넣지 않음 |
| 31B 답 캐시 | 질문·문단 원문 포함 | 결과 파일의 답·판정. 출력 한도 도달 집계(`scripts/linkfix/len_hits.py`)는 이 캐시를 읽으므로 결과만 11절에 적음 |
| 색인 캐시(OpenIE 결과, 임베딩) | 원문 조각 포함, 용량 | 재실행으로 생성. 두 코퍼스는 추출 호출의 토큰·시간 기록과 색인 시간만(`results/track_02/index_usage/`) |

- 가리지 않은 200자 이하의 모델 출력에도 검색된 문서의 구절이 그대로 들어 있을 수 있습니다. 출력과 그 문항의 상위 5개 문서 본문이 30자 이상 그대로 겹치는 출력은 law multi 5,482건 가운데 495건(9.0%, 가장 긴 겹침 108자), finlaw full 3,330건 가운데 119건(3.6%, 67자), finlaw hard 1,141건 가운데 48건(4.2%, 67자)입니다(2026-12-10 원고 쪽 집계, 연결 규칙 보정 전 출력). 행정문서 새 집합은 다중 도약 파일 44개의 8,774건 가운데 198건(2.3%, 가장 긴 겹침 131자)입니다(2026-12-12 실험 쪽 집계, 보정 전 출력. 옛 집합은 결과 폴더 20개의 5,199건 가운데 214건, 4.1%). 가리는 기준(200자 초과 또는 "Thought" 포함)은 행정문서의 기존 공개분과 같게 두었습니다.

## 알려진 제약

- **admin single의 선별 스크립트가 없습니다.** 300문항의 목록(`questions_admin_single_ids.json`)으로 정확히 복원할 수는 있지만, 고른 규칙은 코드로 남아 있지 않습니다. 데이터로 확인되는 사실은 다음과 같습니다. 300문항 모두 Validation 분할의 원본 질의응답이며, 문서당 1문항입니다. 카테고리 구성은 Validation 분할의 구성 비율을 따릅니다. 방해 문서 10,000개는 정답 문서를 뺀 원천 풀에서 뽑았습니다.
- **증류 사전 구축 스크립트(`distill_glossary.py`)는 복원본입니다.** 원 스크립트가 남아 있지 않아 산출물을 대조해 규칙을 복원했습니다. wiki_ko 4B 사전은 (낱말, 빈도) 집합까지 같게 재현됩니다.
- **실행 시 어떤 사전을 썼는지는 기록되지 않았습니다.** `systems.csv`의 사전 파일은 색인 캐시를 각 후보 사전으로 다시 추출해 정확히 일치하는 것을 찾아 정했습니다. compdict(admin)만은 표본 문서에서 `glossary.json`과 거의 같은 `glossary_clean.json`이 구별되지 않아, 다른 PMI 조건과 같은 `glossary.json`으로 두었습니다.
- **HippoRAG2는 공식 패키지가 아니라 원논문을 따라 재구현했습니다**(`src/track_02/graphrag/hipporag2.py`, `src/track_01/graph_rag/hipporag2_korean.py`). OpenIE 프롬프트와 질의응답 프롬프트는 원 저장소(OSU-NLP-Group/HippoRAG, MIT)의 템플릿을 한국어로 번역한 것입니다(`THIRD_PARTY_NOTICES.md`). 질의 단계(사실 필터 프롬프트, PPR 출발 엔티티 가중치, 사실 간선 무게)는 2026-12-07부터 원 저장소 커밋 `d437bfb`의 동작에 맞춘 `--stage retrieve-orig`의 결과를 씁니다. 원 저장소와 여전히 다른 점(유사어 간선을 내는 규칙, 원 저장소가 2026-08-23에 바꾼 사실 간선 등록 방식)과 그 영향은 8절에 적었습니다.
- **LinearRAG도 원 저장소 코드가 아니라 원 저장소(DEEP-PolyU/LinearRAG) 구현을 따라 재구현했습니다**(`src/track_02/linearrag/engine.py`).
  - 라이선스: LinearRAG 원 저장소(DEEP-PolyU/LinearRAG, 커밋 5da5262, 2026-06-11 취득, GPL-3.0)의 코드를 참고해 계산식과 기본값을 맞추었으나, 원 코드를 복사하지 않고 새로 작성했습니다. 원 저장소 코드는 이 저장소에 포함되어 있지 않습니다.
  - 같은 점: 씨앗 엔티티 선택, 문장 단위 활성화 전파, 문서 점수(정규화 유사도 × passage_ratio + log(1 + 엔티티 보너스)), 문서–엔티티 끈 무게(등장 횟수 비율), 개인화 페이지랭크(prpack)의 계산식이 원 저장소와 같습니다. 설정값 7개(top-5, 반복 3, 문장 1, passage_ratio 1.5, passage_node_weight 0.05, damping 0.5, 임계값 0.5)는 원 저장소 `config.py`의 기본값입니다. 원 저장소의 2wiki 실행 스크립트는 임계값 0.4·passage_ratio 0.05를 쓰는데, 이 연구는 두 코퍼스 모두 기본값을 썼습니다.
  - 입력 처리: 처음 실험한 wiki_ko 로더는 문서 앞의 번호를 떼어 원 구현의 인접 문단 간선이 생기지 않았습니다. 이를 바로잡은 `wiki_ko_v2`로 LinearRAG 계열을 다시 실행했고, 논문과 이 저장소의 wiki_ko 결과는 모두 `wiki_ko_v2` 결과입니다(위 "wiki_ko_v2"). admin 문서는 번호로 시작하지 않아 원 저장소에서도 이 간선이 생기지 않으므로 영향이 없습니다.
  - 연결 규칙(2026-12-14, 11절): 원 저장소는 문서–엔티티 끈을 본문에서 엔티티 글자를 세어 정합니다. 이 방식은 띄어 쓴 복합명사를 붙인 엔티티(comp 계열)에서 자기 문단과의 끈을 잃으므로, 이 저장소의 결과는 추출 기록으로 끈을 정하는 보정 규칙(`scripts/linkfix/link_exact.py`)의 값입니다. 그래서 문서–엔티티 끈 무게는 이제 원 저장소와 다르고, 아래 "대조"는 보정 전(원 저장소와 같은 규칙)의 값입니다.
  - 남은 차이: 원 저장소는 엔티티 등장 횟수를 셀 때 소문자로 바꿔 셉니다(한국어에는 영향이 거의 없음). 2wiki 전용 실행값(임계값 0.4·passage_ratio 0.05)은 쓰지 않았습니다.
  - 대조(연결 규칙 보정 전): 원 저장소 코드로 낸 wiki_ko 검색 결과(같은 bge-m3·고유명사 추출·2wiki 실행값)와 상위 5개 문서를 1,000문항에서 비교했습니다. `wiki_ko_v2`에서 849문항이 순서까지 같았고 평균 겹침은 96.8%입니다. 번호를 뗀 이전 로더에서는 64문항(평균 겹침 70%)이었습니다. 계산식은 원 저장소와 같고, 차이는 입력 처리에서 왔다는 뜻입니다.
- **행정문서 새 집합의 검색은 한 스레드 계산입니다.** 여러 질의를 동시에 처리한 처음 실행(작업자 4, 수치 라이브러리 스레드 4)과는 LinearRAG 일부 시스템에서 상위 5가 달랐습니다(comp 4문항, comp + 검색 조정 21문항, 통계 사전 5문항, 4B 증류 사전 2문항, 31B 증류 사전 2문항, 나머지 0). 형태소·임베딩·출발 엔티티는 같았고 수치 계산 단계를 하나씩 떼어 다시 돌리면 차이가 재현되지 않아, 원인은 확인하지 못했습니다. 처음 실행의 결과는 넣지 않았습니다(10절).
- **같은 입력에서도 31B의 응답과 필터는 조금씩 달라집니다.** temperature 0으로 같은 입력을 다시 보내도 응답은 50건 가운데 40~48건만 글자까지 같았고, 관계 그래프의 필터는 50문항 가운데 1문항꼴로 상위 5가 바뀌었습니다. 관계 그래프의 행은 필터를 한 번 부른 결과입니다. H4 확인용 4B 증류 사전의 single 칸처럼 이 범위 안에서 판정이 갈리는 칸이 있습니다(10절).
- **금융·법률 문서와 판례의 질의는 Claude가 쓰고 사람이 검수하지 않았습니다.** 행정문서 새 집합의 질의도 같습니다(3절). 판례 다중 도약 질의의 한계와 함께 9절 "한계"에 적었습니다.
- **gpt-4o 판정자는 모델 별칭으로 호출했습니다.** 응답 모델을 확인한 것은 2026-09-14~15 판정분(`gpt-4o-2024-08-06`)뿐입니다. 판정은 문항별로 비어 있는 것만 채우고 같은 (질의, 정답, 응답)의 판정은 다시 쓰므로, 10개 비교 시스템의 최종 판정에는 2026-06-18 무렵(최초 판정), 08-15, 09-14~15, 10-14(wiki_ko 재실행, 512건)의 판정이 섞여 있습니다.

## 구현 파일 해시와 데이터 체크섬

원고 부록 B 제5절(41단계)이 가리키는 구현 파일의 해시와 데이터 체크섬입니다. 2026-12-14 연결 규칙 보정은 엔진(`engine.py`)을 고치지 않고 덧씌우는 파일을 더했으므로 엔진의 해시는 그대로입니다. 원고 28단계까지는 원고의 부록에 표로 실었고, 29단계(2026-11-21)부터는 원고에 싣지 않아 이 절이 원본입니다.

### 주요 구현 파일과 모델 가중치의 해시

해시는 SHA-256 앞 12자리입니다. "원고에 실었던 해시"는 공개본의 해시입니다. 실험 당시 작업본과 해시가 다른 두 파일은 "차이" 열에 이전 값과 바뀐 이유를 적었습니다.

| 파일 | 공개본 경로 | 원고에 실었던 해시 | 공개본 해시 | 차이 |
|:--|:--|:--|:--|:--|
| `hipporag2_korean.py` | `src/track_01/graph_rag/hipporag2_korean.py` | `9d2fd188b65e` | `9d2fd188b65e` | 같음 |
| `graphrag/hipporag2.py` | `src/track_02/graphrag/hipporag2.py` | `efdb985ef65e` | `fa2971550cfc` | 다름(2026-12-07). 원본 방식 검색 단계 `--stage retrieve-orig`(함수 `orig_filter_template`, `orig_filter_kept`, `run_retrieve_orig`)와 2026-12 탐색 실험용 `--variant` 선택지를 더해 해시가 바뀌었다. 이전 구현의 검색·응답 함수(`run_retrieval_qa`, `--stage qa`)는 그대로이다. 함께 쓰는 프롬프트 파일 `src/track_02/graphrag/hipporag2_filter_prompt.json`의 해시는 `32b0f416e01e`이다. `efdb985ef65e`에 대한 이전 설명: 처음 기록한 해시는 `50f83806b21c`(2026-09-14)이다. 그 뒤 wiki_ko의 4B 재추출판을 돌리려고 실행 옵션 `--variant 4bv2`를 추가했다. 바뀐 곳은 캐시·결과 경로, 결과 폴더 이름 표기, 옵션 선택지, OpenIE 단계 실행 조건 4곳뿐이다. 이 4곳을 되돌리면 `50f83806b21c`가 그대로 나온다. 검색 함수(`run_retrieval_qa`)는 바뀌지 않았으므로 31B·4B 그래프 결과는 변경 전 코드와 같다. 공개본은 실험 작업본과 같은 파일이다 |
| `linearrag/engine.py` | `src/track_02/linearrag/engine.py` | `74c3c47ee54f` | `74c3c47ee54f` | 같음 |
| `linkfix/link_exact.py` (2026-12-14) | `scripts/linkfix/link_exact.py` | — | `5ca3ab4a3be7` | 새 파일. LinearRAG 문서–엔티티 연결 규칙 보정(11절). 실험에 쓴 파일과 같다 |
| `linkfix/run_piecewt.py` (2026-12-14) | `scripts/linkfix/run_piecewt.py` | — | `9cca28d3acdd` | 새 파일. compsp + 조각 몫 나눔(H2 판정 조건). 공유 문서 141.3에서 고정한 판과 같다 |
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
| admin 검색 코퍼스 (MD5 앞 16자리) | `chunks_single.json` (admin single) | `1fcf97b176c84289` |
| | `chunks_full2.json` (admin full·hard, 11,072문서) | `f39c088f64d87fe2` |
| admin 질의 (MD5 앞 16자리) | `questions_admin_single.json` (single) | `93f63e83408c27ba` |
| | `questions_admin2_full.json` (full, 원 질문 문장 포함) | `994d5ee36be30284` |
| | `questions_admin2_hard.json` (hard, 원 질문 문장 포함) | `476fc4521fcffa79` |
| wiki_ko 영어 원본 | Hugging Face `Zly0523/linear-rag`의 `2wikimultihop` 서브셋, 커밋 | `f7971bb84fe205d0c080df5f48b1393d9f580c68` |
| wiki_ko (MD5 앞 16자리) | `_source_en/chunks.json` (영어 원본) | `1a34e6b74b2b14d9` |
| | `_source_en/questions.json` (영어 원본) | `2be9a091cd633bf8` |
| | `chunks.json` (한국어 번역) | `ba623291d81319ba` |
| | `questions.json` (한국어 번역) | `fc79bf5e7f3e5b8e` |

| 금융·법률 문서 (MD5 앞 16자리) | `corpus_multi151.json` (finlaw full·hard 코퍼스) | `f68774b6a3aaf235` |
| | `corpus_single151.json` (finlaw single 코퍼스) | `e58791720009f865` |
| | `questions_multi151_full.json` (원 질문 문장 포함, full) | `ee744d369efd8013` |
| | `questions_multi151_hard.json` (원 질문 문장 포함, hard) | `86c3ad33fdb6cd6b` |
| | `questions_single151.json` (single) | `9947f237f1ad2f09` |
| 판례 (MD5 앞 16자리) | `chunks_law.json` (검색 코퍼스) | `17ce6bd6fe234f80` |
| | `questions_law_multi.json` (multi, 저장소의 파일과 같음) | `f93ebf7b33dec7fb` |
| | `questions_law_single.json` (single) | `d6c104ce90d119e3` |

- 금융·법률 문서와 판례의 원천 묶음(AI 허브) MD5는 9절 ②에 있습니다. 복원 스크립트(`scripts/build_corpora_from_ids.py`)는 `data/{finlaw_ko,law_ko}/CHECKSUMS.json`의 정규화 MD5로 대조하며, 2026-12-10에 실제 원천 묶음으로 복원해 7개 파일이 모두 일치함을 확인했습니다.
- 검색 코퍼스(`chunks_*.json`)와 `questions_admin_single.json`은 AI 허브 데이터 이용정책에 따라 공개하지 않으므로, 위 값은 "2. 검색 재실행"의 절차로 복원한 파일을 확인하는 데 씁니다.
- 복원 스크립트(`scripts/build_corpus_from_ids.py`)는 파일 MD5가 아니라 항목의 열쇠 순서와 공백에 영향을 받지 않는 정규화 MD5(`data/admin_ko/CHECKSUMS.json`)로 일치 여부를 확인합니다. 실제 원천 데이터로 복원했을 때 정규화 MD5는 모두 일치했습니다(행정문서 새 집합의 코퍼스·질의는 2026-12-12에 확인). 질의의 원 질문 문장은 `questions_admin2_{full,hard}_with_hops.json`에 채워지며, 위 두 질의 파일의 MD5는 원 질문 문장이 든 실험 파일의 값입니다.
- 옛 집합의 파일(`chunks_full.json` `651629394422e882`, `chunks_hard.json` `5a8f14ae71575ace`, `chunks_hard2k.json` `cf9bece0d9885de1`, `questions_anchored.json` `ea11e0cd1d440400`, `questions_admin_hard.json` `98d996e4fe9a42e6`, 예비실험 `questions_admin.json` `9b07029081081373`)은 2026-12-12에 이 표에서 뺐습니다. `chunks_full2.json`의 앞 10,554문서는 `chunks_full.json`과 같습니다.

## 인용

이 저장소를 사용하면 다음 논문을 인용해 주세요. `CITATION.cff`에도 같은 정보가 있습니다.

> 임도환 (2027). 한국어 관계 추출 생략형 Graph RAG의 비용-효과 분석: 엔티티 추출 방식과 LLM 색인 투자 전략을 중심으로. 경희대학교 경영학 석사학위논문.
>
> Lim, D. (2027). *A Cost-Effectiveness Analysis of Korean Graph RAG without Relation Extraction: Focusing on Entity Extraction Methods and LLM Indexing Investment Strategies.* Master's thesis, Kyung Hee University.

```bibtex
@mastersthesis{lim2027nongraphrag,
  author = {임도환},
  title  = {한국어 관계 추출 생략형 Graph RAG의 비용-효과 분석: 엔티티 추출 방식과 LLM 색인 투자 전략을 중심으로},
  school = {경희대학교},
  type   = {경영학 석사학위논문},
  year   = {2027},
  url    = {https://github.com/LimDoHwan/nongraphrag-ko}
}
```

## 데이터 출처와 라이선스

- **wiki_ko**: 2WikiMultiHopQA(Ho et al., 2020, Apache-2.0)의 1,000문항 서브셋을 LinearRAG 배포본(`Zly0523/linear-rag`, 커밋 `f7971bb8`)에서 받아 한국어로 기계 번역했습니다. `data/2wiki_ko/LICENSE`와 `NOTICE`를 참조하세요.
- **admin, 금융·법률 문서, 판례**: 이 연구는 과학기술정보통신부의 재원으로 한국지능정보사회진흥원의 지원을 받아 구축된 '행정 문서 대상 기계독해 데이터', '금융, 법률 문서 기계독해 데이터', '생성형AI 법률/규정 텍스트 분석 데이터 (고도화) - 상황에 따른 판례 데이터'를 활용하여 수행된 연구입니다. 본 연구에 활용된 데이터는 AI 허브(aihub.or.kr)에서 다운로드할 수 있습니다.
  This research used datasets from 'The Open AI Dataset Project (AI-Hub, S. Korea)'. All data information can be accessed through 'AI-Hub (www.aihub.or.kr)'.
- **코드**: Apache License 2.0 (`LICENSE`). HippoRAG(MIT)의 OpenIE·질의응답 프롬프트를 번역해 쓴 부분은 원 저작권 고지와 MIT 라이선스 전문을 `THIRD_PARTY_NOTICES.md`에 두었습니다. 데이터의 라이선스는 위 출처별 조건을 따릅니다. 특히 admin, 금융·법률 문서(`finlaw_ko`), 판례(`law_ko`) 관련 파일(합성 질의, 사전, 결과)을 쓸 때는 AI-Hub 출처 표기가 필요합니다.
