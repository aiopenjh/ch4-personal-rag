# CH4 개인 과제 · 주거 법령 RAG

CH4 개인 과제의 데이터 범위는 주거 법령으로 확정했다. 챗봇은 공식 조항과 시행판본을 인용하며, 법령명·조번호 검색, 합성 질문 기록을 이용한 검색, 골든 QA와 RAGAS 회귀 검증을 localhost에서 재현할 수 있다.

[로컬 채팅](http://127.0.0.1:8520/) · [Swagger](http://127.0.0.1:8520/docs) · [12초 화면 시연](docs/law-proof/law-chat-walkthrough.mp4)

## 구현과 실제 HTTP 검증

| 과제 | 현재 경로 | 확인한 결과 |
| --- | --- | --- |
| 1. 공통 인프라 | FastAPI lifespan, `APIResponse[T]`, Swagger, 필드별 오류, LangChain PGVector JSONB·코사인 | 실제 `/health`와 `/docs` 200, 빈 질문의 422 |
| 2. 법령 챗봇 | 청킹 미리보기, 증분 동기화, 실제 검색과 구조화 인용 | 미리보기 4개/2개, 적재 1,241개 뒤 재호출 스킵 1,241개. 일반·도구 채팅에서 공식 조문과 시행판본 표시 |
| 3. 법령 검색·합성 질문 기록 | 법령명+조번호, BM25+PGVector 가중 RRF, 질문 기록의 키워드/시맨틱 질의와 근거 재정렬 | 법령 17종의 원 조문 992건에서 1,241청크를 색인. 법률과 시행령 정확 검색 2/2에서 1위. 같은 질문에 해지 기록과 신고 기록을 각각 주자 서로 다른 조항이 1위 |
| 4. 골든 QA·회귀 | 신규 개인 법령 질문 3유형 9개, 두 검색 모드, RAGAS 4지표 및 HTTP 회귀 | 아래 [법령 실측](#법령-실측) 참조 |

## 공식 법령 스냅샷

2026-11-28 기준 국가법령정보센터의 주택임대차, 거래신고, 민간·공공임대, 전세사기 지원, 주거기본·급여, 주택 공급·주택법 관련 **법령 17종, 원본 조문 992건**이다. 각 법령의 훈령·별표·서식과 개별 모집공고는 수집 범위 밖이다. 삭제 조문 12건을 제외했고, 같은 조문이나 같은 본문을 반복해 수를 늘리지 않았다. 원본 약 1,000건과 색인 청크 **1,241개**는 별도 집계다. 청크는 조문 경계를 유지하고, 긴 조문만 최대 1,100자와 겹침 100자 기준으로 분할했다. 청크에 붙인 법령명·조번호·제목은 본문 분할 길이와 별도다. [법령별 출처·시행판본·건수](data/law_sources.json) · [국가법령정보센터](https://www.law.go.kr/) · [저작권법 제7조](https://www.law.go.kr/lsLinkCommonInfo.do?chrClsCd=010202&lsJoLnkSeq=1029423769)

`source_url`은 수집 당시 시행판본의 공식 본문과 조문 앵커를 가리킨다. 응답의 `effective_on`은 **법령 판본 시행일**, `article_effective_on`은 원본에 해당 조문 시행일이 별도로 표시된 때의 값이다. 질의에 적용될 과거 경과조치 전체나 스냅샷 이후 개정은 이 색인의 범위 밖이다. 본문과 식별값이 스냅샷과 일치하는 검색 청크만 인용한다. [원본 스냅샷 재수집 방법](data/README.md)

## 실행

Python 3.13 이상과 `uv`가 필요하다. 기본 실행은 키와 DB를 사용하지 않는 오프라인 모드다.

```powershell
uv sync --locked
uv run --no-sync python -B -X utf8 -m src.law_eval
uv run --no-sync python -B -m uvicorn src.main:app --host 127.0.0.1 --port 8520
```

[로컬 채팅](http://127.0.0.1:8520/)에서 **오프라인 색인 준비 → 일반 모드 → 질문 보내기** 순으로 검색과 공식 출처를 확인한다. [Swagger](http://127.0.0.1:8520/docs)에서는 `POST /v1/laws/sync`에 `{}`를 보낸 뒤 `POST /v1/laws/search`를 실행한다. 오프라인 모드는 공개 스냅샷을 메모리에 색인한다. 생성 응답은 `offline_preview`, 평가 지표는 `null`이다. 도구 모드는 실연동에서 실행할 수 있다.

채팅의 **계약갱신·보증금·계약해지** 예시로 질문을 입력할 수 있다. 일반 모드와 도구 모드는 입력 상단에서 고르고, 법령 범위·판본·최소 유사도는 **고급 필터**에서 선택한다. `Ctrl+Enter` 또는 `⌘+Enter`로 전송한다. 작성 중인 질문은 같은 탭에 보존된다.

### 개인 DB 및 모델 연동

```powershell
uv sync --locked --extra law-eval
$env:CH4_EXECUTION = 'live'
$env:CH4_DATABASE_URL = Read-Host -MaskInput 'CH4 전용 PostgreSQL 접속 URL'
$env:CH4_CHAT_CLASS = 'langchain_openai:ChatOpenAI'
$env:CH4_CHAT_MODEL = 'gpt-6-luna'
$env:CH4_EMBEDDING_CLASS = 'langchain_openai:OpenAIEmbeddings'
$env:CH4_EMBEDDING_MODEL = 'text-embedding-3-small'
$env:OPENAI_API_KEY = Read-Host -MaskInput '본인 실행 환경의 모델 API 키'
uv run --no-sync python -B -m uvicorn src.main:app --host 127.0.0.1 --port 8520
```

CH4 전용 로컬 PostgreSQL `127.0.0.1:5544/ch4_personal`에 `vector` 확장이 필요하다. 접속 URL은 본인 설정의 `postgresql://사용자:비밀번호@127.0.0.1:5544/ch4_personal` 형식이다. 이 명령은 실측에 사용한 `gpt-6-luna`와 1,536차원 임베딩 설정이다. 환경에서 `CH4_EXECUTION=live`를 지정하면 앱이 프로젝트의 로컬 `.env`도 읽고, 이미 설정된 환경변수를 우선한다. 인증값과 접속 URL은 본인 로컬 환경에 둔다.

새 개인 DB에서는 사용할 스키마를 준비한 뒤 `POST /v1/laws/sync`를 한 번 실행한다. 별도 스키마에 만들어 둔 색인을 재사용하려면 서버 실행 전에 본인 스키마가 포함된 `PGOPTIONS`를 설정한다. 법령 스냅샷·청킹·임베딩 지문별로 컬렉션이 구분된다. 저장 평가 API를 확인하려면 본인 실측 파일을 `CH4_EVAL_RESULT_PATH`로 지정한다.

### 실제 요청 예시

PowerShell 두 번째 터미널에서 실행한다.

```powershell
$base = 'http://127.0.0.1:8520'
function Invoke-CH4Post($path, $body) {
    Invoke-RestMethod "$base$path" -Method Post -ContentType 'application/json; charset=utf-8' -Body ($body | ConvertTo-Json -Depth 8 -Compress)
}
Invoke-RestMethod "$base/health"
Invoke-CH4Post '/v1/chatbot/chunks/preview' @{ text = ('주거용 건물의 임대차에 관한 법령을 확인합니다. ' * 70) }
Invoke-CH4Post '/v1/laws/sync' @{}
Invoke-CH4Post '/v1/chatbot/documents/index' @{}
Invoke-CH4Post '/v1/laws/search' @{ query = '주택임대차보호법 제6조의2'; mode = 'hybrid' }
Invoke-CH4Post '/v1/chatbot/ask' @{ question = '묵시적 갱신 뒤 세입자가 계약을 해지하면 언제부터 효력이 있나요?' }
Invoke-CH4Post '/v1/laws/activity' @{ question = '조금 전에 물어본 주거 법령의 절차에 해당하는 조문을 찾아주세요.'; recent_questions = @('새 임대차 계약의 신고 금액과 기한을 확인 중입니다.') }
```

`/v1/laws/sync`와 `/v1/chatbot/documents/index`는 같은 공식 코퍼스 증분 동기화다. `/v1/laws/search`에서 `hybrid`는 가중 RRF, `hybrid_rerank`는 후보를 구조화 모델로 재정렬한다. 정확한 법령명과 조번호가 같이 주어지면 하이브리드 검색에서 해당 조문의 근거를 먼저 보여준다.

챗봇의 `hybrid_rerank`는 질문의 필수 요구를 최대 네 항목으로 나눈다. 기존 검색 후보에 항목별 BM25 근거와 공식 조문이 위임·인용한 연결 조문을 추가한다. 재정렬에서 필수 항목별 근거를 먼저 배치해 상위 5개로 답한다. 일부만 확인되면 `partial_evidence`와 `missing_requirements`를 반환하고, 확인된 답에만 출처를 붙인다. 전부 확인되지 않으면 `insufficient_evidence`와 빈 `sources`를 반환한다. 색인 준비 부족과 모델 오류는 HTTP 오류로 구분한다. `vector_only`는 비교 대조군으로 기존 경로를 따른다.

실측에서는 같은 합성 질문에 묵시적 갱신·해지 이력을 주면 **주택임대차보호법 제6조의2**, 신고 금액·기한 이력을 주면 **부동산 거래신고 등에 관한 법률 제6조의2**가 각각 1위였다. 두 응답 모두 키워드·시맨틱 질의를 반환하는 경로를 실행했다.

### 법령 범위와 최소 유사도

`/v1/laws/search`, `/v1/chatbot/ask`, `/v1/chatbot/ask/tools`에 `law_name`, `snapshot`(예 `2026-11-28`), `min_similarity`(0~1)를 선택해서 전달할 수 있다. PGVector는 JSONB의 판본 지문과 지정 법령명으로 벡터 정렬 전에 범위를 제한한다. 최소 유사도를 명시하면 해당 범위의 벡터 후보 20개에서 코사인 유사도(`1 - distance`)가 기준 이상인 청크만 이후 BM25·정확 조문·연결 조문·재정렬 후보로 남긴다. 이 조건은 도구 모드가 검색어를 다시 만들 때도 적용된다. 모르는 법령명과 보유하지 않은 스냅샷은 422로 반환한다. 골든 평가는 이 옵션을 요청하지 않는 기존 경로로 유지한다.

Swagger의 `POST /v1/laws/search`에서 다음 요청을 실행해 보류를 확인할 수 있다.

```json
{
  "query": "광학 망원경 초점을 맞추는 방법은 무엇인가요?",
  "law_name": "주택임대차보호법",
  "snapshot": "2026-11-28",
  "min_similarity": 0.6
}
```

실연동 Swagger의 위 요청은 HTTP 200, `status=insufficient_evidence`, `items=[]`를 반환했다. `/v1/laws/activity`는 각 추천 조문에 `related_question`, `reason`, 검증된 공식 청크에서 가져온 `evidence_line`과 출처를 붙인다. 실측에서는 이전 임대차 신고 기한 질문과 [부동산 거래신고 등에 관한 법률 제6조의2](https://www.law.go.kr/LSW/lsInfoR.do?lsiSeq=259641&ancYnChk=0&efYd=20240517#J6:2)를 연결했고, 응답의 한 줄이 실제 청크 본문에 있는지 확인했다.

## 법령 검색 도구 실습 API

`POST /v1/chatbot/ask/tools`는 튜터 실습의 도구 호출 흐름을 개인 법령 RAG에 적용한 API다.

- **튜터 예제의 구조** · `@tool(..., args_schema=...)`로 스키마를 명시하고 `bind_tools`로 등록한다. 제한된 반복 안에서 `AIMessage`를 대화에 추가하고 `AIMessage.tool_calls`를 순회한다. 이름으로 등록된 도구를 찾아 인자로 실행한 뒤, 원래 `tool_call_id`를 넣은 `ToolMessage`를 다음 모델 요청에 전달한다. [LangChain 도구 연동 실습 4~5절](https://app.notion.com/p/421578ecea31802cab60ff1fc15ef899)
- **개인 CH4 적용** · 실습의 예시 도구 자리에는 기존 PGVector 색인을 읽는 `search_housing_law` 하나를 연결한다. 기존 동기 FastAPI 서비스에 맞춰 `invoke`를 사용하며, 검색은 최대 2회, 도구 연동 모델 요청은 최대 3회다. 공식 청크 인용 검증, 빈 결과 보류, 호출 이력과 오류 상태는 개인 과제에서 추가했다.

```powershell
$body = @{question = '법령 검색 도구로 주택임대차보호법 제6조의2를 조회해 묵시적 갱신 후 해지 통지의 효력 시점을 알려주세요.'} | ConvertTo-Json
Invoke-RestMethod 'http://127.0.0.1:8520/v1/chatbot/ask/tools' -Method Post -ContentType 'application/json; charset=utf-8' -Body $body
```

`tool_calls`에는 모델이 요청해 실제 실행한 호출의 ID·이름·검색 결과 수만 담는다. 호출이 없으면 `no_tool_call`과 빈 목록으로 종료한다. 검색 후 근거가 확보되지 않으면 `insufficient_evidence`와 빈 출처를 반환한다. 입력 오류는 422, 색인 미준비는 409, 모델·도구 요청·인용 오류와 한도 초과는 502, 오프라인과 검색 장애는 503으로 구분한다.

2026-11-28에 `gpt-6-luna`와 같은 개인 PGVector 색인으로 실제 localhost HTTP를 확인했다.

| 요청 | HTTP / 응답 | 검색 실행 / 반환 | 다음 모델 요청 |
| --- | --- | --- | --- |
| 묵시적 갱신 후 해지 효력 | 200 / `answered`, 3개월과 공식 조문 인용 | 1회 / 1건 | 같은 호출 ID의 `ToolMessage` 포함 |
| 수집판에 없는 조문 정확 조회 | 200 / `insufficient_evidence`, 출처 0건 | 1회 / 0건 | 같은 ID의 빈 결과 `ToolMessage` 포함 |
| 법령 조회가 필요 없는 인사 | 200 / `no_tool_call`, 출처 0건 | 0회 / 0건 | 첫 모델 응답에서 종료 |

빈 질문의 422도 확인했다. 검색 전후 색인 행은 1,241개였고, 기존 골든 결과 파일을 사용한 회귀 API는 200과 9쌍을 반환했다. 실제 호출 증빙은 로컬 `evidence/law_tool_http_live.json`에 보존했다. [인용한 공식 시행판본](https://www.law.go.kr/LSW/lsInfoR.do?lsiSeq=276291&ancYnChk=0&efYd=20260102#J6:2)

## 법령 실측

색인 동기화를 마친 CH4 실연동 터미널에서 별도 로컬 파일로 실행한다. 현재 문항은 정확한 조문 3개, 단일 근거 3개, 복수 근거 3개이며, 각 기준의 문구가 공식 조문과 해당 청크에 들어있는지 먼저 검증한다. 두 모드는 같은 질문의 벡터 검색을 공유한다. 답변 생성에는 해당 검색 모드의 상위 5개 본문만 전달하고 골든 정답은 RAGAS 채점 입력에 사용한다. [개인 법령 골든 QA](data/law_golden_qa.json)

```powershell
uv run --no-sync python -B -X utf8 -m src.law_eval --execute --output evidence/law_eval_repro.json
$env:CH4_EVAL_RESULT_PATH = (Resolve-Path evidence/law_eval_repro.json).Path
uv run --no-sync python -B -m uvicorn src.main:app --host 127.0.0.1 --port 8520
```

```powershell
Invoke-RestMethod "$base/v1/evaluations/dataset"
foreach ($mode in 'vector_only', 'hybrid_rerank') {
    (Invoke-CH4Post '/v1/evaluations/run' @{mode=$mode; source='saved'; collect_only=$false}).data |
        Select-Object cases, measured_counts, metrics, retrieval
}
(Invoke-CH4Post '/v1/evaluations/regression' @{}).data |
    Select-Object paired_cases, improvement_delta, regression_passed
```

`source=saved`는 법령 원본·청킹·골든 QA 지문, 모드, 모델, 실제 검색 청크를 일치시킨 저장 결과를 읽는다. `source=fresh`는 모델을 호출한다. 회귀 허용 하락 기본값은 0이다. 결측값은 `null`로 남기며 모든 문항의 네 지표가 없으면 전체 차이와 판정을 확정하지 않는다.

### 기존 기준선 · 2026-11-28

RAGAS 0.4.4로 **9문항 × 2모드 × 4지표 = 72/72개**를 측정했다. 결측과 실행 오류는 0건이다. 차이는 하이브리드 재정렬에서 벡터 단독을 뺀 값이다. BM25·정확 조문 우선순위·재정렬을 함께 적용한 차이다.

| RAGAS 지표 | 벡터 단독 | 하이브리드 + 재정렬 | 차이 |
| --- | ---: | ---: | ---: |
| 맥락 정밀도 | 0.6278 | 0.8889 | +0.26111111 |
| 맥락 재현율 | 0.6667 | 0.7778 | +0.11111111 |
| 답변 충실도 | 0.6111 | 1.0000 | +0.38888889 |
| 답변 관련성 | 0.4276 | 0.5872 | +0.15966315 |

- **검색 적중** · 상위 5개에서 기준 근거를 하나 이상 확보한 문항은 **7/9 → 8/9**, 기준 근거를 모두 확보한 문항은 **6/9 → 7/9**다. `RETRIEVAL_FAILURE`는 **3/9 → 2/9**였다. 진단 기준은 RAGAS 맥락 재현율 0.7 미만이다.
- **회귀** · 같은 9문항의 평균 네 지표가 모두 올라 실제 HTTP 응답의 `regression_passed=true`였다. `LAW-04`는 양쪽 모두 임대인 지위 승계 조문을 놓쳐 보류했다. 재정렬 후 `LAW-09`에서는 월차임 전환 비율을 수치로 정한 시행령이 빠졌다. 답변 상태는 `answered`였지만 법률의 비교 원칙만 제시했다. `LAW-01/02/08/09`의 답변 관련성은 개별 하락했다.
- **검증** · 법령 실측 파일로 localhost `dataset`, 두 모드의 `run`, `regression`이 모두 200이었다. API 응답의 문항별 레코드와 회귀 차이·판정을 실측 파일과 대조했다.

### 답변 관련성 분석과 개선 우선순위

**0.4276 → 0.5872**는 두 모드에서 골든 9문항 각각의 답변 관련성을 평균한 값이다. RAGAS는 답변을 바탕으로 역질문을 생성하고 원래 질문과의 임베딩 코사인 유사도를 계산한다. 정답률은 질문별 필수 사실, 적용 조건, 출처를 대조해 별도로 판정해야 한다. [RAGAS Response Relevancy](https://docs.ragas.io/en/v0.4.1/concepts/metrics/available_metrics/answer_relevance/)

| 문항 | 저장 답변·상위 5개에서 확인한 사실 |
| --- | --- |
| `LAW-04` · 0.0000 → 0.0000 | 두 모드 모두 임대인 지위 승계 조문을 찾지 못했다. 답변은 근거 부족으로 보류했고 출처는 비었다. |
| `LAW-09` · 0.5608 → 0.5239 | 재정렬 뒤 법률의 낮은 비율 적용 원칙은 남았지만 시행령 제9조가 빠졌다. 답변은 두 비율의 수치가 빠진 상태에서 `answered`로 반환됐다. |
| `LAW-01` · 0.7635 → 0.7612 / `LAW-02` · 0.7157 → 0.6844 | 각 문항의 답변 문자열과 인용 청크가 두 모드에서 동일했다. |
| `LAW-08` · 0.7864 → 0.7663 | 두 법정 금액과 필수 근거를 모두 유지했다. 답변 표현과 인용 순서가 달라졌다. |

**집계 관찰** · 근거 부족으로 보류한 응답은 벡터 단독 3/9, 하이브리드 재정렬 1/9였으며 모두 관련성 0점이었다.

**원인 가설** · 검색 근거를 놓치면 보류하거나 필수 수치가 빠져 질문에 직접 대응하기 어려워진다. 동일 답변의 점수 차이는 역질문 생성의 변동 가능성이 있다. 실행 기록에 역질문과 재정렬 전 전체 후보가 없어, 문항별 감점 이유와 후보 누락 단계는 확인되지 않았다.

1. **필수 요구와 연결 조문 검색** · 질문의 대상·조건·기한·금액과 단위를 먼저 식별한다. 법률이 세부 기준을 위임하면 연결 시행령·시행규칙을 함께 검색하고, 재정렬 전후에 각 필수 요구의 근거가 남았는지 확인한다.
2. **직접 답변과 근거 상태** · 확인된 결론부터 쓰고 각 필수 요구에 근거를 연결한다. 일부만 확인될 때는 `partial_evidence` 상태에서 확인된 내용과 빠진 조건·수치를 구분하는 방안을 검토한다. 근거가 전혀 없으면 빈 출처로 보류한다.
3. **재평가 기준** · 별도 개발 질문에서 기준을 고정한 뒤 같은 법령 판본·모델·골든 9문항으로 회귀를 확인한다. 전체 필수 근거 확보, 조건·수치·단위를 모두 충족한 정답, 적절한 부분 응답·보류, 인용 위반을 분자/분모로 함께 기록한다. 동일 저장 답변의 반복 채점과 새로운 검증 질문으로 관련성 편차와 실제 개선을 구분한다.

위 관찰과 가설은 기준선 저장 원본을 대조한 결과다.

### 개발 검증과 설정 고정

골든 9문항과 별도로 합성 개발 질문 4개를 실제 챗봇 HTTP로 검증했다. 첫 실행 3/4에서 근거가 전혀 없는데도 조문에 기준이 없다는 문장을 답변으로 처리한 사례를 발견했다. 자료 부재를 나타내는 문장은 근거 있는 항목으로 집계하지 않도록 했다. 재검증 4/4에서 연결 시행령으로 두 등록 규모를 답했고, 세 수치·단위를 분리해 답했으며, 부분 응답과 빈 출처 보류를 각각 확인했다. 이후 코드·색인·모델을 고정했다.

### 고정 골든 9문항 재평가

기존 9문항·법령 스냅샷·청킹·1,241청크 색인·모델로 두 모드를 다시 실행했다. 정답은 평가 전에 고정한 필수 사실·조건·단위 기준으로 실제 답변을 로컬 대조한 값이다.

| 모드 | 답변 관련성 | Hit@5 | 상위 5개 전체 필수 근거 | 전체 정답 |
| --- | ---: | ---: | ---: | ---: |
| 벡터 단독 대조군 | 0.4276 → 0.4575 | 7/9 → 7/9 | 6/9 → 6/9 | 6/9 → 6/9 |
| 하이브리드 + 재정렬 | 0.5872 → 0.6229 | 8/9 → 9/9 | 7/9 → 9/9 | 7/9 → 8/9 |

- **개선** · `LAW-04`에서 임대인 지위 승계 근거를 확보했고, `LAW-09`에서 연결 시행령 제9조를 확보해 두 법정 비율을 답했다. 하이브리드의 `RETRIEVAL_FAILURE`는 2/9 → 0/9였다.
- **퇴행** · `LAW-05`는 질문의 1년 약정을 주장할 권리는 답했지만, 같은 근거에 있는 기본 2년을 생략해 정답에서 제외했다. 관련성은 `LAW-01`, `LAW-03`, `LAW-05`에서 하락했다. `LAW-07`은 등록 금액과 30일을 답했으나 RAGAS 충실도가 1.0000 → 0.3333이었다. 하이브리드 평균 충실도는 1.0000 → 0.9259였다.
- **실행 확인** · RAGAS 72/72개, 문항 오류 0건. localhost `dataset`, 두 모드 `run`, `regression`의 실제 200 응답을 새 실측 파일과 대조했다. `regression_passed=true`는 새 실행 안의 벡터 단독과 하이브리드 비교다. 하이브리드 검색·생성 중앙값은 공유 벡터 시간을 포함해 4.39초 → 9.26초였다.

새 실측 파일은 로컬 `evidence/law_eval_requirements_v1.json`에 보존했다. 필수 항목 기반 하이브리드를 챗봇 기본 경로에서 사용한다.

### 고정 골든 9문항의 필터 비교

`gpt-6-luna`, 같은 PGVector 색인, 하이브리드 재정렬과 답변 경로를 유지하고 필터 미적용과 적용을 비교했다. 적용군은 2026-11-28 판본과 최소 코사인 유사도 0.35를 사용했다. 질문에 수집 범위의 정식 법령명이 하나 명시된 경우에만 그 법령을 지정했다(3/9). 정답표를 보기 전에 이 규칙을 고정했고, 질문마다 양쪽 실행 순서를 교대했다. [고정 골든](data/law_golden_qa.json) · [같은 필터를 보내는 HTTP 예시](#법령-범위와-최소-유사도)

| 지표 | 미적용 | 적용 | 적용 − 미적용 |
| --- | ---: | ---: | ---: |
| Hit@5 · 필수 근거 하나 이상 | 9/9 | 8/9 | −1문항 |
| 상위 5개 내 필수 근거 전부 | 9/9 | 8/9 | −1문항 |
| 답변 정답 · 고정 기준 로컬 대조 | 8/9 | 8/9 | 0문항 |
| RAGAS 맥락 정밀도 | 0.9722 (9/9) | 0.8889 (9/9) | −0.0833 |
| RAGAS 맥락 재현율 | 1.0000 (9/9) | 0.8889 (9/9) | −0.1111 |
| RAGAS 답변 충실도 | 0.8889 (9/9) | 0.7778 (9/9) | −0.1111 |
| RAGAS 답변 관련성 | 0.6515 (9/9) | 0.5682 (9/9) | −0.0833 |
| 골든 검색+답변 중앙값 | 6.07초 (9건) | 6.46초 (9건) | +0.39초 |
| 무관 질문 보류 및 인용 비움 | 2/2 | 2/2 | 0문항 |
| 무관 질문 검색+답변 중앙값 | 3.83초 (2건) | 0.26초 (2건) | −3.57초 |

- **정답이 바뀐 문항** · `LAW-04`는 필터 적용 후 후보 1개에 임대인 지위 승계 근거가 없어 보류했다. `LAW-05`는 양쪽 모두 필수 근거를 찾았다. 미적용 답변은 기본 2년을 빠뜨렸고 적용 답변은 2년 원칙과 1년 약정 예외를 모두 답했다.
- **호출과 실패** · 재개 뒤 관측한 제공자 HTTP 요청은 미적용 골든 32회(8문항)·무관 8회, 적용 골든 36회(9문항)·무관 2회다. RAGAS는 각 117회, 연결 확인은 2회였다. 초기 색인 경로 불일치와 결과 저장 오류를 고쳐 저장된 미적용 `LAW-01`을 재사용했다. 초기 호출은 위 집계에서 빠졌다. 적용군 채점에서 전송 오류 4회가 기록됐고 최종 문항 실패는 0/22, RAGAS 결측은 0/72였다.
- **해석** · 각 RAGAS 값은 유효 점수 9개의 평균이다. 새 필터 비교의 72개 지표는 위의 기존 두 검색 모드 72개와 별도다. 지연은 독립 검색·답변에 걸린 시간이며 RAGAS와 브라우저 왕복은 제외했다. 표본은 9문항과 무관 사례 2건이다. 법령명 지정과 임계치의 개별 효과는 분리 측정하지 않았다. 필터는 사용자 선택으로 유지한다.

검색·생성 실측에는 `/v1/chatbot/ask`가 사용하는 검색·답변 함수를 적용해 반환 청크를 보존했고, 기존 평가기의 RAGAS 0.4.4로 채점했다. 원본과 집계는 로컬 `evidence/law_filter_trial_v1.json`, `evidence/law_filter_trial_v1.local_summary.json`에 있다.

## 최신 챗봇 시연 · 2026-11-28

![실연동 일반 모드에서 묵시적 갱신 해지 답변과 제6조의2 출처](docs/law-proof/law-chat-live.jpg)

[390px 모바일 실연동 화면](docs/law-proof/law-chat-mobile.jpg) · [12초 화면 시연](docs/law-proof/law-chat-walkthrough.mp4). 영상은 실제 브라우저의 데스크톱·모바일 캡처를 이어 붙인 재생본이다.

| 확인 항목 | 이번 확인 결과 |
| --- | --- |
| 일반 답변과 원문 | 해지 효력이 통지를 받은 날부터 3개월 후 발생한다고 답하고, 주택임대차보호법 제6조의2 공식 출처 1개 표시. 공식 사이트에서 해당 조문과 시행판본 확인 |
| 도구와 필터 | 주택임대차보호법·2026-11-28 판본 범위에서 실제 도구를 1회 실행하고 제6조의2 인용. 최소 유사도 0.35를 추가한 별도 질문에서는 도구 1회 실행 뒤 빈 출처로 보류 |
| 근거 부족 | 일반 모드의 무관 질문에 `근거 부족`과 빈 인용을 표시. 도구 호출 없이 끝난 별도 요청은 `도구 호출 없음`과 실행 0회를 표시 |
| 입력·오류·모바일 | 예시 입력·새로고침 후 초안·키보드 전송·대기 상태와 360/390px 한 열 확인. HTTP 503은 격리 응답으로 `서버 오류`와 입력 보존을 확인 |
| 키 없는 실행 | 별도 오프라인 FastAPI에서 메모리 색인 1,241청크와 브라우저 검색 미리보기·원문 링크 확인 |

동일 서버의 실제 HTTP에서 골든 `dataset`, 두 모드 저장 결과 `run`, `regression`을 다시 확인했다. 새 필터 비교와 별개로 기존 실측 72개를 반환한다.

## 기존 HTTP 증빙

2026-11-28 실연동 확인에서 `127.0.0.1:8520`의 일반 답변, 무관 질문 보류, 법령·스냅샷 범위, 도구 호출과 인용, 질문 기록 근거 및 평가 API를 검사했다. 브라우저 채팅에서 일반 모드의 보류와 도구 모드의 호출 1회·공식 출처를 확인했다. Swagger에서는 위 필터 요청의 빈 결과를 재현했다.

| 검사 | 실제 결과 |
| --- | --- |
| 법령 범위 및 임계치 | 지정 법령만 검색된 사례 2건, 미보유 스냅샷 422, 무관 답변 `insufficient_evidence`와 빈 출처 |
| 일반 답변 / 도구 답변 | 각각 공식 제6조의2 인용. 단일 호출 관측 6.62초 / 4.78초 |
| 질문 기록 | 연결 질문·적합 이유·공식 한 줄을 반환. 단일 호출 관측 10.82초 |
| 평가 | `dataset`, 두 `run`, `regression` 모두 200. 저장된 9문항 결과와 일치 |

이 표는 이전 동작 검증의 단일 요청 관측값이다. 로컬 `evidence/law_chat_live_check.json`에 보존했다.

기준선의 실제 localhost 응답에서 검증 필드만 발췌한 화면이다. [32초 시연 재생본](docs/law-proof/law-demo.mp4)은 같은 응답을 과제 순서로 보여 준다. 필수 항목 기반 개선 후의 전체 평가는 위 재평가 결과에 별도로 기록한다.

<details>
<summary>1. 서버 상태·Swagger·422</summary>

![FastAPI 실연동 상태와 필드별 422](docs/law-proof/01-api.png)

</details>

<details>
<summary>2. 법령 챗봇·시행판본과 원문·근거 부족</summary>

![실제 법령 답변과 출처, 근거 부족 사례](docs/law-proof/02-chatbot.png)

</details>

<details>
<summary>3. 992조문·1,241청크·정확 조문 검색·질문 기록</summary>

![법령 증분 적재, 정확 조문과 합성 질문 기록 검색](docs/law-proof/03-search.png)

</details>

<details>
<summary>4. 법령 9문항 RAGAS·HTTP 회귀</summary>

![실제 법령 골든 9문항과 두 모드 회귀](docs/law-proof/04-evaluation.png)

</details>

## 검증 파일

```powershell
uv run --no-sync python -B -m unittest discover -s tests -q
```

최신 단위 테스트 21건이 통과했다. 새 환경에 기본 의존성만 잠금 설치하고 키 없이 실제 localhost에서 화면·1,241청크 메모리 색인·공식 출처 검색·도구 모드 503을 확인했다. 로컬 기록은 `evidence/law_chat_keyless_check.json`에 있다. 기준선 증빙 화면은 위 실연동 기록과 함께 보존했다.

- `src/main.py`, `shared/services/law.py`에서 개인 법령 API와 검색을 실행한다.
- `src/fetch_housing_laws.py`, `data/`는 공개 판본 수집과 법령 골든 QA를 담는다.
- `src/law_eval.py`는 실측, 출처 대조, 비교·회귀를 담당한다.
- 로컬 `evidence/`의 원본 결과와 제공자 로그는 Git에서 제외한다.
