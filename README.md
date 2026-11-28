# CH4 개인 과제 · 주거 법령 RAG

공식 주거 법령 17종, 원본 조문 992건, 색인 청크 1,241개를 검색해 답변하고 적용 조문과 시행판본을 인용한다.

[로컬 채팅](http://127.0.0.1:8520/) · [Swagger 열기](http://127.0.0.1:8520/docs) · [실제 Swagger 화면 캡처](docs/law-proof/law-swagger.jpg)

## 발제 4항목

| 과제 | 필수 API | 검증 증빙 |
| --- | --- | --- |
| 1. 공통 인프라 | `GET /health`, `GET /docs` | 초기화·표준 응답·입력 오류 422 · [HTTP 응답](docs/law-proof/01-api.png) |
| 2. 문서 챗봇 | `POST /v1/chatbot/chunks/preview`, `POST /v1/chatbot/documents/index`, `POST /v1/chatbot/ask` | 청킹 미리보기·증분 적재·공식 출처와 근거 부족 · [답변](docs/law-proof/02-chatbot.png) · [적재](docs/law-proof/03-search.png) |
| 3. 검색·질문 기록 추천 | `POST /v1/laws/search`, `POST /v1/laws/activity` | 정확 조문 2/2 1위, BM25+PGVector/RRF·재정렬, 최근 질문별 조문·이유·근거 · [실제 결과](docs/law-activity-proof.md) · [재현 요청](docs/law-runbook.md#법령-검색과-최근-질문-추천-재현) |
| 4. 골든 QA·회귀 | `GET /v1/evaluations/dataset`, `POST /v1/evaluations/run`, `POST /v1/evaluations/regression` | 골든 9문항·두 검색 모드·RAGAS 4지표 72/72, 저장 회귀 API HTTP 200 · [HTTP 응답](docs/law-proof/04-evaluation.png) |

과제 3은 주거 법령 원본 992조문·1,241청크를 검색하고, 요청에 담긴 최근 검색 질문을 추천에 반영한다. 클릭·예산은 법령 근거 판단에 사용하지 않는다. 상품 카탈로그 요구와는 범위가 다르며, 이 형태의 대체에 대한 튜터 승인은 확인되지 않았다.

## 빠른 실행

Python 3.13 이상과 `uv`가 필요하다. 기본 모드는 키와 DB 없이 동작한다.

```powershell
uv sync --locked
uv run --no-sync python -B -X utf8 -m src.law_eval
uv run --no-sync python -B -m uvicorn src.main:app --host 127.0.0.1 --port 8520
```

[로컬 채팅](http://127.0.0.1:8520/)에서 **오프라인 색인 준비 → 일반 모드 → 질문 보내기**를 선택하면 공식 조문을 검색 미리보기로 볼 수 있다. 실제 답변과 RAGAS에는 개인 PostgreSQL의 `vector` 확장과 모델 인증이 필요하다. [실연동 설정과 새 평가 재현](docs/law-runbook.md) · [판본 간 증분 동기화](docs/law-runbook.md#판본-간-증분-동기화)

## 골든 QA 9문항

| 비교 | 핵심 결과 |
| --- | --- |
| 벡터 단독 → 하이브리드 리랭킹 | RAGAS 답변 관련성 0.4276 → 0.5872, Hit@5 7/9 → 8/9. `LAW-04`는 두 모드 모두 근거 부족으로 보류 |
| 하이브리드에 필수 항목·연결 조문 반영 | 정답 7/9 → 8/9, 필수 근거 전부 7/9 → 9/9. 충실도 1.0000 → 0.9259, 검색·생성 중앙값 4.39초 → 9.26초 |

평가는 2026-11-28 수집판 기준이며 관련성·충실도와 필수 사실 정답은 각각 집계했다. [골든 질문](data/law_golden_qa.json) · [전체 지표와 문항별 실패](docs/law-evaluation.md) · [법령 판본](data/law_sources.json)

증분 동기화 변경 후 골든 9문항을 다시 실측해 RAGAS 72/72와 저장 회귀 9쌍을 확인했다. [새 실측과 동기화 검증](docs/law-evaluation.md#증분-동기화-검증과-새-골든-평가)

## 질문 대상 확인

실제 브라우저에서 단순 오타 `갱신됬는데`가 있는 전세 질문에도 제6조의2를 인용했다. 대상이 불분명하면 출처 없이 전세·월세 여부를 물으며, 바로 이어 “전세요” 또는 “월세요”라고 답하면 그 한 턴에 원질문을 이어 제6조의2를 보여 줬다. [후속 질문·새 질문·필터 유지 검증](docs/law-runbook.md#질문-대상-확인과-한-턴-이어가기)

![실제 챗봇의 대상 확인 질문과 빈 출처](docs/law-proof/law-clarification.webp)

## 상세 검증

골든과 별도로 진행한 두 60문항 평가 중 더 어려운 사전 고정 합성 홀드아웃에서는 부분답변과 확인 질문의 한계가 드러났다. [기본 챗봇과 검색 5방식 비교](docs/law-chat60-evaluation.md) · [합성 홀드아웃의 질문·점수·실패](docs/law-user-holdout-60.md)

[필터 실험](docs/law-evaluation.md#고정-골든-9문항의-필터-비교) · [HyDE 실험](docs/law-evaluation.md#hyde-offon-실측) · [브라우저 시연과 HTTP 증빙](docs/law-runbook.md#최신-챗봇-시연--2026-11-28)
