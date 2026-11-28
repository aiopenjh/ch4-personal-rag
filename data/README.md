# 주거 법령 스냅샷

[국가법령정보센터](https://www.law.go.kr/)의 2026-11-28 기준 주거 관련 시행판본 17종을 직접 수집했다. `law_sources.json`에 공식 판본 URL, 시행일, 조문 수와 제외 수, 원본 SHA-256을 고정했다. 법령 본문은 [저작권법 제7조](https://www.law.go.kr/lsLinkCommonInfo.do?chrClsCd=010202&lsJoLnkSeq=1029423769)의 보호 제외 대상이다. 본문과 공적 인용 정보만 수록했다.

- `housing_laws.jsonl`은 원본 조문 992건이다. 한 행은 한 법령 판본의 한 조문이다. 빈 삭제 조문 12개를 제외했고 별표·서식·판례는 수집하지 않았다. 공개 조문의 공백과 문단 경계를 정규화했다.
- `law_golden_qa.json`은 새로 작성한 개인 합성 질문 9개와 조문에 대조한 기준 근거다.
- `src.fetch_housing_laws`는 날짜까지 확정된 공식 HTML 본문을 사용한다. 키 없이 실행되며 아래 명령은 두 스냅샷 파일을 재생성한다. 원문 서비스의 HTML 형식이 바뀌면 조문 추출 일치 검사를 먼저 확인한다.

```powershell
uv run --no-sync python -B -X utf8 -m src.fetch_housing_laws
uv run --no-sync python -B -X utf8 -m src.law_eval
```
