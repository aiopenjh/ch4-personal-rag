# 오프라인 가상 자료

lifespan이 파일이 없을 때만 offline_policies.json(3개), offline_catalog.json(4개), offline_golden_qa.json(4개)을 생성한다. 기존 파일을 덮지 않는다. 모두 새로 만든 가상 학습 자료이며 실제 법령·공고·상품·실사용 로그가 아니다.

공식 요구 파일 data/korean_products.json 1,000건은 아직 준비하지 않았다. 주제 재사용 허용만으로 이 요건을 법령 청크1,000개로 바꾸지 않는다. 합성1,000건은 테스트 프로세스 안에서만 생성하는 알고리즘 검증 자료다.
