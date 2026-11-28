"""개인 오프라인 배선용 가상 자료. 실제 법령·상품·공식1000건 데이터가 아니다."""
import json
from pathlib import Path


POLICIES = [
    {"doc_id": "SYN-P01", "title": "[가상] 상담 예약", "department": "상담팀",
     "text": "[가상 학습자료] 주거 상담 예약은 예약표에 희망 시간을 적어 신청합니다. "
             "상담팀은 예약표를 확인하고 준비할 서류 목록을 안내합니다. 개인정보가 든 실제 계약서는 이 실습에 올리지 않습니다. "
             "이 안내는 법률상 기한이나 의무를 정하지 않는 가상 운영 예시입니다."},
    {"doc_id": "SYN-P02", "title": "[가상] 시설 점검", "department": "시설팀",
     "text": "[가상 학습자료] 시설 점검 예약은 점검표의 장소와 희망 시간을 적어 신청합니다. "
             "시설팀은 가상 점검표를 확인합니다. 상담팀 예약표와 구분하며 실제 수리비나 배상액은 다루지 않습니다."},
    {"doc_id": "SYN-P03", "title": "[가상] 입주 서류", "department": "입주팀",
     "text": "[가상 학습자료] 입주팀 안내표에는 모의 서류 이름과 접수 순서가 있습니다. "
             "샘플 확인을 마치면 접수 상태를 표시합니다. 실제 모집공고나 입주자격을 설명하는 자료가 아닙니다."},
]

CATALOG = [
    {"product_id": "SYN-C01", "name": "[가상] 주거 상담 안내", "model_code": "HOME-ADV-001",
     "category": "상담", "price": 10000, "description": "상담 예약과 준비 서류를 안내하는 가상 학습 서비스",
     "spec": "모의 상담 1회 / 예약 안내", "fictional": True},
    {"product_id": "SYN-C02", "name": "[가상] 시설 점검 안내", "model_code": "HOME-FAC-001",
     "category": "시설", "price": 20000, "description": "시설 점검표 작성 순서를 안내하는 가상 학습 서비스",
     "spec": "모의 점검 1회 / 점검표 안내", "fictional": True},
    {"product_id": "SYN-C03", "name": "[가상] 입주 서류 안내", "model_code": "HOME-DOC-001",
     "category": "서류", "price": 15000, "description": "입주용 모의 서류 목록을 확인하는 가상 학습 서비스",
     "spec": "가상 서류 3종 / 접수 안내", "fictional": True},
    {"product_id": "SYN-C04", "name": "[가상] 상담 심화 안내", "model_code": "HOME-ADV-002",
     "category": "상담", "price": 30000, "description": "상담 기록과 추가 질문을 정리하는 가상 학습 서비스",
     "spec": "모의 상담 2회 / 질문 정리", "fictional": True},
]

GOLDEN_QA = [
    {"id": "SYN-Q01", "type": "exact_keyword", "question": "HOME-ADV-001 안내를 찾아줘",
     "reference": "주거 상담 안내", "required_ids": ["SYN-C01"]},
    {"id": "SYN-Q02", "type": "single_hop", "question": "시설 점검표 작성 안내가 필요해",
     "reference": "시설 점검 안내", "required_ids": ["SYN-C02"]},
    {"id": "SYN-Q03", "type": "single_hop", "question": "입주 서류 목록 접수 안내",
     "reference": "입주 서류 안내", "required_ids": ["SYN-C03"]},
    {"id": "SYN-Q04", "type": "multi_hop", "question": "상담 예약 안내와 시설 점검표 안내를 각각 찾아줘",
     "reference": "상담 예약 안내와 시설 점검 안내", "required_ids": ["SYN-C01", "SYN-C02"]},
]


def prepare_samples(data_dir: Path):
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("offline_policies.json", POLICIES), ("offline_catalog.json", CATALOG),
                       ("offline_golden_qa.json", GOLDEN_QA)):
        path = data_dir / name
        if not path.exists():
            with path.open("x", encoding="utf-8") as stream:
                json.dump(rows, stream, ensure_ascii=False, indent=2)
