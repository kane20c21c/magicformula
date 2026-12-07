"""테느포트 (케인 2026-12-06 명명) — 거래대금 상위 300 으로 배운 10일 횡단면 모델의 운영 코드.

열흘포트 → 텐포트 → 테느포트. 피처 정의 정본 = 이 패키지 (`features.py`). 연구(korean_mkt_study/xs_horizon)는
이 코드를 import 해 재현을 확인한다 — 운영은 연구 폴더를 읽지 않는다 (한 방향 원칙).
재료는 전부 LLV (읽기 전용): 패널 · month_end · dart_annual · krx_sector_members · issue_status · groups/top300.
"""
