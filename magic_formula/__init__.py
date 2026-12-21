"""
magic_formula
=============
2026-12-21 (케인) — 황금률(v3 COMBINED) 퇴역. 데일리 시그널·백테스트·시뮬레이터·설정 로더(_vault·config·main·daily·
signals·simulator·optimizer·metrics·data·analysis/backtest)는 ``archive/golden_v3_retired_20261221/`` 로 옮겼다.

남은 것 (연구가 import 하는 라이브러리):
- ``magic_formula.indicators``            : 기술지표 헬퍼 (RSI/MACD/BB/ATR/OBV ...) — golden_state s6·s14·s15·s16·s22
- ``magic_formula.analysis.*_variants``   : 영역 점수 변형 함수 — golden_state s6
- ``magic_formula.analysis.area_scores``  : (퇴역한) 4영역 점수 정의 — 기록·연구 재현용, 운영에서 쓰지 않는다
- ``magic_formula.analysis.ic_framework`` : IC 계산 헬퍼

⚠ 운영 코드에서 이 패키지를 새로 쓰지 말 것. 신규 매수 보류 표식은 ``buy_hold/`` 다.
"""
