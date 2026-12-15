"""evalkit — 연구 검증 도구 (체크 칸 ⑥ DSR · 시도 기록부). 연구 전용: 운영 코드(swing/ · SP paper)에서 import 하지 말 것.

근거·사용법: 각 모듈 docstring, 볼트 '연구 노트 검증 체크 칸 v1'.
"""
# 주의: 함수 deflated_sharpe 는 여기서 다시 내보내지 않는다 — 같은 이름의 하위 모듈(evalkit.deflated_sharpe)을
#       가려서 `import evalkit.deflated_sharpe as d` 가 함수를 받게 된다. 함수는 evalkit.deflated_sharpe.deflated_sharpe.
from .deflated_sharpe import (DSRReport, annualize_sr, dsr_from_trials,  # noqa: F401
                              dsr_grid, dsr_paired, effective_n_trials, equity_to_returns,
                              expected_max_sharpe, min_track_record_length,
                              probabilistic_sharpe, sharpe_ratio, skew_kurt)
from .trial_ledger import TrialLedger  # noqa: F401
