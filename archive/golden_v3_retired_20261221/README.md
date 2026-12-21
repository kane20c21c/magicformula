# 황금률 v3 (COMBINED-v3-2026-08) — 퇴역 보관 (2026-12-21 케인)

**왜.** 11년 point-in-time 재검증에서 매매 신호로서 근거가 없었다 — 2016~2026 CAGR −3.7%·MDD −55.9%, 승격 검증 구간(2023-05~2026-08)에서만
이익 (이익 종목이 슬롯을 잠그는 구조라 시작일에 따라 결과가 뒤집힘). 정본 기록 = `korean_mkt_study/golden_state/VARIABLE_REVIEW.md`,
`CLAUDE.md` §1. 케인 '방향1': 노출을 모두 중단하고, 연구로 근거가 생긴 신규 매수 보류 조건을 `buy_hold/` 로 새로 만들었다.

**여기 있는 것** (삭제하지 않고 그대로 옮김 — import 경로가 `magic_formula.*` 라 이 폴더에서는 바로 돌지 않는다)

| 종전 위치 | 무엇 |
|---|---|
| `magic_formula/_vault.py · config.py · main.py` | LLV 진입점·전략 yaml 로더·백테스트 CLI |
| `magic_formula/daily/` | 데일리 시그널 러너 (+ Wyckoff 게이트 3변형 그림자 `gate_shadow`) |
| `magic_formula/signals · simulator · optimizer · metrics · data` | 진입·청산 규칙, 시뮬레이터, 그리드, 성과지표, 수집 |
| `magic_formula/analysis/backtest.py` | 분석 트랙 진입점 |
| `magic_formula/__init__.py · analysis/__init__.py` | 옮기기 직전 사본 (원래 자리는 최소 파일로 바뀜) |
| `scripts/` | daily_signal · daily_extended_signal · run_analysis · update_strategy · validate_* · redesign_from_pos52 |
| `configs/` | active_strategy(.yaml · _v1 · _v2) · area_specs · history |
| `tests/` | test_config · test_gate_shadow · test_signals · test_simulator · test_vault |

**남긴 것.** `magic_formula/indicators.py` · `magic_formula/analysis/`(backtest 제외 — 연구 s6 가 import) · `configs/classification.yaml` ·
`scripts/generate_classification.py` (MOp 섹터 분류 — 황금률과 무관하게 계속 쓴다).

**되살리려면.** `git mv` 로 원래 자리에 돌려놓고 `magic_formula/__init__.py`·`analysis/__init__.py` 를 이 폴더의 사본으로 덮는다.
산출물 `output/signals/daily_*signal_*.json` 은 git 밖이라 그대로 남아 있다 (새로 생기지 않을 뿐).

**끝난 것.** Wyckoff 게이트 3변형 그림자(2026-10-30 WR-a, `output/gate_shadow/`) 는 데일리 러너와 함께 기록을 멈췄다 — 판정 전 종료.
