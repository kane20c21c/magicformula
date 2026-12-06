#!/bin/zsh
# A 단계 참고 구간 — 4단계와 같은 재학습 일정 (① 6개월 2024-01~2025-09 · ② 분기 2025-10~2026-12-04), 길이 5·10·15 (케인 2026-12-06 연도별 비교)
#   cd korean_mkt_study && zsh xs_horizon/run_a_ref.sh
for h in 5 10 15; do
  ( python3 xs_horizon/wf_a.py --h $h --threads 3 --folds 2024-01-01 2024-07-01 2025-01-01 2025-07-01 --fold-months 6 --eval-end 2025-09-30 --tag h1 > xs_horizon/out/uni_a/wfa_${h}_h1.log 2>&1
    python3 xs_horizon/wf_a.py --h $h --threads 3 --folds 2025-10-01 2026-01-01 2026-04-01 2026-07-01 2026-10-01 --fold-months 3 --eval-end 2026-12-04 --tag h2b > xs_horizon/out/uni_a/wfa_${h}_h2b.log 2>&1 ) &
done
wait
echo "끝 $(date +%H:%M)"
