#!/bin/zsh
# 5단계 ⑤ B 넓게 배우고 유니버스에서 고르기 — 4단계와 같은 재학습 일정으로 6판 (케인 2026-12-06 "B부터" — 학습 = 거래대금 허들 통과 전 종목, 고르기 = 유니버스)
#   개발: 학습 4년 2019H1~ · 3년 2018H1~ (6개월, 2023 말까지)
#   ①  h1 : 2024-01 · 07 · 2025-01 · 07 (6개월, 2025-09-30 까지)
#   ②  h2b: 2025-10 · 2026-01 · 04 · 07 · 10 (분기, 2026-12-04 까지)
#   cd korean_mkt_study && zsh xs_horizon/run_uni_wide.sh
set -e
W="python3 xs_horizon/walkforward.py --univ uni_wide --h 10 --targets T1 T3 T3k"
L=xs_horizon/out/uni_wide
for y in 4 3; do
  ${=W} --train-years $y > $L/wf_dev_y$y.log 2>&1
  ${=W} --train-years $y --folds 2024-01-01 2024-07-01 2025-01-01 2025-07-01 --fold-months 6 --eval-end 2025-09-30 --tag h1 > $L/wf_h1_y$y.log 2>&1
  ${=W} --train-years $y --folds 2025-10-01 2026-01-01 2026-04-01 2026-07-01 2026-10-01 --fold-months 3 --eval-end 2026-12-04 --tag h2b > $L/wf_h2b_y$y.log 2>&1
  echo "y$y 끝 $(date +%H:%M)"
done
