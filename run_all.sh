#!/bin/bash
# Severe Rejection 二値分類 一括実行スクリプト
# 使い方: このフォルダ内で  bash run_all.sh
set -e
cd "$(dirname "$0")"

echo "=== 1/3 モデル比較 + 並べ替え検定 (classify_rejection.py) ==="
python3 -u classify_rejection.py

echo
echo "=== 2/3 ROC曲線 + 特徴量ランキング (classify_plots.py) ==="
python3 -u classify_plots.py

echo
echo "=== 3/3 SHAP bar/dot plot (shap_best.py) ==="
python3 -u shap_best.py

echo
echo "=== 完了。生成物: ==="
ls -1 *.png *.csv
