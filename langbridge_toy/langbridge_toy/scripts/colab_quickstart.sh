#!/usr/bin/env bash
set -e

pip install -r requirements.txt

python -m src.train --lang_train en --n_train 200 --epochs 1 --batch_size 2 --lr 2e-4 --out_dir runs/demo
python -m src.eval --run_dir runs/demo --langs en sw bn ja --n_eval 50

cat runs/demo/eval.json
