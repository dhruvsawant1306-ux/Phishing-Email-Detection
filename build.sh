#!/usr/bin/env bash

pip install -r requirements.txt

mkdir -p dataset

curl -L "https://drive.google.com/uc?export=download&id=180TKfpkf4V8GDjsfVUiBvFx2oMm9cdH6" -o dataset/combined_data.csv

python train_model.py