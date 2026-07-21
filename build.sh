#!/usr/bin/env bash

set -e

echo "Installing dependencies..."
pip install -r requirements.txt
pip install gdown

echo "Creating model folder..."
mkdir -p model

echo "Downloading model..."
gdown 190KoQVJiz2DGk0DkgVtTClK1r8dGJ1H5 -O model/model.pkl

echo "Downloading vectorizer..."
gdown 1BslSs-Gu21xIdJT6-fikbYyyP-CmjDRE -O model/vectorizer.pkl

echo "Done!"