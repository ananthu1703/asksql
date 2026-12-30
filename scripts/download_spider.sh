#!/usr/bin/env bash
# Download the official Spider 1.0 release (CC BY-SA 4.0) into data/raw/spider.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
uv run gdown 1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J -O data/raw/spider.zip
unzip -q -o data/raw/spider.zip -d data/raw
[ -d data/raw/spider ] || mv data/raw/spider_data data/raw/spider
rm data/raw/spider.zip
echo "Spider is in data/raw/spider"
