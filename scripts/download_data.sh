#!/bin/bash
# Download and extract COCO 2017 dataset (~20GB)
# Run from the project root: bash scripts/download_data.sh

set -e

wget -q http://images.cocodataset.org/zips/train2017.zip
wget -q http://images.cocodataset.org/zips/val2017.zip
wget -q http://images.cocodataset.org/annotations/annotations_trainval2017.zip

unzip -q train2017.zip
unzip -q val2017.zip
unzip -q annotations_trainval2017.zip

echo "Done. Expected structure:"
echo "  train2017/"
echo "  val2017/"
echo "  annotations/"
