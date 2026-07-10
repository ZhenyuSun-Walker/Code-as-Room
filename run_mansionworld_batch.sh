#!/usr/bin/env bash

cd "$(dirname "$0")" || exit 1

for image in data/MansionWorld/mansionworld_100/{035..055}_*.png; do
    echo "正在处理：$image"

    python run_pipeline.py \
        --image "$image" \
        --output-dir /home/ma-user/Projects/Code-as-Room/outputs \
        --config pipeline_config.local.json
done
