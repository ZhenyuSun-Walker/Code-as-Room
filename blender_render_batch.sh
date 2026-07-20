#!/usr/bin/env bash

shopt -s nullglob

for num in $(seq -w 021 100); do
    scripts=(outputs/*_"${num}"_*/stage12_render/render_output.py)

    if ((${#scripts[@]} == 0)); then
        echo "[跳过] 没有找到编号 ${num}"
        continue
    fi

    for script in "${scripts[@]}"; do
        echo "[运行] $script"

        if taskset -c 0-8 blender -b --python "$script"; then
            echo "[完成] $script"
        else
            echo "[失败] $script" >&2
        fi
    done
done