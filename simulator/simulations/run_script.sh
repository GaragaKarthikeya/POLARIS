#!/bin/bash

figure=$1
max_workers=${2:-8}


if [ "$figure" = "figure8" ]; then
    cd simulator
    python3 exp1_figure8.py --max-workers "$max_workers"
    cd ../scripts_result_processor
    python3 script_result_process_exp.py figure8
elif [ "$figure" = "figure10" ]; then
    cd simulator
    python3 exp3_figure10.py --max-workers "$max_workers"
    cd ../scripts_result_processor
    python3 script_result_process_exp.py figure10
else
    echo "Usage: $0 {figure8|figure10} [max-workers]"
    exit 1
fi
