#!/bin/sh
# Runs the benchmark and converts its output into a CSV table, all arguments are passed
# to the benchmark application, e.g.
#   ./bench_run.sh --benchmark_filter='^3d/'
#   ./bench_run.sh --quick
# See the header of tests/benchmark.cpp for the names of benchmarks and additional options.
#
# The results are written to bench.json and bench.csv, another name can be set by the BENCH_OUT
# variable, so that several runs do not overwrite each other, e.g.
#   BENCH_OUT=bench-3d ./bench_run.sh --full-sweep --benchmark_filter='^3d/'
OUT="${BENCH_OUT:-bench}"

sudo cpupower frequency-set --governor performance > /dev/null 2>&1
../build/benchmark --benchmark_out="$OUT.json" --benchmark_out_format=json "$@"
sudo cpupower frequency-set --governor powersave > /dev/null 2>&1

python3 bench_table.py "$OUT.json" --csv "$OUT.csv"

# to get pgfplots coordinates (samples,time) of selected series run e.g.:
# python3 bench_table.py bench.json --pgfplots --only 3d/gmm/rspav
