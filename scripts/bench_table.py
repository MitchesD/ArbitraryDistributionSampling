#!/usr/bin/env python3
"""
Converts output of the benchmark application (JSON) into a CSV table and pgfplots coordinates.

    ../build/benchmark --benchmark_out=bench.json --benchmark_out_format=json
    ./bench_table.py bench.json --csv bench.csv
    ./bench_table.py bench.json --pgfplots --only 3d/gmm

Benchmarks are named <dimension>/<distribution>/<method>/<phase>/<samples>, times are reported in
the time unit of the benchmark (milliseconds). Mean and standard deviation are taken from the
aggregates of the repetitions; when a benchmark has no repetitions the single measurement is used.
"""

import argparse
import csv
import json
import sys
from collections import OrderedDict

# keys of a benchmark entry which are not user counters
STANDARD_KEYS = {
    "name", "family_index", "per_family_instance_index", "run_name", "run_type", "repetitions",
    "repetition_index", "threads", "iterations", "real_time", "cpu_time", "time_unit",
    "aggregate_name", "aggregate_unit", "error_occurred", "error_message", "label",
}


def parse_name(run_name):
    """Splits '<group>/<distribution>/<method...>/<phase>/<samples>[/repeats:N]'."""
    parts = [p for p in run_name.split("/") if not p.startswith("repeats:")]
    samples = None
    if parts and parts[-1].isdigit():
        samples = int(parts.pop())

    phase = parts.pop() if len(parts) > 2 else ""
    group = parts[0] if parts else ""
    distribution = parts[1] if len(parts) > 1 else ""
    method = "/".join(parts[2:])
    return group, distribution, method, phase, samples


def load(path, time_key):
    with open(path) as file:
        data = json.load(file)

    rows = OrderedDict()
    for entry in data.get("benchmarks", []):
        run_name = entry.get("run_name", entry["name"])
        row = rows.setdefault(run_name, {"aggregated": False})

        if entry.get("error_occurred"):
            row["error"] = entry.get("error_message", "error")
            continue

        counters = {k: v for k, v in entry.items() if k not in STANDARD_KEYS and isinstance(v, (int, float))}
        if entry.get("run_type") == "aggregate":
            aggregate = entry.get("aggregate_name")
            if aggregate == "mean":
                row["mean"] = entry[time_key]
                row["unit"] = entry.get("time_unit", "")
                row["counters"] = counters
                row["aggregated"] = True
            elif aggregate == "stddev":
                row["stddev"] = entry[time_key]
        elif not row["aggregated"]:
            # plain measurement, used only when there are no aggregates
            row.setdefault("values", []).append(entry[time_key])
            row["unit"] = entry.get("time_unit", "")
            row["counters"] = counters

    table = []
    for run_name, row in rows.items():
        group, distribution, method, phase, samples = parse_name(run_name)
        values = row.get("values", [])
        mean = row.get("mean", sum(values) / len(values) if values else None)
        table.append({
            "group": group, "distribution": distribution, "method": method, "phase": phase,
            "samples": samples, "mean": mean, "stddev": row.get("stddev"), "unit": row.get("unit", ""),
            "counters": row.get("counters", {}), "error": row.get("error", ""),
        })

    return table


def write_csv(table, stream):
    counter_names = sorted({name for row in table for name in row["counters"]})
    writer = csv.writer(stream)
    writer.writerow(["dimension", "distribution", "method", "phase", "samples", "mean", "stddev", "unit"]
                    + counter_names + ["error"])
    for row in table:
        writer.writerow([row["group"], row["distribution"], row["method"], row["phase"], row["samples"],
                         "" if row["mean"] is None else f"{row['mean']:.9g}",
                         "" if row["stddev"] is None else f"{row['stddev']:.9g}", row["unit"]]
                        + [f"{row['counters'][name]:.9g}" if name in row["counters"] else "" for name in counter_names]
                        + [row["error"]])


def write_pgfplots(table, stream):
    series = OrderedDict()
    for row in table:
        key = "/".join(p for p in (row["group"], row["distribution"], row["method"], row["phase"]) if p)
        if row["error"]:
            series.setdefault(key, None)
        elif row["mean"] is not None and series.get(key, []) is not None:
            series.setdefault(key, []).append((row["samples"], row["mean"]))

    for key, points in series.items():
        stream.write(f"% {key}\n")
        if points is None:
            stream.write("% skipped\n")
        else:
            stream.write("".join(f"({samples},{mean:.6g})" for samples, mean in points) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", help="JSON output of the benchmark application")
    parser.add_argument("--csv", metavar="FILE", help="write CSV table into the file ('-' for standard output)")
    parser.add_argument("--pgfplots", action="store_true", help="print pgfplots coordinates (samples,time) of every series")
    parser.add_argument("--only", metavar="TEXT", action="append", default=[],
                        help="keep only benchmarks whose name contains the text, may be repeated")
    parser.add_argument("--real-time", action="store_true", help="use wall clock time instead of CPU time")
    args = parser.parse_args()

    table = load(args.input, "real_time" if args.real_time else "cpu_time")
    if args.only:
        def name(row):
            return "/".join((row["group"], row["distribution"], row["method"], row["phase"]))
        table = [row for row in table if any(text in name(row) for text in args.only)]

    if args.csv == "-" or (not args.csv and not args.pgfplots):
        write_csv(table, sys.stdout)
    elif args.csv:
        with open(args.csv, "w", newline="") as file:
            write_csv(table, file)

    if args.pgfplots:
        write_pgfplots(table, sys.stdout)

    errors = sum(1 for row in table if row["error"])
    if errors:
        print(f"{errors} benchmark runs were skipped, see the error column", file=sys.stderr)


if __name__ == "__main__":
    main()
