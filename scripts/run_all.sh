#!/bin/bash
# Generates the data of all the accuracy tests and measures them with measure.py.
#
# Every test writes into its own directory <root>/<test>, where <test> is the mode
# name of measure.py:
#   1d        rs_test_1d
#   params    rs_test_params
#   circular  circular_distributions
#   spherical spherical_distributions
#   2d        rs_test_2d
#   3d        rs_test_3d
#   4d        rs_test_4d
#   5d        rs_test_5d
# Each test is run for all four buffers (rsdef, rsadv, rsbox, rspav).
#
# Output:
#   <root>/<test>/               data files of the test
#   <root>/logs/<test>-<buffer>.log   output of the test programs
#   <root>/results/<test>.txt    output of measure.py
#   <root>/results/<test>.csv    results of measure.py as a table
#
# Usage:
#   ./run_all.sh [options] [test ...]
#
#   test ...          tests to process (default: all of them), e.g. ./run_all.sh 1d 2d
#   -r, --root DIR    root directory of the data (default: /kaiser/importance)
#   -i, --iter N      iterations per sample count (default: 10)
#   -j, --jobs N      buffers of one test generated in parallel (default: 4)
#   --no-run          do not generate the data, only measure the existing ones
#   --no-measure      only generate the data
#   --no-build        do not rebuild the test programs
#   -h, --help        this help
#
# Additional options of measure.py can be passed in the MEASURE_ARGS variable, e.g.
#   MEASURE_ARGS="--tests --jobs 4" ./run_all.sh --no-run

ALL_TESTS="1d params circular spherical 2d 3d 4d 5d"
BUFFERS="rsdef rsadv rsbox rspav"

ROOT=/kaiser/importance
ITERATIONS=10
JOBS=4
RUN=1
MEASURE=1
BUILD=1
TESTS=""

while [ $# -gt 0 ]; do
    case "$1" in
        -r|--root)    ROOT="$2"; shift 2 ;;
        -i|--iter)    ITERATIONS="$2"; shift 2 ;;
        -j|--jobs)    JOBS="$2"; shift 2 ;;
        --no-run)     RUN=0; shift ;;
        --no-measure) MEASURE=0; shift ;;
        --no-build)   BUILD=0; shift ;;
        -h|--help)    sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*)           echo "Unknown option: $1" >&2; exit 1 ;;
        *)            TESTS="$TESTS $1"; shift ;;
    esac
done

[ -z "$TESTS" ] && TESTS="$ALL_TESTS"

SCRIPTS="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="$SCRIPTS/../build"

program_of() {
    case "$1" in
        1d)       echo rs_test_1d ;;
        params)   echo rs_test_params ;;
        circular) echo circular_distributions ;;
        spherical) echo spherical_distributions ;;
        2d)       echo rs_test_2d ;;
        3d)       echo rs_test_3d ;;
        4d)       echo rs_test_4d ;;
        5d)       echo rs_test_5d ;;
        *)        return 1 ;;
    esac
}

flag_of() {
    case "$1" in
        rsdef) echo "" ;;
        rsadv) echo "-a" ;;
        rsbox) echo "-b" ;;
        rspav) echo "-p" ;;
    esac
}

for test in $TESTS; do
    if ! program_of "$test" > /dev/null; then
        echo "Unknown test: $test (available: $ALL_TESTS)" >&2
        exit 1
    fi
done

if ! mkdir -p "$ROOT/logs" "$ROOT/results"; then
    echo "Cannot create $ROOT" >&2
    exit 1
fi

# python with the packages required by measure.py
PYTHON=python3
[ -x "$SCRIPTS/.venv/bin/python" ] && PYTHON="$SCRIPTS/.venv/bin/python"

FAILED=""
START=$(date +%s)

echo "Root directory: $ROOT"
echo "Tests:          $(echo $TESTS)"
df -h "$ROOT" | awk 'NR == 2 { print "Free space:     " $4 " on " $6 }'
echo

# ------------------------------------------------------------------------------------------
# data generation
# ------------------------------------------------------------------------------------------
if [ $RUN -eq 1 ]; then
    if [ $BUILD -eq 1 ]; then
        programs=""
        for test in $TESTS; do
            programs="$programs $(program_of "$test")"
        done

        echo "Building$programs ..."
        if ! make -C "$BUILD_DIR" -j 4 $programs > "$ROOT/logs/build.log" 2>&1; then
            echo "Build failed, see $ROOT/logs/build.log" >&2
            exit 1
        fi
    fi

    for test in $TESTS; do
        program="$BUILD_DIR/$(program_of "$test")"
        data="$ROOT/$test"
        mkdir -p "$data"

        echo "[$(date +%H:%M:%S)] Generating '$test' into $data"
        test_start=$(date +%s)

        running=0
        pids=""
        for buffer in $BUFFERS; do
            log="$ROOT/logs/$test-$buffer.log"
            (
                # shellcheck disable=SC2046
                if "$program" -i "$ITERATIONS" -d "$data" $(flag_of "$buffer") > "$log" 2>&1; then
                    echo "    $buffer done"
                else
                    echo "    $buffer FAILED, see $log"
                    exit 1
                fi
            ) &
            pids="$pids $!:$buffer"

            running=$((running + 1))
            if [ "$running" -ge "$JOBS" ]; then
                for entry in $pids; do
                    wait "${entry%%:*}" || FAILED="$FAILED $test/${entry##*:}"
                done
                running=0
                pids=""
            fi
        done

        for entry in $pids; do
            wait "${entry%%:*}" || FAILED="$FAILED $test/${entry##*:}"
        done

        echo "    $(du -sh "$data" | cut -f1) in $(( $(date +%s) - test_start )) s"
    done
    echo
fi

# ------------------------------------------------------------------------------------------
# measurement
# ------------------------------------------------------------------------------------------
if [ $MEASURE -eq 1 ]; then
    for test in $TESTS; do
        data="$ROOT/$test"
        if [ ! -d "$data" ]; then
            echo "[$(date +%H:%M:%S)] Skipping measurement of '$test', $data does not exist"
            FAILED="$FAILED $test/measure"
            continue
        fi

        echo "[$(date +%H:%M:%S)] Measuring '$test'"
        # shellcheck disable=SC2086
        if "$PYTHON" "$SCRIPTS/measure.py" "$test" --data "$data" --iterations "$ITERATIONS" \
                --csv "$ROOT/results/$test.csv" $MEASURE_ARGS > "$ROOT/results/$test.txt" 2>&1; then
            echo "    results in $ROOT/results/$test.txt and $test.csv"
        else
            echo "    FAILED, see $ROOT/results/$test.txt"
            FAILED="$FAILED $test/measure"
        fi
    done
    echo
fi

echo "Finished in $(( ($(date +%s) - START) / 60 )) min"
if [ -n "$FAILED" ]; then
    echo "Failed:$FAILED"
    exit 1
fi
