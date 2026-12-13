#!/bin/bash
#
# PROBE for issue #943 — what does the rebuilt store cost, and what does it
# cost WITHOUT ast_json? Builds the first N corpus rows into a scratch store
# (parse + shred + clauses + verb_klaso + dependency_arcs), times every stage,
# then measures on-disk size with and without the blob and projects to the full
# corpus. It touches NOTHING live: the output is data/staging/probe_943/.
#
# Why: the new lossless v2 blob is ~2.25x the live one (22 KB vs 9.8 KB on
# identical sentences), which projects to ~75 GB uncompressed. The decision in
# #943 needs the real compressed size and the real stage times, not arithmetic.
#
# Stages (each leaves a marker; re-running skips finished ones):
#   1 build      first N rows -> probe.db           (N=200000 -> ~3-6 min)
#   2 clauses    build_clause_table.py
#   3 verb_klaso finalize_reparsed_store.py --verb-klaso (needs a live store to attach)
#   4 dep_arcs   build_dependency_arcs.py
#   5 measure    scripts/eval/probe_store_size.py -> report.json
#
# Usage:
#   ./scripts/pipeline/probe_store_943.sh                 # run / resume, N=200000
#   ./scripts/pipeline/probe_store_943.sh --rows 500000   # a larger probe
#   ./scripts/pipeline/probe_store_943.sh --fresh         # discard the probe and start over
#
# Run it in its own terminal. Monitor: tail -f logs/probe943_*.log
#
set -e
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

if [ -d ".venv" ]; then source .venv/bin/activate
elif [ -d "venv" ]; then source venv/bin/activate
else echo "no venv found"; exit 1; fi

ROWS=200000
FRESH=0
while [ $# -gt 0 ]; do
    case "$1" in
        --rows)  ROWS="$2"; shift 2 ;;
        --fresh) FRESH=1; shift ;;
        *) echo "unknown argument: $1"; exit 1 ;;
    esac
done

LIVE_DB="data/indexes/duckdb_store.db"
STATE="data/staging/probe_943"
PROBE="$STATE/probe.db"
REPORT="$STATE/report.json"
TIMES="$STATE/stage_seconds.txt"

mkdir -p logs "$STATE"
LOG="logs/probe943_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
log() { echo "[$(date +%H:%M:%S)] $*"; }

if [ "$FRESH" = "1" ]; then
    log "--fresh: removing $STATE"
    rm -rf "$STATE"; mkdir -p "$STATE"
fi
[ -f "$LIVE_DB" ] || { echo "missing $LIVE_DB (needed read-only for verb_klaso and the comparison)"; exit 1; }

# Blobs for N rows: ~25 KB each uncompressed, plus derived tables; 25 GB is generous for 200k.
NEED_GB=$(( ROWS / 10000 + 15 ))
"$PROJECT_ROOT/scripts/util/preflight_disk.sh" "$NEED_GB" "store-size probe for #943 ($ROWS rows)" || exit 1

done_stage() { [ -f "$STATE/$1.done" ]; }
mark_stage() { touch "$STATE/$1.done"; log "STAGE $1 done (${2}s)"; echo "$1 $2" >> "$TIMES"; }
timed() { # timed <stage> <command...>
    local stage="$1"; shift
    local t0=$SECONDS
    "$@"
    mark_stage "$stage" $(( SECONDS - t0 ))
}

log "=== #943 PROBE START: $ROWS rows (log: $LOG) ==="

if ! done_stage build; then
    RESUME=""; [ -f "$PROBE" ] && RESUME="--resume" && log "  probe exists - resuming"
    log "STAGE 1/5 build: first $ROWS corpus rows -> $PROBE"
    KLARECO_DUCK="$PROBE" timed build \
        python scripts/index/build_duckdb_store.py --limit "$ROWS" --skip-whoosh --skip-ontology $RESUME
fi

if ! done_stage clauses; then
    log "STAGE 2/5 clauses"
    timed clauses python scripts/index/build_clause_table.py --duckdb-path "$PROBE"
fi

if ! done_stage verb_klaso; then
    log "STAGE 3/5 verb_klaso"
    timed verb_klaso python scripts/index/finalize_reparsed_store.py \
        --new-db "$PROBE" --live-db "$LIVE_DB" --verb-klaso
fi

if ! done_stage dep_arcs; then
    log "STAGE 4/5 dep_arcs"
    timed dep_arcs python scripts/index/build_dependency_arcs.py \
        --duckdb-path "$PROBE" --apply --fresh
fi

log "STAGE 5/5 measure"
python scripts/eval/probe_store_size.py --probe "$PROBE" --live "$LIVE_DB" \
    --output "$REPORT" --min-rows $(( ROWS / 4 ))

# Stage times -> full-corpus estimate (linear in rows; the build is the only
# stage that is not strictly linear because of the shared parse cache).
if [ -f "$TIMES" ]; then
    N=$(python - <<EOF
import duckdb
print(duckdb.connect("$PROBE", read_only=True).execute("select count(*) from sentences").fetchone()[0])
EOF
)
    log "=== stage seconds for $N rows -> estimate for 4,624,110 rows ==="
    while read -r name secs; do
        est=$(python -c "print(round($secs * 4624110 / $N / 3600, 2))")
        printf '  %-12s %6ss  ->  ~%s h\n' "$name" "$secs" "$est"
    done < "$TIMES"
fi
log "=== PROBE DONE. Report: $REPORT   Log: $LOG ==="
log "Delete the probe when finished:  rm -rf $STATE"
