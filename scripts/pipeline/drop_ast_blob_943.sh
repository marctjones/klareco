#!/bin/bash
#
# DROP THE STORED PARSE TREES (#943): build aside, verify, swap, keep a backup.
#
# What it does: writes data/indexes/duckdb_store_noblob.db (every table copied,
# `sentences` rewritten WITHOUT ast_json), verifies it against the live store,
# then swaps it in. The old store is KEPT as data/indexes/duckdb_store_pre943.db;
# nothing is deleted. Delete the backup yourself once you are satisfied (that is
# the step that reclaims the ~30 GB).
#
# Retrieval then parses each top-k candidate from `text` on demand (the default
# since #943). The Whoosh index only holds text and is untouched.
#
# BEFORE YOU RUN IT (recommended, ~40 min total): run the paired benchmark so
# there is a stored-tree arm to compare against. After the swap the stored-tree
# arm only exists in the backup (pass --duckdb-path to the backup to use it).
#   KLARECO_PARSE_ON_DEMAND=0 python scripts/eval/multi_reranker_bench.py ...
#   KLARECO_PARSE_ON_DEMAND=1 python scripts/eval/multi_reranker_bench.py ...
#
# Usage:
#   ./scripts/pipeline/drop_ast_blob_943.sh            # build, verify, swap
#   ./scripts/pipeline/drop_ast_blob_943.sh --build-only   # stop before the swap
#   ./scripts/pipeline/drop_ast_blob_943.sh --fresh    # rebuild the aside copy
#
# Monitor: tail -f logs/drop_blob943_*.log
#
set -e
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

if [ -d ".venv" ]; then source .venv/bin/activate
elif [ -d "venv" ]; then source venv/bin/activate
else echo "no venv found"; exit 1; fi

LIVE_DB="data/indexes/duckdb_store.db"
NEW_DB="data/indexes/duckdb_store_noblob.db"
BACKUP_DB="data/indexes/duckdb_store_pre943.db"
WHOOSH="data/indexes/whoosh_v2"

BUILD_ONLY=0; FRESH=""
for a in "$@"; do
    case "$a" in
        --build-only) BUILD_ONLY=1 ;;
        --fresh) FRESH="--fresh" ;;
        *) echo "unknown argument: $a"; exit 1 ;;
    esac
done

mkdir -p logs
LOG="logs/drop_blob943_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
log() { echo "[$(date +%H:%M:%S)] $*"; }

[ -f "$LIVE_DB" ] || { echo "missing $LIVE_DB"; exit 1; }
if [ -f "$BACKUP_DB" ]; then
    echo "$BACKUP_DB already exists - a previous run swapped. Inspect or delete it first."
    exit 1
fi
# The aside copy is ~12-20 GB (no blobs); 40 GB leaves room for the rebuild's indexes.
"$PROJECT_ROOT/scripts/util/preflight_disk.sh" 40 "blob-less store copy for #943" || exit 1

if ls results/p943_*summary.json >/dev/null 2>&1; then
    log "paired benchmark results found in results/p943_*"
else
    log "NOTE: no results/p943_*summary.json - the paired benchmark has not been run."
    log "      After the swap the stored-tree arm lives only in $BACKUP_DB."
fi

log "=== BUILD the blob-less copy (reads the live store read-only) ==="
python scripts/index/drop_ast_blob_943.py --live "$LIVE_DB" --out "$NEW_DB" $FRESH

if [ "$BUILD_ONLY" = "1" ]; then
    log "--build-only: stopping before the swap. New store: $NEW_DB"
    exit 0
fi

log "=== SWAP (live -> $BACKUP_DB, new -> live) ==="
mv "$LIVE_DB" "$BACKUP_DB"
[ -f "$LIVE_DB.wal" ] && mv "$LIVE_DB.wal" "$BACKUP_DB.wal"
mv "$NEW_DB" "$LIVE_DB"
[ -f "$NEW_DB.wal" ] && mv "$NEW_DB.wal" "$LIVE_DB.wal"

log "preflight on the swapped-in store (loud)"
if ! python -m klareco.preflight --duckdb-path "$LIVE_DB" --whoosh-index-dir "$WHOOSH"; then
    log "!!! preflight FAILED - rolling the swap back"
    mv "$LIVE_DB" "$NEW_DB"
    [ -f "$LIVE_DB.wal" ] && mv "$LIVE_DB.wal" "$NEW_DB.wal"
    mv "$BACKUP_DB" "$LIVE_DB"
    [ -f "$BACKUP_DB.wal" ] && mv "$BACKUP_DB.wal" "$LIVE_DB.wal"
    log "rollback complete - the original store is live again"
    exit 2
fi

log "end-to-end smoke: one real question through the default pipeline"
python - <<'PY'
from klareco.orchestrator.factory import build_default_pipeline
p = build_default_pipeline(whoosh_index_dir='data/indexes/whoosh_v2')
r = p.answer("Kiu fondis Esperanton?")
print("ANSWER:", (r.text or '')[:200])
PY

log "=== DONE. New store is live. Backup kept at $BACKUP_DB ==="
log "To reclaim the space once you are satisfied:   rm $BACKUP_DB"
log "To roll back by hand:  mv $LIVE_DB $NEW_DB && mv $BACKUP_DB $LIVE_DB"
