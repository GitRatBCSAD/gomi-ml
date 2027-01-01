#!/usr/bin/env bash
# Regenerate per-file Lizard CSVs (*_lizard_files.csv) for all five JIT sources.
# Output: ../gomi-datasets/jit/<source>/*_lizard_files.csv  (upload to the Hub yourself).
# Clones are deleted after each source: they need ~25-35 GB in total.
# Usage: bash scripts/run_lizard_files.sh            (from gomi-ml/)
#        SKIP="deepjit geocabral" bash scripts/run_lizard_files.sh   (skip finished sources)
set -euo pipefail
shopt -s nullglob

cd "$(dirname "$0")/.."
OUT=../gomi-datasets/jit
WORKERS=${WORKERS:-$(nproc)}
CLONES=dataset/.clones

want() { [[ " ${SKIP:-} " != *" $1 "* ]] || { echo "== $1 (skipped)"; false; }; }

collect() {  # collect <source>: move this source's per-file CSVs next to its other dataset files
  local files=(dataset/"$1"_*_lizard_files.csv)
  (( ${#files[@]} )) && mv "${files[@]}" "$OUT/$1/"
  echo "[$1] $(ls "$OUT/$1/"*_lizard_files.csv 2>/dev/null | wc -l) per-file CSVs in $OUT/$1/"
}

# geocabral/jitfine/promise read dataset/<src>_<proj>_recovered.csv; the local _commits.csv has
# the columns they use (commit_hash, buggy).
for f in "$OUT"/{geocabral,jitfine,promise}/*_commits.csv; do
  ln -sf "$(realpath "$f")" "dataset/$(basename "$f" _commits.csv)_recovered.csv"
done

if want deepjit; then
echo "== deepjit"
uv run python scripts/extract_deepjit_lizard.py --workers "$WORKERS"   # writes straight to $OUT/deepjit
rm -rf "${CLONES:?}"/*
fi

if want apachejit; then
echo "== apachejit"
uv run python scripts/extract_apache_lizard.py --workers "$WORKERS"
collect apachejit
rm -rf "${CLONES:?}"/*
fi

if want geocabral; then
echo "== geocabral"   # its extractor does not clone
uv run python - <<'EOF'
import sys; sys.path.insert(0, 'scripts')
from recover_geocabral_messages import REPO_MAP, clone_repo, CLONE_DIR
CLONE_DIR.mkdir(parents=True, exist_ok=True)
for p, u in REPO_MAP.items():
    print(p, 'ok' if clone_repo(u, CLONE_DIR / p) else 'FAILED', flush=True)
EOF
uv run python scripts/extract_geocabral_lizard.py --workers "$WORKERS"
collect geocabral
rm -rf "${CLONES:?}"/*
fi

if want jitfine; then
echo "== jitfine"
uv run python scripts/extract_jitfine_lizard.py --workers "$WORKERS"
collect jitfine
rm -rf "${CLONES:?}"/*
fi

if want promise; then
echo "== promise"
uv run python scripts/extract_promise_lizard.py --workers "$WORKERS"
collect promise
rm -rf "${CLONES:?}"/*
fi

echo "Done. Upload $OUT/*/*_lizard_files.csv to GitRatBCSAD/gomi-datasets under jit/<source>/."
