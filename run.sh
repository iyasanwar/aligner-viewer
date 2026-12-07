#!/usr/bin/env bash
# Start the aligner viewer with the prepare-quran-dataset environment.
# Override the project location with PREPARE_QURAN_DATASET=/path/to/repo.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="${PREPARE_QURAN_DATASET:-$here/../prepare-quran-dataset}"
if [[ ! -x "$project/.venv/bin/python" ]]; then
  echo "Cannot find $project/.venv. Run 'uv sync' in prepare-quran-dataset, or set PREPARE_QURAN_DATASET." >&2
  exit 1
fi
venv="$(cd "$project/.venv" && pwd)"  # absolute path, so Python does not warn about sys.prefix
exec "$venv/bin/python" "$here/viewer.py" "$@"
