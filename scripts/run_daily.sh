#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p .cache
exec 9>.cache/daily.lock
flock -n 9
python="${PYTHON_BIN:-.venv/bin/python}"
day="${1:-$("$python" -c 'from datetime import datetime,timedelta; from zoneinfo import ZoneInfo; print(datetime.now(ZoneInfo("Asia/Bangkok")).date()-timedelta(days=1))')}"
"$python" -m pipeline daily --date "$day"
"$python" -m pipeline integrate --start "$day" --end "$day"
"$python" -m pipeline clean --start "$day" --end "$day"
