set -euo pipefail
export LD_LIBRARY_PATH="$PWD/sources/ui-deps/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
python -u scripts/ui_test.py > logs/ui3.log 2>&1
python -u scripts/media_test.py > logs/media.log 2>&1
