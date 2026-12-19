set -euo pipefail
python -u scripts/test_api.py > logs/api-final.log 2>&1
bash scripts/fronttest.sh
python tables.py > logs/tables-final.log 2>&1
echo UI_OK
