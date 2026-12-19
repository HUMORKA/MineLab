set -euo pipefail
while [ ! -s results/ablate_detect.json ] || ! grep -q '"B":' results/ablate_detect.json; do
 if ! kill -0 "$(cat logs/ablate_detect.pid)" 2>/dev/null; then break; fi
 sleep 15
done
python -u expanded.py train
python -u expanded.py test
echo EXPANDED_COMPLETE
