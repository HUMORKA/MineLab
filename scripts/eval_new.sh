set -euo pipefail
for i in {1..80};do
 if grep -q HOLD_COMPLETE logs/hold.log || ! kill -0 "$(cat logs/hold.pid)" 2>/dev/null;then
  python -u new_helmet.py infer
  exit 0
 fi
 sleep 10
done
exit 1
