set -eu
for i in {1..50};do
 if [ -s results/expanded_detection.json ];then
  python -u external.py dshold
  echo HOLD_COMPLETE
  exit 0
 fi
 sleep 12
done
exit 1
