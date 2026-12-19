set -eu
for i in {1..360};do
 if [ -s results/audit/CUMT-CMUID.json ] && [ -s results/expanded/expanded44_real.csv ];then
  python -u external.py cmuid
  python supplement.py
  echo FIELD_COMPLETE
  exit 0
 fi
 sleep 15
done
exit 1
