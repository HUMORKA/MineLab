set -euo pipefail
cd "$(dirname "$0")/.."
if [ -s logs/server.pid ]; then
 pid=$(cat logs/server.pid)
 if [ -d "/proc/$pid" ]; then
   test "$(readlink /proc/"$pid"/cwd)" = "$PWD"
   test "$(ps -p "$pid" -o args=)" = "python -m uvicorn web:app --host 127.0.0.1 --port 7868"
   kill -TERM "$pid"
   for i in {1..50};do if ! kill -0 "$pid" 2>/dev/null;then break;fi;sleep .2;done
 fi
fi
nohup python -m uvicorn web:app --host 127.0.0.1 --port 7868 >>logs/server.log 2>&1 </dev/null &
pid=$!
echo "$pid" > logs/server.pid
for i in {1..60};do
 if curl -fs http://127.0.0.1:7868/capabilities;then echo;exit 0;fi
 if ! kill -0 "$pid" 2>/dev/null;then break;fi
 sleep 1
done
tail -10 logs/server.log
exit 1
