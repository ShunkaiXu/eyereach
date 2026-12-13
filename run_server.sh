#!/bin/bash
# (Re)start pi_server.py on the Pi. Usage on the Pi: ~/gimbal/run_server.sh [--fg] [extra args]
#   ~/gimbal/run_server.sh          restart (via the systemd --user service eyereach-pi if installed)
#   ~/gimbal/run_server.sh --fg     stop the service + watchdog and run in the foreground (debugging);
#                                   afterwards: systemctl --user start eyereach-pi eyereach-watchdog
# Log: /tmp/pi_server.log   Watchdog log: ~/gimbal/watchdog.log
cd ~/gimbal
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
HAVE_UNIT=0
[ -f ~/.config/systemd/user/eyereach-pi.service ] && HAVE_UNIT=1

if [ "$1" == "--fg" ]; then
  shift
  [ $HAVE_UNIT == 1 ] && systemctl --user stop eyereach-watchdog eyereach-pi
  pkill -f "[p]ython -u pi_server" ; pkill -f "[y]olotracker" ; sleep 1
  exec .venv/bin/python -u pi_server.py "$@"
fi

if [ $HAVE_UNIT == 1 ] && [ $# == 0 ]; then
  # kill a hand-started copy (not the service's own process), then restart the service
  MAIN=$(systemctl --user show -p MainPID --value eyereach-pi 2>/dev/null)
  for pid in $(pgrep -f "[p]ython -u pi_server"); do
    [ "$pid" != "$MAIN" ] && kill "$pid" 2>/dev/null
  done
  pkill -f "[y]olotracker"
  sleep 0.5
  systemctl --user restart eyereach-pi && echo "restarted (service eyereach-pi), log: /tmp/pi_server.log"
  exit $?
fi

# no service installed (or extra args given): old behaviour
[ $HAVE_UNIT == 1 ] && systemctl --user stop eyereach-watchdog eyereach-pi
pkill -f "[p]ython -u pi_server" ; pkill -f "[y]olotracker" ; sleep 1
nohup .venv/bin/python -u pi_server.py "$@" > /tmp/pi_server.log 2>&1 &
echo "started, log: /tmp/pi_server.log"
