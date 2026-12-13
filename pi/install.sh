#!/bin/bash
# Install the EyeReach services on the Pi (run ON THE PI, from ~/gimbal):
#     bash ~/gimbal/install.sh            # install + enable at boot, does NOT restart a running server
#     bash ~/gimbal/install.sh --now      # also switch the running server over to the service (1 restart)
# Files expected in ~/gimbal: pi_server.py, run_server.sh, watchdog.py, eyereach-pi.service, eyereach-watchdog.service
set -e
cd ~/gimbal
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
mkdir -p ~/.config/systemd/user
cp eyereach-pi.service eyereach-watchdog.service ~/.config/systemd/user/
chmod +x run_server.sh watchdog.py
.venv/bin/python -m py_compile pi_server.py
python3 -m py_compile watchdog.py
# start at boot even without anyone logged in
loginctl enable-linger "$USER" 2>/dev/null || sudo -n loginctl enable-linger "$USER" 2>/dev/null || \
  echo "WARNING: could not enable linger - services start only after login (run: sudo loginctl enable-linger $USER)"
systemctl --user daemon-reload
systemctl --user enable eyereach-pi.service eyereach-watchdog.service
echo "enabled at boot: eyereach-pi, eyereach-watchdog"
if [ "$1" == "--now" ]; then
  ./run_server.sh                       # stops a hand-started server, starts the service
  systemctl --user restart eyereach-watchdog.service
  sleep 3
  systemctl --user --no-pager status eyereach-pi eyereach-watchdog | grep -E "●|Active:"
fi
