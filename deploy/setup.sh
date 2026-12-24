#!/bin/bash
# One-command server setup for the ATS trading portal (Ubuntu 22.04/24.04, e.g. Oracle Cloud free VM).
#   curl -fsSL https://raw.githubusercontent.com/dineshsaininit/ats_auto_tradder/main/deploy/setup.sh -o setup.sh && bash setup.sh
# Safe to run again: it skips what is already done.
set -e
REPO=https://github.com/dineshsaininit/ats_auto_tradder.git
APP=/home/$USER/ats
PORT=8010

say() { printf '\n\033[1;36m==> %s\033[0m\n' "$1"; }

say "1/7  India time + system packages"
sudo timedatectl set-timezone Asia/Kolkata || true
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv python3-pip git curl nano >/dev/null

say "2/7  Extra memory (2 GB swap) so small free servers don't run out"
if ! swapon --show | grep -q /swapfile; then
  sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile >/dev/null && sudo swapon /swapfile
  grep -q /swapfile /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

say "3/7  Download the code from GitHub"
if [ -d "$APP/.git" ]; then git -C "$APP" pull -q; else git clone -q "$REPO" "$APP"; fi
cd "$APP"
python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt

say "4/7  Your secret settings (.env)"
if [ ! -s "$APP/.env" ]; then
  echo "A text editor will open now."
  echo "  1. On your laptop open the .env file in Notepad, press Ctrl+A then Ctrl+C."
  echo "  2. Here, right-click (or Ctrl+Shift+V) to paste it."
  echo "  3. Press Ctrl+O, Enter (save), then Ctrl+X (exit)."
  read -rp "Press Enter to open the editor... " _
  nano "$APP/.env"
fi
grep -q '^ANGEL_API_KEY=.' "$APP/.env" || { echo "!! .env looks empty - run: nano $APP/.env  and paste it, then run this script again"; exit 1; }
chmod 600 "$APP/.env"
PORT=$(grep -E '^PORT=' "$APP/.env" | cut -d= -f2 | tr -d '\r "' || true); PORT=${PORT:-8010}

say "5/7  Auto-start (runs all the time, restarts itself if it stops)"
sudo tee /etc/systemd/system/ats.service >/dev/null <<EOF
[Unit]
Description=ATS trading portal
After=network-online.target
Wants=network-online.target
[Service]
User=$USER
WorkingDirectory=$APP
ExecStart=$APP/.venv/bin/python server.py
Restart=always
RestartSec=5
Environment=TZ=Asia/Kolkata
[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable -q ats
sudo systemctl restart ats

say "6/7  Auto-update from GitHub every 5 min (never 08:50-15:35 on weekdays)"
cat > "$HOME/update.sh" <<EOF
#!/bin/bash
cd $APP || exit 1
git fetch -q origin main
[ "\$(git rev-parse HEAD)" = "\$(git rev-parse origin/main)" ] && exit 0
H=\$((10#\$(TZ=Asia/Kolkata date +%H%M))); D=\$(TZ=Asia/Kolkata date +%u)
if [ "\$D" -le 5 ] && [ "\$H" -ge 850 ] && [ "\$H" -le 1535 ]; then exit 0; fi
git reset -q --hard origin/main
.venv/bin/pip install -q -r requirements.txt
sudo systemctl restart ats
echo "\$(date) updated to \$(git rev-parse --short HEAD)"
EOF
chmod +x "$HOME/update.sh"
( crontab -l 2>/dev/null | grep -v update.sh; echo "*/5 * * * * $HOME/update.sh >> $HOME/update.log 2>&1" ) | crontab -

say "7/7  Private website link (Tailscale - only your own devices can open it)"
command -v tailscale >/dev/null || curl -fsSL https://tailscale.com/install.sh | sh
if ! sudo tailscale status >/dev/null 2>&1; then
  echo "Open the link below on your laptop and log in (Google is fine):"
  sudo tailscale up
fi
echo "If a link appears below, open it and click Enable (turns on private HTTPS), then wait."
sudo tailscale serve --bg "$PORT" || sudo tailscale serve --bg --https=443 "http://127.0.0.1:$PORT" || echo "!! run later: sudo tailscale serve --bg $PORT"

sleep 3
URL=$(sudo tailscale serve status 2>/dev/null | grep -o 'https://[^ ]*' | head -1)
IP=$(curl -s -m 8 https://api.ipify.org || echo "?")
echo
echo "================================================================"
echo " DONE"
echo " Server status : $(systemctl is-active ats)"
echo " Your website  : ${URL:-run 'sudo tailscale serve status' to see it}"
echo " Static IP     : $IP   <- register THIS in SmartAPI (My Apps -> Edit)"
echo " Install the Tailscale app on your phone/laptop with the same login"
echo " to open the website. STOP the server on your laptop (Ctrl+C) so the"
echo " two never trade at the same time."
echo "================================================================"
