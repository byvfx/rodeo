#!/usr/bin/env bash
# One-time setup of SSH access to this machine's Ubuntu (compute machine only). Run as root:
#   wsl -d Ubuntu -u root -- bash /mnt/c/<checkout>/tools/wsl/setup_sshd.sh
# Listens on loopback port 2222, keys only. Windows reaches that port as localhost:2222; other machines reach it
# through Tailscale on the Windows side:  tailscale serve --bg --tcp 2222 tcp://localhost:2222
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "run as root" >&2; exit 1; }
# Written before the install, so the server never starts with the default settings.
mkdir -p /etc/ssh/sshd_config.d
cat > /etc/ssh/sshd_config.d/10-rodeo.conf <<'EOF'
Port 2222
ListenAddress 127.0.0.1
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin no
EOF
apt-get update -q
DEBIAN_FRONTEND=noninteractive apt-get install -y -q openssh-server
mkdir -p /run/sshd
sshd -t
systemctl daemon-reload
systemctl enable --now ssh.socket
systemctl restart ssh.socket
ss -ltn | grep 2222
