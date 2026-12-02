#!/usr/bin/env bash
# Power off when no search has run for IDLE_MIN minutes, or after MAX_HOURS of uptime. Run every minute by systemd.
# The instance's shutdown behavior must be "stop" (the EC2 default), so this needs no AWS permissions.
set -u
IDLE_MIN=${IDLE_MIN:-30}; MAX_HOURS=${MAX_HOURS:-8}
ACTIVITY=${ACTIVITY:-/var/lib/corpusmr/last_query}
now=$(date +%s); boot=$(( now - $(cut -d. -f1 /proc/uptime) ))
last=$(stat -c %Y "$ACTIVITY" 2>/dev/null || echo 0)
[ "$last" -lt "$boot" ] && last=$boot
if [ $(( now - last )) -ge $(( IDLE_MIN * 60 )) ] || [ $(( now - boot )) -ge $(( MAX_HOURS * 3600 )) ]; then
  logger -t corpusmr "idle $(( (now - last) / 60 )) min, up $(( (now - boot) / 60 )) min: powering off"
  ${POWEROFF:-systemctl poweroff}
fi
