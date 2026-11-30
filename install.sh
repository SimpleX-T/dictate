#!/usr/bin/env bash
# Installs dictate: models, venv, systemd user service, GNOME shortcut.
#   ./install.sh                 # shortcut defaults to Super+Alt+D
#   SHORTCUT='<Control><Alt>space' ./install.sh
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
ROOT=$PWD
SHORTCUT=${SHORTCUT:-'<Super><Alt>d'}
MODELS=${XDG_DATA_HOME:-$HOME/.local/share}/dictate/models
REL=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models

for bin in uv parecord ydotool notify-send; do
  command -v "$bin" >/dev/null || { echo "missing: $bin  (sudo apt install ${bin/parecord/pulseaudio-utils})"; exit 1; }
done

echo "==> models -> $MODELS"
mkdir -p "$MODELS"
[ -f "$MODELS/silero_vad.onnx" ] || curl -fL# -o "$MODELS/silero_vad.onnx" "$REL/silero_vad.onnx"
for m in sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8 sherpa-onnx-moonshine-base-en-int8; do
  [ -d "$MODELS/$m" ] || curl -fL# "$REL/$m.tar.bz2" | tar xj -C "$MODELS"
done

echo "==> python env"
uv sync --quiet
mkdir -p "$HOME/.local/bin"
ln -sf "$ROOT/.venv/bin/dictate" "$HOME/.local/bin/dictate"

echo "==> ydotoold"
if ! systemctl --user is-active --quiet ydotool 2>/dev/null; then
  systemctl --user enable --now ydotool 2>/dev/null || echo "   !! start ydotoold yourself (needs /dev/uinput access)"
fi

echo "==> systemd user service"
mkdir -p "$HOME/.config/systemd/user"
cat > "$HOME/.config/systemd/user/dictate.service" <<EOF
[Unit]
Description=dictate - local streaming dictation
After=ydotool.service pipewire-pulse.service graphical-session.target
PartOf=graphical-session.target

[Service]
ExecStart=$ROOT/.venv/bin/dictate daemon
Environment=YDOTOOL_SOCKET=%t/.ydotool_socket
Environment=PYTHONUNBUFFERED=1
Restart=on-failure
RestartSec=2

[Install]
WantedBy=graphical-session.target
EOF
systemctl --user daemon-reload
systemctl --user enable dictate >/dev/null 2>&1
systemctl --user restart dictate

if command -v gsettings >/dev/null && [[ "${XDG_CURRENT_DESKTOP:-}" == *GNOME* ]]; then
  echo "==> GNOME shortcut $SHORTCUT"
  BASE=org.gnome.settings-daemon.plugins.media-keys
  P=/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/dictate/
  LIST=$(gsettings get $BASE custom-keybindings)
  if [[ "$LIST" != *"$P"* ]]; then
    if [[ "$LIST" == "@as []" || "$LIST" == "[]" ]]; then LIST="['$P']"; else LIST="${LIST%]}, '$P']"; fi
    gsettings set $BASE custom-keybindings "$LIST"
  fi
  K=$BASE.custom-keybinding:$P
  gsettings set "$K" name 'Dictate (toggle)'
  gsettings set "$K" command "$ROOT/.venv/bin/dictate toggle"
  gsettings set "$K" binding "$SHORTCUT"
else
  echo "==> not GNOME: bind '$ROOT/.venv/bin/dictate toggle' to a key in your DE/WM settings"
fi

echo "==> done. Press $SHORTCUT, talk, press it again. Logs: journalctl --user -fu dictate"
