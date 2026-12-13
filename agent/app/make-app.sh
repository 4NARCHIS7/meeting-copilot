#!/bin/bash
# Builds the menu bar app from this clone: agent/.build/Meeting Copilot.app.
#
#   agent/app/make-app.sh              # build
#   agent/app/make-app.sh --install    # build and copy to /Applications
#
# The app is signed ad hoc (no Apple Developer account needed). macOS ties the Microphone and
# Screen & System Audio Recording permissions to that signature, so after a rebuild it may
# ask for them again. The app starts `uv run mc serve` in this clone when no server answers.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
agent="$(dirname "$here")"
root="$(dirname "$agent")"
version="$(sed -n 's/^version = "\(.*\)"$/\1/p' "$root/pyproject.toml" | head -n 1)"
app="$agent/.build/Meeting Copilot.app"
plist="$app/Contents/Info.plist"

cd "$agent"
swift build -c release --product mc-menubar
bin="$(swift build -c release --show-bin-path)"

rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp "$bin/mc-menubar" "$app/Contents/MacOS/mc-menubar"
cp "$here/Info.plist" "$plist"
plutil -replace CFBundleShortVersionString -string "${version:-0.0.0}" "$plist"
plutil -replace CFBundleVersion -string "${version:-0.0.0}" "$plist"
plutil -replace MCProjectFolder -string "$root" "$plist"
plutil -lint "$plist" >/dev/null

codesign --force --sign - --identifier io.github.4narchis7.meeting-copilot "$app"
codesign --verify --strict "$app"
echo "Built: $app"

if [[ "${1:-}" == "--install" ]]; then
    rm -rf "/Applications/Meeting Copilot.app"
    ditto "$app" "/Applications/Meeting Copilot.app"
    echo "Installed: /Applications/Meeting Copilot.app"
fi
