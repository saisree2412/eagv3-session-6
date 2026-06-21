#!/usr/bin/env bash
# Wipe durable agent state so an assignment attempt starts clean.
# (state/ is gitignored; this removes memory.json + all artifacts.)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
rm -rf "$HERE/state"
rm -rf "$HERE/sandbox"        # MCP file-tool sandbox (reminders etc.)
rm -f  "$HERE/usage.json"     # MCP web_search usage counters
mkdir -p "$HERE/state/artifacts"
echo "Clean: state/, sandbox/, usage.json removed."
