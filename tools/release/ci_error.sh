#!/bin/bash
# SPDX-FileCopyrightText: 2026 Holtackers
# SPDX-License-Identifier: AGPL-3.0-only

# Prints what went wrong in a log: the lines around each error, then the end. On GitHub it also makes
# them an annotation, which anyone can read; the logs themselves need a sign-in.
#
#   tools/release/ci_error.sh <title> <log>
set -euo pipefail

text=$({ grep -aE -A2 "error[: ]|FAILED|\*\*\*Failed|[1-9][0-9]* failed" "$2" | cut -c1-300 | head -60 || true
         echo "--- end of the log"
         tail -40 "$2" | cut -c1-300; })
echo "$text"

if [ -n "${GITHUB_ACTIONS:-}" ]; then
    text=${text//'%'/%25}
    text=${text//$'\r'/}
    echo "::error title=$1::${text//$'\n'/%0A}"
fi
