#!/usr/bin/env bash
# Give one manual launch a console file and an independent supervisor exit record.
set -euC
log=$1
shift
test ! -e "$log.exit"
setsid --fork bash -c '
    set -uC
    log=$1
    shift
    echo "Session $$"
    "$@"
    code=$?
    printf "%d\n" "$code" > "$log.exit"
    exit "$code"
' _ "$log" "$@" </dev/null > "$log" 2>&1
