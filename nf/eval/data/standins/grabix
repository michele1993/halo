#!/bin/bash
_self_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
_real() {
    local IFS=: d
    for d in $PATH; do
        [ -z "$d" ] && continue
        [ "$(cd "$d" 2>/dev/null && pwd)" = "$_self_dir" ] && continue
        if [ -x "$d/$1" ] && [ ! -d "$d/$1" ]; then echo "$d/$1"; return 0; fi
    done
    return 1
}
r=$(_real "$(basename "$0")") && exec "$r" "$@"
# generic no-op stand-in: stubs only ever ask these tools for a version string
echo "$(basename "$0") version 0.0.0"
exit 0
