#!/usr/bin/env bash
# Install one engine's locked environment into a virtualenv. pyciam.def calls
# it from %post; it is the only place the environment is installed.
#
#   install-env.sh <build-dir> <venv> <engine>
#
# With the mirrors build.sh puts in <build-dir>, git sources need no credentials.
set -euo pipefail

[ $# -eq 3 ] || { echo "usage: $0 <build-dir> <venv> <engine>" >&2; exit 2; }
build=$(cd "$1" && pwd)
venv=$2
engine=$3

if [ -s "$build/git-sources.txt" ]; then
    export GIT_CONFIG_GLOBAL=$build/gitconfig
    : > "$GIT_CONFIG_GLOBAL"
    while read -r n url; do
        git config --global "url.file://$build/git/$n.git.insteadOf" "$url"
    done < "$build/git-sources.txt"
fi

cd "$build"
UV_PROJECT_ENVIRONMENT=$venv \
UV_PYTHON_DOWNLOADS=never \
UV_NO_CACHE=1 \
UV_COMPILE_BYTECODE=1 \
UV_LINK_MODE=copy \
    uv sync --locked --no-default-groups --group "$engine" --no-install-project
