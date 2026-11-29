#!/usr/bin/env bash
# Print the digest of a Docker Hub image, for pinning the base in pyciam.def.
#
#   container/base-digest.sh python:3.12.14-trixie
set -euo pipefail

[ $# -eq 1 ] || { echo "usage: $0 <image:tag>" >&2; exit 2; }
name=${1%%:*}
tag=${1#*:}
[[ $name == */* ]] || name=library/$name

token=$(curl -fsS "https://auth.docker.io/token?service=registry.docker.io&scope=repository:$name:pull" \
    | python3 -c 'import json, sys; print(json.load(sys.stdin)["token"])')
# the multi-platform index digest, the one `docker pull` reports
curl -fsS -o /dev/null -D - \
    -H "Authorization: Bearer $token" \
    -H "Accept: application/vnd.oci.image.index.v1+json" \
    -H "Accept: application/vnd.docker.distribution.manifest.list.v2+json" \
    "https://registry-1.docker.io/v2/$name/manifests/$tag" \
    | tr -d '\r' | sed -n 's/^docker-content-digest: //Ip'
