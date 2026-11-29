#!/usr/bin/env bash
# Build the runtime image for one pyCIAM engine. See docs/container.md.
#
#   container/build.sh <engine> <output-dir>
set -euo pipefail

die() { echo "build.sh: $*" >&2; exit 1; }
[ $# -eq 2 ] || { echo "usage: $0 <engine> <output-dir>" >&2; exit 2; }
engine=$1
outdir=$2

command -v apptainer >/dev/null || die "apptainer not found; run 'module load apptainer'"
[ -n "${APPTAINER_CACHEDIR:-}" ] && [ -n "${APPTAINER_TMPDIR:-}" ] \
    || die "set APPTAINER_CACHEDIR and APPTAINER_TMPDIR to directories on scratch"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# no optional locks: a status check must not rewrite anyone's index
gitq() { git --no-optional-locks "$@"; }

[ -z "$(gitq -C "$repo" status --porcelain)" ] \
    || die "$repo has uncommitted or untracked files; build only from a clean tree"
repo_commit=$(gitq -C "$repo" rev-parse HEAD)
[ -f "$repo/config/engines/$engine.toml" ] || die "unknown engine '$engine': no config/engines/$engine.toml"

version=$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' "$repo/src/pyciam_hpc/__init__.py")
[ -n "$version" ] || die "cannot read __version__ from src/pyciam_hpc/__init__.py"
# Off a release tag the commit goes into the name, so two builds of one dev
# version never collide.
if [ "$(gitq -C "$repo" tag --points-at HEAD --list "v$version")" != "v$version" ]; then
    version="$version+g${repo_commit:0:7}"
fi

name=pyciam-hpc-$version-$engine
image=$outdir/$name.sif
[ ! -e "$image" ] || die "$image exists; images are never overwritten"
mkdir -p "$outdir"
exec > >(tee "$outdir/$name.build.log") 2>&1

ctx=$(mktemp -d "$APPTAINER_TMPDIR/build-$name.XXXXXX")
trap 'rm -rf "$ctx"' EXIT
c=$ctx/context
mkdir -p "$c/git"
cp "$repo/pyproject.toml" "$repo/uv.lock" "$repo/container/pyciam.def" "$repo/container/install-env.sh" "$c/"
echo "$engine" > "$c/engine"

# Mirror the lock's git sources with this host's keys, so no key enters the build.
: > "$c/git-sources.txt"
n=0
for url in $(sed -n 's/^source = { git = "\([^?#"]*\).*/\1/p' "$c/uv.lock" | sort -u); do
    echo "mirroring $url"
    gitq clone --quiet --mirror "$url" "$c/git/$n.git"
    echo "$n $url" >> "$c/git-sources.txt"
    n=$((n + 1))
done
[ "$n" -gt 0 ] || die "uv.lock has no git sources; pyCIAM should be one"

base_image=$(sed -n 's/^From: *//p' "$c/pyciam.def")
base_tag=$(sed -n 's/^# base: *//p' "$c/pyciam.def")
[[ $base_image =~ @sha256:[0-9a-f]{64}$ ]] || die "pyciam.def: base image '$base_image' is not pinned by digest"

sha() { sha256sum "$1" | cut -d' ' -f1; }
uv_lock_sha=$(sha "$c/uv.lock")
def_sha=$(sha "$c/pyciam.def")
apptainer_version=$(apptainer --version)
built_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)

# build_info [key value]...: the build record as JSON, extra fields appended
build_info() {
    printf '{\n'
    printf '  "%s": "%s",\n' \
        image "$name.sif" \
        version "$version" \
        repo_commit "$repo_commit" \
        engine "$engine" \
        base_image "$base_image" \
        base_tag "$base_tag" \
        uv_lock_sha256 "$uv_lock_sha" \
        def_sha256 "$def_sha" \
        apptainer "$apptainer_version" \
        built_on "$(hostname)" \
        built_by "$(id -un)" \
        "$@"
    printf '  "built_at": "%s"\n}\n' "$built_at"
}
build_info > "$c/build-info.json"

echo "building $name from $repo_commit"
(cd "$c" && apptainer build "$ctx/$name.sif" pyciam.def)

# Nothing is published unless the image can run the stages.
inimg() { apptainer exec --cleanenv --bind "$repo" "$ctx/$name.sif" "$@"; }
inimg python "$repo/container/check_image.py" "$engine" || die "image check failed; nothing published"
read -r pyciam_version pyciam_url pyciam_commit < <(inimg python -c '
import importlib.metadata as m, json
d = m.distribution("python-ciam")
u = json.loads(d.read_text("direct_url.json"))
print(d.version, u["url"], u["vcs_info"]["commit_id"])')
inimg python -c '
import importlib.metadata as m
print(m.distribution("python-ciam").read_text("RECORD"), end="")' > "$ctx/pyciam-RECORD"

cp "$ctx/$name.sif" "$image.partial"
mv "$image.partial" "$image"
image_sha=$(sha "$image")
(cd "$outdir" && sha256sum "$name.sif" > "$name.sif.sha256")
cp "$ctx/pyciam-RECORD" "$outdir/$name.pyciam-RECORD"
# the image's checksum can only live outside it
build_info \
    pyciam_version "$pyciam_version" \
    pyciam_url "$pyciam_url" \
    pyciam_commit "$pyciam_commit" \
    sha256 "$image_sha" > "$outdir/$name.json"
chmod a-w "$image" "$outdir/$name".{sif.sha256,pyciam-RECORD,json,build.log}

echo "image:  $image"
echo "sha256: $image_sha"
