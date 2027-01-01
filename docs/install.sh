#!/usr/bin/env bash
# Build the command-line tools, local server and optional browser UI on Linux.
set -euo pipefail
usage() {
    cat <<'HELP'
Usage: bash install.sh [options] [-- additional CMake arguments]
  --prefix DIR      build location (default ~/.local/opt/trellis.cpp)
  --source DIR      existing recursive checkout, otherwise clone main
  --backend NAME    cpu (default), vulkan, cuda or rocm
  --web             also build Studio for the browser (Node.js 22 + npm)
  --jobs N          concurrent build tasks (default 4)
  -h, --help        show this message
No sudo, model downloads or changes to shell startup files.
HELP
}
fail() { printf 'install: %s\n' "$*" >&2; exit 1; }
prefix="$HOME/.local/opt/trellis.cpp"
src="" backend=cpu jobs=4 web=0
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --web) web=1; shift ;;
        --prefix|--source|--backend|--jobs)
            [[ -n ${2:-} ]] || fail "Missing value for $1"
            case "$1" in
                --prefix) prefix=$2 ;;
                --source) src=$2 ;;
                --backend) backend=$2 ;;
                --jobs) jobs=$2 ;;
            esac
            shift 2 ;;
        --) shift; break ;;
        *) fail "Unknown option $1. See --help." ;;
    esac
done
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || fail "Use a positive job count"
flags=()
case "$backend" in
    cpu) ;;
    vulkan) flags+=(-DGGML_VULKAN=ON) ;;
    cuda) flags+=(-DGGML_CUDA=ON) ;;
    rocm) flags+=(-DGGML_HIP=ON) ;;
    *) fail "Choose cpu, vulkan, cuda or rocm" ;;
esac
for tool in cmake ninja; do command -v "$tool" >/dev/null || fail "Install $tool first"; done
if ((web)); then command -v npm >/dev/null || fail "Install Node.js and npm first"; fi
mkdir -p -- "$prefix"
prefix=$(cd -- "$prefix" && pwd -P)
if [[ -z "$src" ]]; then
    src="$prefix/source"
    [[ ! -e "$src" ]] || fail "Source exists. To reuse it, pass --source \"$src\"."
    git clone --branch main --depth 1 --recurse-submodules https://github.com/pwilkin/trellis.cpp.git "$src"
fi
src=$(cd -- "$src" && pwd -P)
[[ -f "$src/thirdparty/ggml/CMakeLists.txt" ]] || fail "Run git submodule update --init --recursive in the source checkout"
bin="$prefix/$backend"
cmake -S "$src" -B "$bin" -G Ninja -DCMAKE_BUILD_TYPE=Release "${flags[@]}" "$@"
cmake --build "$bin" --parallel "$jobs" --target trellis-cli trellis-server trellis-print
if ((web)); then
    (cd "$src/app" && npm ci && npm run build)
    printf 'Serve Studio with python3 -m http.server 1420 --bind 127.0.0.1 --directory %q\n' "$src/app/dist"
fi
printf 'Binaries in %s\nRun %q print --help\n' "$bin" "$bin/trellis-cli"
