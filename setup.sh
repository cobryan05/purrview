#!/usr/bin/env bash
#
# PurrView deployment configurator.
#
# Interactively asks what this host should run and writes a .env that
# `docker compose` reads automatically. It picks the right image base
# (slim CPU vs CUDA), onnxruntime flavor, compose profiles, GPU overlay,
# and inter-service wiring so you don't have to remember the build-arg matrix.
#
#   ./setup.sh            # interactive, writes ./.env
#   ./setup.sh && docker compose up -d --build
#
set -euo pipefail

cd "$(dirname "$0")"

ENV_FILE=".env"

# ---- helpers --------------------------------------------------------------
ask() {  # ask "Question" default_yn  -> returns 0 for yes, 1 for no
  local prompt="$1" def="${2:-y}" reply
  local hint="[Y/n]"; [ "$def" = "n" ] && hint="[y/N]"
  read -r -p "$prompt $hint " reply || true
  reply="${reply:-$def}"
  case "$reply" in [Yy]*) return 0 ;; *) return 1 ;; esac
}

ask_str() {  # ask_str "Question" default -> echoes answer
  local prompt="$1" def="${2:-}" reply
  if [ -n "$def" ]; then read -r -p "$prompt [$def] " reply || true; echo "${reply:-$def}"
  else read -r -p "$prompt " reply || true; echo "$reply"; fi
}

# Ask for a docker size string (e.g. 512m, 2gb). Re-prompts until valid, so a
# typo is caught here rather than becoming an opaque compose error later.
ask_size() {  # ask_size "Question" default -> echoes answer
  local prompt="$1" def="$2" reply
  while true; do
    read -r -p "$prompt [$def] " reply >&2 || true
    reply="${reply:-$def}"
    if printf '%s' "$reply" | grep -Eiq '^[0-9]+[kmg]b?$'; then echo "$reply"; return 0; fi
    echo "  !! Expected a size like 512m, 1g or 2gb — got '$reply'." >&2
  done
}

# Ask for a bare integer (MB / days / seconds). Deliberately a *different*
# validator from ask_size: these fields must not accept a '100mb'-style suffix.
ask_int() {  # ask_int "Question" default -> echoes answer
  local prompt="$1" def="$2" reply
  while true; do
    read -r -p "$prompt [$def] " reply >&2 || true
    reply="${reply:-$def}"
    if printf '%s' "$reply" | grep -Eq '^[0-9]+$'; then echo "$reply"; return 0; fi
    echo "  !! Expected a plain number with no unit suffix — got '$reply'." >&2
  done
}

# Ask for a TCP port. Re-prompts until it is a number in 1..65535, so a typo
# fails here and not as a compose "invalid port" error at `up` time.
ask_port() {  # ask_port "Question" default -> echoes answer
  local prompt="$1" def="$2" reply
  while true; do
    read -r -p "$prompt [$def] " reply >&2 || true
    reply="${reply:-$def}"
    if printf '%s' "$reply" | grep -Eq '^[0-9]+$' && [ "$reply" -ge 1 ] && [ "$reply" -le 65535 ]; then
      echo "$reply"; return 0
    fi
    echo "  !! Expected a port number from 1 to 65535 — got '$reply'." >&2
  done
}

menu() {  # menu "Title" "opt1" "opt2" ... -> echoes chosen index (1-based) on stderr-free stdout
  local title="$1"; shift
  local i=1
  echo "$title" >&2
  for opt in "$@"; do echo "  $i) $opt" >&2; i=$((i+1)); done
  local reply
  read -r -p "Choose [1]: " reply >&2 || true
  echo "${reply:-1}"
}

# Ask whether to use the GPU for inference. Echoes "y" or "n". Training, when
# part of the deployment, always uses the GPU regardless of this answer.
#
# Always asked, and the question says whether a GPU was actually detected. It
# used to skip the prompt entirely on an undetected host and force "n", which
# made this the only role-affecting choice in the script with no override —
# every other "no GPU found" branch offers a "continue anyway". Detection is
# `nvidia-smi` on the *host*, and a machine whose containers can reach the GPU
# perfectly well may not have it on PATH, so a failed probe is not proof of
# anything. The detection result becomes the *default* instead of the verdict.
choose_gpu_inference() {
  local prompt def
  if [ "$GPU_DEFAULT" = "y" ]; then
    prompt="  NVIDIA GPU detected. Use it for inference (onnxruntime-gpu)?"
    def="y"
  else
    prompt="  No NVIDIA GPU detected. Build for GPU inference anyway (onnxruntime-gpu)?"
    def="n"
  fi
  if ask "$prompt" "$def"; then
    if [ "$GPU_DEFAULT" != "y" ]; then
      # The GPU build reserves an NVIDIA device, and reserving one that is not
      # there stops the container from starting at all — a failure that looks
      # nothing like "wrong build flavour" when you meet it later.
      echo "  !! Building for GPU inference on a host where none was detected." >&2
      echo "     The container will reserve an NVIDIA device and will fail to start" >&2
      echo "     unless Docker can actually provide one (NVIDIA Container Toolkit)." >&2
    fi
    echo "y"
  else
    # Said out loud rather than assumed silently: CPU-only is a supported
    # configuration, not a degraded fallback. The inference path is pure ONNX at
    # runtime, so plain onnxruntime gives working inference and the slim base
    # skips the CUDA layers entirely — a much smaller image on a box that could
    # not use them anyway.
    echo "  CPU-only inference (plain onnxruntime, slim base). Fully supported —" >&2
    echo "  inference runs on CPU and the image is far smaller." >&2
    echo "n"
  fi
}

# Ask which of the host's GPUs the containers may use. Echoes a
# CUDA_VISIBLE_DEVICES index list ("0", "0,1", ...).
#
# Asked only when the host reports more than one GPU: with a single card the
# answer is always "0" and the question is noise. A card left out is invisible to
# both torch and onnxruntime, which is how a GPU gets reserved for something else
# on a shared box — and it is worth asking about, because a trainer filling the
# one card it can see is what makes a concurrent inference load fail to
# initialize.
#
# Never echoes an empty list: empty means "no GPUs" to CUDA, not "all of them".
choose_gpu_devices() {
  local all="" reply
  # Unquoted on purpose: word-splitting collapses GPU_INDICES' trailing space,
  # which `tr` would otherwise turn into a trailing comma.
  # shellcheck disable=SC2086
  all="$(echo $GPU_INDICES | tr ' ' ',')"
  [ "$GPU_COUNT" -le 1 ] && { echo "${all:-0}"; return 0; }

  echo >&2
  echo "-- GPU selection --" >&2
  echo "   This host reports $GPU_COUNT GPUs:" >&2
  printf '%s\n' "$GPU_NAMES" >&2
  echo "   Leave a GPU out to keep it for something else; PurrView will not see it." >&2
  while true; do
    read -r -p "  Which GPUs may PurrView use? (comma-separated indices, or 'all') [all] " reply >&2 || true
    reply="${reply:-all}"
    [ "$reply" = "all" ] && { echo "$all"; return 0; }
    # Validated against the indices this host actually reported: a stray index
    # is not an error at `compose up` time — the container starts and the GPU
    # simply never appears, which is indistinguishable from a driver problem.
    reply="$(printf '%s' "$reply" | tr -d '[:space:]')"
    if printf '%s' "$reply" | grep -Eq '^[0-9]+(,[0-9]+)*$'; then
      local bad="" idx
      for idx in $(printf '%s' "$reply" | tr ',' ' '); do
        printf ' %s ' "$GPU_INDICES" | grep -q " $idx " || bad="$bad $idx"
      done
      [ -z "$bad" ] && { echo "$reply"; return 0; }
      echo "  !! This host has no GPU$bad (indices: $all)." >&2
      continue
    fi
    echo "  !! Expected comma-separated indices like '0' or '0,1' — got '$reply'." >&2
  done
}

# Translate a physical GPU id (what nvidia-smi calls it, and what the operator just
# picked from) into the CUDA ordinal that config must store.
#
# These are different numbers whenever GPU_DEVICES is not the full list:
# CUDA_VISIBLE_DEVICES renumbers from zero, so with GPU_DEVICES=1 the host's second
# card is ordinal 0. Storing the physical id would name a device that does not exist
# and the service would fall back or fail — so the questions below ask in physical ids
# and write ordinals. Echoes nothing if the id is not exposed.
cuda_ordinal_for() {  # cuda_ordinal_for <physical_id> <exposed_csv>
  local want="$1" ordinal=0 entry
  for entry in $(printf '%s' "$2" | tr ',' ' '); do
    [ "$entry" = "$want" ] && { echo "$ordinal"; return 0; }
    ordinal=$((ordinal+1))
  done
  return 1
}

# Ask which of the exposed cards a service should use by default. Echoes a CUDA
# ordinal, or nothing for "let the runtime choose".
#
# Only asked when more than one card is exposed: with a single card there is nothing
# to choose and the runtime's own default is already that card. "Either" is offered and
# is the default, because leaving it unset is meaningfully different from naming
# ordinal 0 — it keeps the pre-existing behaviour exactly rather than pinning.
choose_default_card() {  # choose_default_card "<what>" "<exposed_csv>" -> echoes ordinal or ""
  local what="$1" exposed="$2" reply ordinal count
  # wc, not `grep -c .`: grep exits 1 on no match and `set -e` would abort the whole
  # script on a host with no exposed cards.
  count="$(printf '%s\n' "$exposed" | tr ',' '\n' | sed '/^$/d' | wc -l)"
  if [ "$count" -le 1 ]; then echo ""; return 0; fi

  echo >&2
  echo "  Which card should $what use by default?" >&2
  printf '%s\n' "$GPU_NAMES" | while IFS= read -r line; do
    case "$line" in *"GPU "*) echo "$line" >&2 ;; esac
  done
  echo "     (or press enter for 'either' — the runtime picks, as it does today)" >&2
  while true; do
    read -r -p "  GPU id for $what [either] " reply >&2 || true
    reply="$(printf '%s' "$reply" | tr -d '[:space:]')"
    [ -z "$reply" ] || [ "$reply" = "either" ] && { echo ""; return 0; }
    if printf '%s' "$reply" | grep -Eq '^[0-9]+$'; then
      if ordinal="$(cuda_ordinal_for "$reply" "$exposed")"; then
        echo "$ordinal"; return 0
      fi
      echo "  !! GPU $reply is not one of the cards you exposed ($exposed)." >&2
      continue
    fi
    echo "  !! Expected one of the GPU ids above — got '$reply'." >&2
  done
}

# Resolve APP_BASE/ORT_REQUIREMENTS/COMPOSE_FILE (globals) from a GPU-inference
# y/n answer, for a topology where the app container is a separate, CPU-buildable
# service (split layouts): GPU inference pulls in the CUDA base + gpu overlay,
# CPU inference stays on the slim base with no overlay.
apply_inference_choice() {  # apply_inference_choice "$GI"
  if [ "$1" = "y" ]; then
    APP_BASE="cuda-runtime"
    ORT_REQUIREMENTS="requirements-gpu.txt"
    COMPOSE_FILE="docker-compose.yaml:docker-compose.gpu.yaml"
  else
    APP_BASE="slim-runtime"
    ORT_REQUIREMENTS="requirements-cpu.txt"
    COMPOSE_FILE=""
  fi
}

# Resolve just the onnxruntime flavor from a GPU-inference y/n answer, for a
# topology that must build on the CUDA base regardless (mono/dev-mono: torch
# needs it there anyway, so only the onnxruntime flavor follows the choice).
ort_requirements_for() {  # ort_requirements_for "$GI" -> echoes filename
  if [ "$1" = "y" ]; then echo "requirements-gpu.txt"; else echo "requirements-cpu.txt"; fi
}

# ---- detect environment ---------------------------------------------------
GPU_DEFAULT="n"
# Indices and display names of the host's GPUs, parsed from `nvidia-smi -L`
# ("GPU 0: NVIDIA GeForce RTX 3060 (UUID: ...)"). The index list drives
# choose_gpu_devices; it is empty whenever detection failed, which is the same
# state as a host with no GPU as far as the questionnaire is concerned.
GPU_INDICES=""
GPU_NAMES=""
GPU_COUNT=0
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  GPU_DEFAULT="y"
  GPU_INDICES="$(nvidia-smi -L | sed -n 's/^GPU \([0-9]\+\):.*/\1/p' | tr '\n' ' ')"
  # Names carry the PCI bus id, not just the model: two identical cards report the
  # same name and the same memory, so the model alone cannot tell them apart and an
  # operator picking "the second 3060" would have nothing to go on. Falls back to
  # bare `nvidia-smi -L` output if the query form is unavailable.
  GPU_NAMES="$(
    nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total \
               --format=csv,noheader,nounits 2>/dev/null \
      | awk -F', *' '{printf "     GPU %s: %s  (bus %s, %d GB)\n", $1, $2, $3, $4/1024}' \
      || true
  )"
  [ -z "$GPU_NAMES" ] && GPU_NAMES="$(nvidia-smi -L | sed -e 's/ (UUID:.*)//' -e 's/^/     /')"
  # shellcheck disable=SC2086
  GPU_COUNT="$(printf "%s\n" $GPU_INDICES | sed "/^$/d" | wc -l)"
fi
UID_VAL="$(id -u)"
GID_VAL="$(id -g)"

# AMD GPU for VAAPI stream decode. VAAPI_HOST_DEVICE is the by-path render node of the
# first AMD GPU with amdgpu bound, "" if there is none. AMD_UNBOUND_BUS is an AMD display
# device with no driver bound, for the hint.
VAAPI_HOST_DEVICE=""
VAAPI_HOST_GID=""
VAAPI_HOST_BUS=""
AMD_UNBOUND_BUS=""
for node in /sys/class/drm/renderD*; do
  [ -e "$node/device/vendor" ] || continue
  [ "$(cat "$node/device/vendor")" = "0x1002" ] || continue
  [ "$(basename "$(readlink -f "$node/device/driver" 2>/dev/null)")" = "amdgpu" ] || continue
  bus="$(basename "$(readlink -f "$node/device")")"
  [ -e "/dev/dri/by-path/pci-$bus-render" ] || continue
  VAAPI_HOST_DEVICE="/dev/dri/by-path/pci-$bus-render"
  VAAPI_HOST_GID="$(stat -c %g "/dev/dri/$(basename "$node")")"
  VAAPI_HOST_BUS="$bus"
  break
done
if [ -z "$VAAPI_HOST_DEVICE" ]; then
  for dev in /sys/bus/pci/devices/*; do
    [ "$(cat "$dev/vendor" 2>/dev/null)" = "0x1002" ] || continue
    case "$(cat "$dev/class" 2>/dev/null)" in 0x03*) ;; *) continue ;; esac
    [ -e "$dev/driver" ] && continue
    AMD_UNBOUND_BUS="$(basename "$dev")"
    break
  done
fi

# The Dockerfile uses BuildKit-only syntax (a `# syntax=` directive and
# `--mount=type=cache`). Without the buildx plugin, `docker compose build`
# silently falls back to the legacy builder and fails deep into the build with
# an opaque "--mount option requires BuildKit" error. Warn up front instead,
# with the actual fix — this script doesn't build by default, so it's advisory,
# not fatal.
#
# Called twice on purpose: once here, and again immediately before the build
# prompt at the end. The interactive questionnaire in between is long enough
# that a warning shown only up front has scrolled well off screen by the time
# the user answers "Build and start now?" — which is the moment it matters.
#
# The install snippet is written to survive a copy-paste on any host:
#   * `sed -n 's/../\1/p'` rather than `grep -oP` — GNU-only -P is absent on
#     macOS/BSD, where it leaves BUILDX_VERSION empty and builds a 404 URL.
#   * `uname -m` mapped to Docker's arch names rather than a hardcoded amd64,
#     which installs a non-executable binary on arm64.
#   * `curl -f` so a 404 errors out instead of writing the "Not Found" body to
#     the plugin path and chmod +x'ing it.
warn_missing_buildx() {
  docker buildx version >/dev/null 2>&1 && return 0
  echo "!! 'docker buildx' plugin not found — 'docker compose build' will fail on this"
  echo "   Dockerfile's BuildKit cache mounts. Install it before building, no root needed:"
  echo
  echo "     mkdir -p ~/.docker/cli-plugins"
  echo "     BUILDX_VERSION=\$(curl -fsSL https://api.github.com/repos/docker/buildx/releases/latest | sed -n 's/.*\"tag_name\": *\"\\([^\"]*\\)\".*/\\1/p')"
  echo "     BUILDX_ARCH=\$(uname -m | sed -e 's/^x86_64\$/amd64/' -e 's/^aarch64\$/arm64/')"
  echo "     curl -fsSL \"https://github.com/docker/buildx/releases/download/\$BUILDX_VERSION/buildx-\$BUILDX_VERSION.linux-\$BUILDX_ARCH\" -o ~/.docker/cli-plugins/docker-buildx"
  echo "     chmod +x ~/.docker/cli-plugins/docker-buildx"
  echo
  echo "   Or, with root: sudo apt-get install docker-buildx-plugin"
  echo
}
warn_missing_buildx

# Every service bind-mounts /etc/localtime. Docker creates a missing bind source
# as an empty *directory*, which then fails every later `up` with "is a
# directory" — and an older compose file also mounted /etc/timezone, so hosts
# without that file may already carry the stray directory.
warn_timezone_mounts() {
  if [ -d /etc/timezone ] && [ -z "$(ls -A /etc/timezone 2>/dev/null)" ]; then
    echo "!! /etc/timezone is an empty directory — Docker created it from an old bind mount."
    echo "   Remove it so tools that read it stop erroring:  sudo rmdir /etc/timezone"
    echo
  fi
  if [ ! -e /etc/localtime ]; then
    echo "!! /etc/localtime is missing; 'docker compose up' would create it as a directory."
    echo "   Set the host timezone first, e.g.:  sudo timedatectl set-timezone <Area/City>"
    echo
  elif [ -d /etc/localtime ]; then
    echo "!! /etc/localtime is a directory (likely created by Docker); containers will fail to start."
    echo "   Fix:  sudo rmdir /etc/localtime && sudo timedatectl set-timezone <Area/City>"
    echo
  fi
}
warn_timezone_mounts

# Probe how this host's Docker attaches an NVIDIA GPU. Echoes "cdi", "nvidia", or
# nothing if neither works.
#
# Two mechanisms exist and hosts differ: the legacy runtime hook (driver: nvidia)
# and CDI (driver: cdi), which needs a generated spec (`nvidia-ctk cdi generate`).
# Static hints — a spec file, a registered runtime — do not prove either works, so
# each is tried with a throwaway container through compose itself (the docker run
# --device form of CDI is not enabled on every daemon even where compose's is).
# CDI wins when both work: it is the toolkit's supported path going forward.
probe_gpu_driver() {
  local dir driver ids
  dir="$(mktemp -d)"
  for driver in cdi nvidia; do
    if [ "$driver" = "cdi" ]; then ids="nvidia.com/gpu=all"; else ids="all"; fi
    cat > "$dir/compose.yaml" <<EOF
services:
  probe:
    image: alpine:3
    command: ["test", "-e", "/dev/nvidiactl"]
    deploy:
      resources:
        reservations:
          devices:
            - driver: $driver
              device_ids: ['$ids']
              capabilities: [gpu]
EOF
    if timeout 120 docker compose -f "$dir/compose.yaml" -p purrview-gpu-probe \
         run --rm --quiet-pull probe >/dev/null 2>&1; then
      docker compose -f "$dir/compose.yaml" -p purrview-gpu-probe down >/dev/null 2>&1 || true
      rm -rf "$dir"; echo "$driver"; return 0
    fi
  done
  docker compose -f "$dir/compose.yaml" -p purrview-gpu-probe down >/dev/null 2>&1 || true
  rm -rf "$dir"
}

# Resolve GPU_DRIVER/GPU_DEVICE_ID (globals). A GPU_DRIVER already in the
# environment skips the probe, for hosts where it misjudges.
choose_gpu_driver() {
  local found="$GPU_DRIVER_IN"
  if [ -z "$found" ]; then
    echo >&2
    echo "-- GPU attach mode --" >&2
    echo "   Probing how Docker attaches the GPU here (CDI vs legacy nvidia runtime)..." >&2
    found="$(probe_gpu_driver)"
    if [ -z "$found" ]; then
      echo "  !! Neither CDI nor the nvidia runtime could attach a GPU to a test container." >&2
      echo "     Containers that reserve a GPU will fail to start until the NVIDIA Container" >&2
      echo "     Toolkit works ('nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml' enables CDI)." >&2
      echo "     Writing the legacy default; override with GPU_DRIVER=cdi ./setup.sh." >&2
      found="nvidia"
    else
      echo "   Using: $found" >&2
    fi
  fi
  case "$found" in
    cdi)    GPU_DRIVER="cdi";    GPU_DEVICE_ID="nvidia.com/gpu=all" ;;
    nvidia) GPU_DRIVER="nvidia"; GPU_DEVICE_ID="all" ;;
    *) echo "!! GPU_DRIVER must be 'cdi' or 'nvidia' — got '$found'." >&2; exit 1 ;;
  esac
}

echo "=========================================================="
echo " PurrView setup"
echo "=========================================================="
if [ "$GPU_DEFAULT" = "y" ]; then
  echo "Detected an NVIDIA GPU on this host."
else
  echo "No NVIDIA GPU detected on this host."
  echo "(Detection probes 'nvidia-smi' on the host — you will still be asked, and"
  echo " can override it, wherever the choice matters.)"
fi
echo

# ---- role of this host ----------------------------------------------------
ROLE="$(menu "What should this host run?" \
  "Everything (frontend + inference + training) on one box" \
  "Frontend + inference only (train elsewhere, or not at all)" \
  "Training only (a GPU node serving a separate frontend)" \
  "Development workspace (source-mounted, live code + dev tooling)")"
echo

# defaults
APP_BASE="slim-runtime"
ORT_REQUIREMENTS="requirements-cpu.txt"
COMPOSE_PROFILES=""
COMPOSE_FILE=""
TRAINING_SERVER_HOST=""
TRAINING_SERVER_PORT=""
# Whether a training container of its own runs here (as opposed to mono, where
# training shares the app container) — it is the one with its own dashboard.
SEPARATE_TRAINING="n"
# Whether training on this host is *meant* to have a GPU. Empty when no training
# runs here at all. Set to 0 only by the "continue anyway" branches below, where
# the operator has knowingly accepted CPU training — the training server uses it
# to decide whether falling back to CPU is worth a standing warning in the app,
# or simply what was asked for.
TRAINING_EXPECTS_GPU=""

case "$ROLE" in
  1)  # Everything on one box — training needs a GPU; inference GPU is optional
    TRAINING_EXPECTS_GPU=1
    if [ "$GPU_DEFAULT" != "y" ]; then
      echo "!! Training needs an NVIDIA GPU, but none was detected."
      ask "   Continue anyway (build will target CUDA)?" n || { echo "Aborted."; exit 1; }
      TRAINING_EXPECTS_GPU=0
    fi
    LAYOUT="$(menu "How should services be laid out?" \
      "One container (mono) — simplest single-box deploy" \
      "Separate app + training containers (split)")"
    echo "(Training always uses the GPU. The next question is about inference only.)"
    GI="$(choose_gpu_inference)"
    if [ "$LAYOUT" = "2" ]; then
      # split: app and training are separate containers, so a CPU-inference
      # frontend can use the slim base and skip CUDA entirely.
      COMPOSE_PROFILES="app,training"
      SEPARATE_TRAINING="y"
      apply_inference_choice "$GI"
    else
      # mono: one container, so it must be the CUDA base (torch needs it); only
      # the onnxruntime flavor follows the inference choice.
      COMPOSE_PROFILES="mono"
      APP_BASE="cuda-runtime"
      ORT_REQUIREMENTS="$(ort_requirements_for "$GI")"
    fi
    ;;

  2)  # Frontend + inference only
    apply_inference_choice "$(choose_gpu_inference)"
    COMPOSE_PROFILES="app"
    if ask "Point at a remote training server?" n; then
      TRAINING_SERVER_HOST="$(ask_str "  Training server hostname/IP:")"
      # The port that host *publishes* (its TRAINING_PORT), which is only 8005
      # if its own setup.sh left the default.
      TRAINING_SERVER_PORT="$(ask_port "  Training server port:" 8005)"
      [ "$TRAINING_SERVER_PORT" = "8005" ] && TRAINING_SERVER_PORT=""
    fi
    ;;

  3)  # Training only
    TRAINING_EXPECTS_GPU=1
    if [ "$GPU_DEFAULT" != "y" ]; then
      echo "!! Training needs an NVIDIA GPU, but none was detected."
      ask "   Continue anyway?" n || { echo "Aborted."; exit 1; }
      TRAINING_EXPECTS_GPU=0
    fi
    COMPOSE_PROFILES="training"
    SEPARATE_TRAINING="y"
    # APP_BASE/ORT are irrelevant to the training image (built on the PyTorch
    # base), but keep them consistent for any shared build args.
    APP_BASE="cuda-runtime"
    ORT_REQUIREMENTS="requirements-gpu.txt"
    ;;

  4)  # Development workspace (source-mounted, dev tooling)
    TRAINING_EXPECTS_GPU=1
    if [ "$GPU_DEFAULT" != "y" ]; then
      echo "!! The dev workspaces assume an NVIDIA GPU (training-dev / mono-dev reserve one)."
      ask "   Continue anyway?" n || { echo "Aborted."; exit 1; }
      TRAINING_EXPECTS_GPU=0
    fi
    LAYOUT="$(menu "Dev layout?" \
      "Single container — everything + dev tooling" \
      "Separate app-dev + training-dev containers")"
    GI="$(choose_gpu_inference)"
    if [ "$LAYOUT" = "2" ]; then
      # split: app-dev is a separate container from training-dev, so a
      # CPU-inference app-dev can use the slim base and skip the GPU
      # reservation entirely (training-dev still always reserves one).
      COMPOSE_PROFILES="dev"
      SEPARATE_TRAINING="y"
      apply_inference_choice "$GI"
    else
      # dev-mono: one container, so it must be the CUDA base (torch needs it);
      # mono-dev already reserves a GPU unconditionally in the base compose.
      COMPOSE_PROFILES="dev-mono"
      APP_BASE="cuda-runtime"
      ORT_REQUIREMENTS="$(ort_requirements_for "$GI")"
    fi
    ;;
esac

# ---- which GPUs ------------------------------------------------------------
# Derived from the resolved topology rather than tracked through the branches
# above: a GPU is reserved either by a profile that always needs one (training /
# mono / the dev workspaces) or by the gpu overlay the inference choice merges
# into COMPOSE_FILE. Asking on a deployment that reserves no GPU would write a
# variable nothing reads.
GPU_DEVICES=""
INFERENCE_GPU=""
TRAINING_GPU=""
GPU_DRIVER_IN="${GPU_DRIVER:-}"
GPU_DRIVER=""
GPU_DEVICE_ID=""
case "$COMPOSE_PROFILES" in *training*|*mono*|*dev*) RESERVES_GPU="y" ;; *) RESERVES_GPU="n" ;; esac
case "$COMPOSE_FILE" in *docker-compose.gpu.yaml*) RESERVES_GPU="y" ;; esac
if [ "$RESERVES_GPU" = "y" ]; then
  choose_gpu_driver
  GPU_DEVICES="$(choose_gpu_devices)"
  # Asked only about the cards just exposed, and only where the service in question is
  # part of this deployment — a training-only node has no inference service, and a
  # frontend-only host has no trainer to point at a card. Keyed off $ROLE because the
  # HAS_* flags are not derived until the sizing section below.
  [ "$ROLE" = "3" ] || INFERENCE_GPU="$(choose_default_card "inference" "$GPU_DEVICES")"
  [ "$ROLE" = "2" ] || TRAINING_GPU="$(choose_default_card "training (per-run override stays available)" "$GPU_DEVICES")"
fi

# ---- camera stream decode (AMD VAAPI) ---------------------------------------
# Asked wherever cameras are read (every role but training-only), and only when an
# AMD GPU with amdgpu bound was found.
VAAPI_DRIVERS=""
VAAPI_DEVICE=""
VAAPI_GID=""
if [ "$ROLE" != "3" ]; then
  if [ -n "$VAAPI_HOST_DEVICE" ]; then
    echo
    echo "-- Camera stream decode --"
    echo "   AMD GPU found (bus $VAAPI_HOST_BUS). Decoding camera streams on it (VAAPI)"
    echo "   saves ~70% of the CPU each camera's decoder uses, for ~90 MB of system RAM"
    echo "   per camera. A camera it cannot decode falls back to the CPU on its own."
    if ask "  Decode camera streams on the AMD GPU?" y; then
      VAAPI_DRIVERS="1"
      VAAPI_DEVICE="$VAAPI_HOST_DEVICE"
      VAAPI_GID="$VAAPI_HOST_GID"
      COMPOSE_FILE="${COMPOSE_FILE:-docker-compose.yaml}:docker-compose.vaapi.yaml"
    fi
  elif [ -n "$AMD_UNBOUND_BUS" ]; then
    echo
    echo "   Note: AMD GPU $AMD_UNBOUND_BUS has no driver bound, so it cannot decode camera"
    echo "   streams. If the kernel boots with 'nomodeset', adding 'amdgpu.modeset=1' to"
    echo "   the kernel command line binds it; then re-run ./setup.sh."
  fi
fi

# Setting COMPOSE_FILE stops compose from loading docker-compose.override.yml on its own.
if [ -n "$COMPOSE_FILE" ] && [ -f docker-compose.override.yml ]; then
  COMPOSE_FILE="$COMPOSE_FILE:docker-compose.override.yml"
fi

# ---- sizing (RAM + disk caches) -------------------------------------------
# Every knob has a working default in docker-compose.yaml, so the whole section
# is opt-in and the common path stays one question long. Each prompt is gated on
# whether this deployment actually contains the service that consumes it:
#   mediamtx runners (stream buffer, thumb cache) -> roles 1, 2, 4
#   training containers (shm, training cache)     -> roles 1, 3, 4
STREAM_BUFFER_SIZE=""
TRAINING_SHM_SIZE=""
THUMB_CACHE_MAX_MB=""
TRAINING_CACHE_MAX_MB=""
TRAINING_CACHE_MAX_AGE_DAYS=""
TRAINING_CACHE_SWEEP_INTERVAL_SEC=""

HAS_MEDIAMTX="y"; [ "$ROLE" = "3" ] && HAS_MEDIAMTX="n"
HAS_TRAINING="y"; [ "$ROLE" = "2" ] && HAS_TRAINING="n"

# ---- host ports -------------------------------------------------------------
# Host-side mappings only: inside the containers the app is always 7999, the
# training API 8005, supervisord 9001 and the RTSP relay 8554, so changing these
# never touches the service config. Each is asked only where this host actually
# publishes it.
APP_PORT=""
SUPERVISORD_PORT=""
RTSP_PORT=""
TRAINING_PORT=""
TRAINING_SUPERVISORD_PORT=""
echo
echo "-- Host ports --"
echo "   Where each service is reachable on this host."
while true; do
  chosen=""
  if [ "$HAS_MEDIAMTX" = "y" ]; then
    APP_PORT="$(ask_port "  App (web UI) port:" 7999)"
    SUPERVISORD_PORT="$(ask_port "  Supervisord dashboard port:" 9001)"
    RTSP_PORT="$(ask_port "  RTSP relay port:" 8553)"
    chosen="$APP_PORT $SUPERVISORD_PORT $RTSP_PORT"
  fi
  if [ "$HAS_TRAINING" = "y" ]; then
    TRAINING_PORT="$(ask_port "  Training API port:" 8005)"
    chosen="$chosen $TRAINING_PORT"
  fi
  if [ "$SEPARATE_TRAINING" = "y" ]; then
    TRAINING_SUPERVISORD_PORT="$(ask_port "  Training supervisord dashboard port:" 9002)"
    chosen="$chosen $TRAINING_SUPERVISORD_PORT"
  fi
  # shellcheck disable=SC2086
  [ "$(printf '%s\n' $chosen | sort | uniq -d | wc -l)" -eq 0 ] && break
  echo "  !! Every port must be different." >&2
done
# Only a non-default value is written, so an untouched .env stays as short as
# it was and the compose defaults keep doing the work.
[ "$APP_PORT" = "7999" ] && APP_PORT=""
[ "$SUPERVISORD_PORT" = "9001" ] && SUPERVISORD_PORT=""
[ "$RTSP_PORT" = "8553" ] && RTSP_PORT=""
[ "$TRAINING_PORT" = "8005" ] && TRAINING_PORT=""
[ "$TRAINING_SUPERVISORD_PORT" = "9002" ] && TRAINING_SUPERVISORD_PORT=""

echo
if ask "Tune cache and buffer sizes? (defaults are fine for most deployments)" n; then
  echo
  if [ "$HAS_MEDIAMTX" = "y" ]; then
    echo "-- Stream rewind buffer (in-RAM, tmpfs /buffer) --"
    echo "   MediaMTX records each watched camera here so events can be cut with"
    echo "   pre-roll. It's a cap, not an allocation: an empty buffer costs ~0 RAM."
    echo "   Rule of thumb: ~30 MB per camera per 60 s of rewind at 4 Mbps."
    BUF_CAMS="$(ask_int "  How many cameras will this host watch?" 4)"
    BUF_SECS="$(ask_int "  How many seconds of rewind do you want?" 60)"
    # 4 Mbps = 0.5 MB/s; double it for headroom against bitrate spikes and
    # keyframe-aligned segments that overshoot the requested retention.
    BUF_SUGGEST=$(( (BUF_CAMS * BUF_SECS / 2) * 2 ))
    [ "$BUF_SUGGEST" -lt 128 ] && BUF_SUGGEST=128
    STREAM_BUFFER_SIZE="$(ask_size "  Buffer size:" "${BUF_SUGGEST}m")"
    echo
    echo "-- Thumbnail cache --"
    echo "   Disk cap in MB. NOTE: 0 disables the limit entirely (unbounded), it"
    echo "   does not mean 'no cache'."
    THUMB_CACHE_MAX_MB="$(ask_int "  Thumbnail cache MB:" 100)"
    echo
  fi
  if [ "$HAS_TRAINING" = "y" ]; then
    echo "-- Training shared memory --"
    echo "   The PyTorch DataLoader's /dev/shm budget. Too small a value surfaces"
    echo "   as a confusing disk-full-looking crash rather than an obvious OOM."
    TRAINING_SHM_SIZE="$(ask_size "  Shared memory size:" "2gb")"
    echo
    echo "-- Training image cache --"
    TRAINING_CACHE_MAX_MB="$(ask_int "  Cache size cap (MB):" 10000)"
    TRAINING_CACHE_MAX_AGE_DAYS="$(ask_int "  Evict entries older than (days):" 30)"
    TRAINING_CACHE_SWEEP_INTERVAL_SEC="$(ask_int "  Sweep interval (seconds):" 3600)"
    echo
  fi
fi

# ---- start on boot ----------------------------------------------------------
# Only "no" is written: unless-stopped is the compose default.
RESTART_POLICY=""
echo
if ! ask "Start PurrView automatically when this computer boots?" y; then
  RESTART_POLICY="no"
fi

# ---- write .env -----------------------------------------------------------
if [ -f "$ENV_FILE" ]; then
  ask "Overwrite existing $ENV_FILE?" y || { echo "Kept existing $ENV_FILE. Nothing written."; exit 0; }
fi

{
  echo "# Generated by ./setup.sh on $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "# Re-run ./setup.sh to reconfigure, or edit by hand (see .env.example)."
  echo
  echo "COMPOSE_PROFILES=$COMPOSE_PROFILES"
  [ -n "$COMPOSE_FILE" ] && echo "COMPOSE_FILE=$COMPOSE_FILE"
  echo
  echo "APP_BASE=$APP_BASE"
  echo "ORT_REQUIREMENTS=$ORT_REQUIREMENTS"
  echo
  [ -n "$TRAINING_EXPECTS_GPU" ] && echo "TRAINING_EXPECTS_GPU=$TRAINING_EXPECTS_GPU"
  # Only ever an explicit index list — an empty GPU_DEVICES means "no GPUs" to
  # CUDA, so the variable is omitted rather than written blank.
  [ -n "$GPU_DEVICES" ] && echo "GPU_DEVICES=$GPU_DEVICES"
  # The legacy nvidia driver is the compose default, so only CDI is written.
  [ "$GPU_DRIVER" = "cdi" ] && echo "GPU_DRIVER=$GPU_DRIVER" && echo "GPU_DEVICE_ID=$GPU_DEVICE_ID"
  # CUDA ordinals, not physical ids (see cuda_ordinal_for). Omitted for "either",
  # which leaves onnxruntime/torch to pick exactly as they did before these existed.
  [ -n "$INFERENCE_GPU" ] && echo "INFERENCE_GPU=$INFERENCE_GPU"
  [ -n "$TRAINING_GPU" ] && echo "TRAINING_GPU=$TRAINING_GPU"
  [ -n "$VAAPI_DRIVERS" ] && echo "VAAPI_DRIVERS=$VAAPI_DRIVERS"
  [ -n "$VAAPI_DEVICE" ] && echo "VAAPI_DEVICE=$VAAPI_DEVICE"
  [ -n "$VAAPI_GID" ] && echo "VAAPI_GID=$VAAPI_GID"
  [ -n "$TRAINING_SERVER_HOST" ] && echo "TRAINING_SERVER_HOST=$TRAINING_SERVER_HOST"
  [ -n "$TRAINING_SERVER_PORT" ] && echo "TRAINING_SERVER_PORT=$TRAINING_SERVER_PORT"
  echo "APPUSER_UID=$UID_VAL"
  echo "APPUSER_GID=$GID_VAL"
  [ -n "$APP_PORT" ] && echo "APP_PORT=$APP_PORT"
  [ -n "$SUPERVISORD_PORT" ] && echo "SUPERVISORD_PORT=$SUPERVISORD_PORT"
  [ -n "$RTSP_PORT" ] && echo "RTSP_PORT=$RTSP_PORT"
  [ -n "$TRAINING_PORT" ] && echo "TRAINING_PORT=$TRAINING_PORT"
  [ -n "$TRAINING_SUPERVISORD_PORT" ] && echo "TRAINING_SUPERVISORD_PORT=$TRAINING_SUPERVISORD_PORT"
  [ -n "$RESTART_POLICY" ] && echo "RESTART_POLICY=$RESTART_POLICY"
  # Sizing knobs are only written when the user opted into tuning them; otherwise
  # the compose defaults apply, so an untuned .env stays as short as it was.
  echo
  [ -n "$STREAM_BUFFER_SIZE" ] && echo "STREAM_BUFFER_SIZE=$STREAM_BUFFER_SIZE"
  [ -n "$THUMB_CACHE_MAX_MB" ] && echo "THUMB_CACHE_MAX_MB=$THUMB_CACHE_MAX_MB"
  [ -n "$TRAINING_SHM_SIZE" ] && echo "TRAINING_SHM_SIZE=$TRAINING_SHM_SIZE"
  [ -n "$TRAINING_CACHE_MAX_MB" ] && echo "TRAINING_CACHE_MAX_MB=$TRAINING_CACHE_MAX_MB"
  [ -n "$TRAINING_CACHE_MAX_AGE_DAYS" ] && echo "TRAINING_CACHE_MAX_AGE_DAYS=$TRAINING_CACHE_MAX_AGE_DAYS"
  [ -n "$TRAINING_CACHE_SWEEP_INTERVAL_SEC" ] && echo "TRAINING_CACHE_SWEEP_INTERVAL_SEC=$TRAINING_CACHE_SWEEP_INTERVAL_SEC"
  true
} > "$ENV_FILE"

echo
echo "Wrote $ENV_FILE:"
echo "----------------------------------------------------------"
sed 's/^/  /' "$ENV_FILE"
echo "----------------------------------------------------------"
echo
echo "Profiles: $COMPOSE_PROFILES"
[ "$APP_BASE" = "slim-runtime" ] \
  && echo "App image: SLIM (CPU-only, no CUDA)" \
  || echo "App image: CUDA (GPU inference)"
[ -n "$VAAPI_DEVICE" ] && echo "Stream decode:       AMD GPU (VAAPI, $VAAPI_DEVICE)"
if [ "$HAS_MEDIAMTX" = "y" ]; then
  echo "App:                 http://localhost:${APP_PORT:-7999}"
  echo "Supervisord:         http://localhost:${SUPERVISORD_PORT:-9001}"
  echo "RTSP relay:          rtsp://localhost:${RTSP_PORT:-8553}"
fi
if [ "$HAS_TRAINING" = "y" ]; then
  echo "Training API:        http://localhost:${TRAINING_PORT:-8005}"
fi
if [ "$SEPARATE_TRAINING" = "y" ]; then
  echo "Training supervisord: http://localhost:${TRAINING_SUPERVISORD_PORT:-9002}"
fi
[ "$RESTART_POLICY" = "no" ] \
  && echo "Start on boot:       no (start with: docker compose up -d)" \
  || echo "Start on boot:       yes"
if [ -n "$TRAINING_SERVER_HOST" ]; then
  echo "Remote trainer:      http://${TRAINING_SERVER_HOST}:${TRAINING_SERVER_PORT:-8005}"
fi
echo
echo "Note: building the app image runs a one-time OpenAPI/client build stage,"
echo "and the training/mono images build the CUDA/torch wheelhouse. Build on a"
echo "capable host and pull the images on lean/CPU-only targets if desired."
echo

# ---- prepare host-side bind-mount directories ------------------------------
# logs/, data/, models/ and image_datasets/ are all gitignored (runtime data,
# not source) — a fresh clone has none of them. If `docker compose up` is the
# first thing to touch one of these bind-mount paths, Docker creates it in the
# daemon's own context (root, even under WSL2's Docker Desktop backend), and
# it stays root:root/0755 from then on. The container never runs as root at
# startup (no entrypoint, straight to `USER appuser`), so anything writing
# there — e.g. supervisord's own stdout/stderr log files — dies with EACCES
# on first boot. Creating them here, as whoever is running setup.sh, means
# they're already owned by APPUSER_UID/APPUSER_GID before Docker gets a
# chance to create them itself.
mkdir -p logs data models image_datasets

warn_missing_buildx

if ask "Build and start now (docker compose up -d --build)?" n; then
  exec docker compose up -d --build
else
  echo "When ready:  docker compose up -d --build"
fi
