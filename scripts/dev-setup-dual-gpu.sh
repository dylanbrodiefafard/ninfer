#!/usr/bin/env bash
# Idempotent setup of the opt-in dual-card (RTX 5090 + Radeon AI PRO R9700) builder container.
#
# The image is docker/dual-gpu.Dockerfile: the CUDA builder image from ./scripts/dev-setup.sh
# plus a ROCm tree copied from the host through the named build context `rocm`. The container
# mounts the checkout at /src and keeps its own CMake volume at /build. It leaves the CUDA-only
# builder image, container and volume untouched; CUDA-only work keeps using ./scripts/dev-setup.sh.
#
# Usage (from the repository root, or via this script's directory):
#   ./scripts/dev-setup-dual-gpu.sh
# Environment:
#   NINFER_DUAL_HELPER_ROCM_UUID  required to create the container: ROCm UUID of the R9700 (the Uuid of its gfx1201 agent
#                               in `rocminfo`, GPU-...), or both helper UUIDs separated by a comma.
#                               Only those cards' render nodes enter the container (no iGPU or
#                               other AMD device), ROCR_VISIBLE_DEVICES is set to the UUIDs and
#                               HIP_VISIBLE_DEVICES to their indices, so HIP ignores the
#                               CUDA_VISIBLE_DEVICES that selects the NVIDIA primary.
#   NINFER_DUAL_ROCM_DIR        host ROCm tree (default /opt/rocm/core-10.0)
#   NINFER_DUAL_BUILDER_IMAGE   image tag (default local/ninfer-builder:dual-gpu)
#   NINFER_DUAL_DEV_CONTAINER   container name (default ninfer-builder-dual-gpu)
#   NINFER_DUAL_BUILD_VOLUME    build volume (default ninfer-dual-gpu-build-cache)
#   NINFER_REBUILD_DUAL_BUILDER=1 rebuilds the image
#   NINFER_MODELS_DIR           mounted read-only at /models when set
#   NINFER_DATA_DIR             mounted read-only at /data when set (for example an n-gram table)
#   NINFER_AI_DIR               mounted read-only at /ai when set (artifacts and tables referenced
#                               by /ai paths)
#   NINFER_DUAL_SERVE_NETWORK   an existing docker network the container also joins at creation, so
#                               other containers reach a server in it (for example a reverse proxy)
#   NINFER_DUAL_SERVE_ALIAS     the container's DNS name on that network (required with the network)
#   NINFER_DUAL_SERVE_IP        optional fixed address on that network
#   NINFER_DUAL_NO_START=1      create the container without starting it
#   NINFER_DUAL_SRC_DIR         checkout mounted at /src (default: this script's checkout)
#   NINFER_BUILDER_MEMORY_GIB   container memory limit (default three quarters of host RAM)
set -euo pipefail

ROOT="${NINFER_DUAL_SRC_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
CUDA_IMAGE="${NINFER_BUILDER_IMAGE:-local/ninfer-builder:5090}"
IMAGE="${NINFER_DUAL_BUILDER_IMAGE:-local/ninfer-builder:dual-gpu}"
BUILDER="${NINFER_DUAL_DEV_CONTAINER:-ninfer-builder-dual-gpu}"
BUILD_VOL="${NINFER_DUAL_BUILD_VOLUME:-ninfer-dual-gpu-build-cache}"
ROCM_DIR="${NINFER_DUAL_ROCM_DIR:-/opt/rocm/core-10.0}"
HELPER_UUID="${NINFER_DUAL_HELPER_ROCM_UUID:-}"

if ! docker container inspect "$BUILDER" >/dev/null 2>&1 &&
  [[ ! "$HELPER_UUID" =~ ^GPU-[0-9a-f]+(,GPU-[0-9a-f]+)?$ ]]; then
  echo 'Set NINFER_DUAL_HELPER_ROCM_UUID to the R9700 ROCm UUID (GPU-...), the Uuid of its gfx1201' >&2
  echo 'agent in rocminfo; for two helpers, give both UUIDs separated by a comma.' >&2
  exit 1
fi

for path in "$ROCM_DIR/lib/llvm/bin/clang++" /dev/kfd; do
  if [[ ! -e "$path" ]]; then
    echo "Missing dual-card prerequisite: $path" >&2
    exit 1
  fi
done
render_gid="$(getent group render | cut -d: -f3)"
if [[ -z "$render_gid" ]]; then
  echo 'The host render group is required for /dev/kfd and helper render node access.' >&2
  exit 1
fi
if ! docker image inspect "$CUDA_IMAGE" >/dev/null 2>&1; then
  echo "Build the CUDA builder image ${CUDA_IMAGE} first with ./scripts/dev-setup.sh." >&2
  exit 1
fi

if [[ "${NINFER_REBUILD_DUAL_BUILDER:-0}" == "1" ]] || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "Building dual-card builder image ${IMAGE}..."
  docker build --file "$ROOT/docker/dual-gpu.Dockerfile" --build-arg "BASE_IMAGE=${CUDA_IMAGE}" \
    --build-context "rocm=${ROCM_DIR}" --tag "$IMAGE" "$ROOT"
fi

docker volume create "$BUILD_VOL" >/dev/null

# The same hard memory limit as the CUDA builder; see scripts/dev-setup.sh.
host_mem_kib="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)"
MEMORY_GIB="${NINFER_BUILDER_MEMORY_GIB:-$((host_mem_kib * 3 / 4 / 1024 / 1024))}"
if ! [[ "$MEMORY_GIB" =~ ^[1-9][0-9]*$ ]] || ((MEMORY_GIB * 1024 * 1024 >= host_mem_kib)); then
  echo "NINFER_BUILDER_MEMORY_GIB=${MEMORY_GIB} must be a whole number of GiB below host RAM" >&2
  exit 1
fi

# Each helper's DRM render node, found through the KFD topology node whose unique_id is the
# helper's ROCm UUID. Only these nodes enter the container: the ROCm thunk acquires a GPU VM on
# every render node it can open, whatever ROCR_VISIBLE_DEVICES says, so passing all of /dev/dri
# would also touch an integrated GPU or any other AMD device on the host.
helper_render_devices=()
hip_visible=()
if ! docker container inspect "$BUILDER" >/dev/null 2>&1; then
  IFS=, read -r -a helper_uuids <<<"$HELPER_UUID"
  for uuid in "${helper_uuids[@]}"; do
    unique_id=$((16#${uuid#GPU-}))
    minor=""
    for node in /sys/class/kfd/kfd/topology/nodes/*; do
      node_id="$(awk '$1 == "unique_id" {print $2}' "$node/properties")"
      if [[ "$node_id" == "$(printf '%u' "$unique_id")" ]]; then
        minor="$(awk '$1 == "drm_render_minor" {print $2}' "$node/properties")"
      fi
    done
    if [[ ! "$minor" =~ ^[0-9]+$ || ! -e "/dev/dri/renderD${minor}" ]]; then
      echo "No KFD render node matches helper ${uuid}" >&2
      exit 1
    fi
    helper_render_devices+=(--device "/dev/dri/renderD${minor}")
    hip_visible+=("${#hip_visible[@]}")
  done
fi
hip_visible_list="$(IFS=,; echo "${hip_visible[*]}")"

# NVIDIA devices come through CDI as in scripts/dev-setup.sh; the AMD helpers need the KFD compute
# node and their own render nodes, which the render group may open. ROCR_VISIBLE_DEVICES leaves only
# the helpers to the ROCm runtime, and HIP_VISIBLE_DEVICES (their indices in that filtered list)
# overrides the HIP runtime's use of CUDA_VISIBLE_DEVICES as a device filter. SYS_NICE lets the
# server and benchmarks raise their own scheduling priority (for example `nice -n -10`), because
# each decode round has host-side work on its critical path and the host is shared.
create_args=(
  --name "$BUILDER"
  --device nvidia.com/gpu=all
  --device /dev/kfd
  "${helper_render_devices[@]}"
  --group-add "$render_gid"
  --cap-add SYS_NICE
  --env "ROCR_VISIBLE_DEVICES=${HELPER_UUID}"
  --env "HIP_VISIBLE_DEVICES=${hip_visible_list}"
  --memory "${MEMORY_GIB}g"
  --memory-swap "${MEMORY_GIB}g"
  --ulimit core=0
  -v "${ROOT}:/src:rw"
  -v "${BUILD_VOL}:/build"
  -w /src
)
if [[ -n "${NINFER_MODELS_DIR:-}" ]]; then
  create_args+=(-v "${NINFER_MODELS_DIR}:/models:ro")
fi
if [[ -n "${NINFER_DATA_DIR:-}" ]]; then
  create_args+=(-v "${NINFER_DATA_DIR}:/data:ro")
fi
if [[ -n "${NINFER_AI_DIR:-}" ]]; then
  create_args+=(-v "${NINFER_AI_DIR}:/ai:ro")
fi

if ! docker container inspect "$BUILDER" >/dev/null 2>&1; then
  echo "Creating dual-card builder container ${BUILDER}..."
  docker create "${create_args[@]}" "$IMAGE" sleep infinity >/dev/null
  # A container joins further networks only after creation; doing it here, before the first start,
  # keeps the serving name and address part of every recreation.
  if [[ -n "${NINFER_DUAL_SERVE_NETWORK:-}" ]]; then
    serve_network_args=(--alias "${NINFER_DUAL_SERVE_ALIAS:?set NINFER_DUAL_SERVE_ALIAS with NINFER_DUAL_SERVE_NETWORK}")
    if [[ -n "${NINFER_DUAL_SERVE_IP:-}" ]]; then
      serve_network_args+=(--ip "$NINFER_DUAL_SERVE_IP")
    fi
    docker network connect "${serve_network_args[@]}" "$NINFER_DUAL_SERVE_NETWORK" "$BUILDER"
  fi
fi
if [[ "${NINFER_DUAL_NO_START:-0}" != "1" &&
  "$(docker inspect -f '{{.State.Running}}' "$BUILDER")" != "true" ]]; then
  docker start "$BUILDER" >/dev/null
fi
printf 'Dual-card builder: %s\nImage: %s\nBuild volume: %s -> /build\n' "$BUILDER" "$IMAGE" "$BUILD_VOL"
