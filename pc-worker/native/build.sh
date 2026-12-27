#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PC_WORKER_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$PC_WORKER_DIR/.." && pwd)"

# Support running either inside the full EasyScanner git repo OR from a standalone deployed bundle
# where headers & PoseLib were staged under pc-worker/native/vendor/.
if [ -d "$REPO_ROOT/android/easyscanapp/src/main/cpp" ]; then
  CPP_DIR="$REPO_ROOT/android/easyscanapp/src/main/cpp"
  EIGEN_DIR="$CPP_DIR/openvins/thirdparty"
  POSELIB_DIR="$REPO_ROOT/android/splatproto/src/main/cpp/thirdparty/poselib"
elif [ -d "$SCRIPT_DIR/vendor/cpp" ]; then
  CPP_DIR="$SCRIPT_DIR/vendor/cpp"
  EIGEN_DIR="$SCRIPT_DIR/vendor/eigen"
  POSELIB_DIR="$SCRIPT_DIR/vendor/poselib"
else
  echo "ERROR: Could not locate EasyScanner C++ headers or vendor/ directory." >&2
  exit 1
fi

BUILD_DIR="$SCRIPT_DIR/build"
OBJ_DIR="$BUILD_DIR/poselib_obj"
OUT_SO="$PC_WORKER_DIR/libpc_worker_core.so"
mkdir -p "$OBJ_DIR"

CXX="${CXX:-g++}"
JOBS="$(nproc 2>/dev/null || echo 4)"
COMMON_FLAGS=(-O3 -fPIC -std=c++17 -pthread -DNDEBUG -DEIGEN_NO_DEBUG -I"$EIGEN_DIR" -I"$POSELIB_DIR" -I"$CPP_DIR")

echo "[build] Compiler: $($CXX --version | head -n 1)"
echo "[build] Compiling PoseLib objects (jobs=$JOBS)..."

compile_one() {
  local src="$1"
  local obj="$2"
  if [ ! -f "$obj" ] || [ "$src" -nt "$obj" ]; then
    "$CXX" "${COMMON_FLAGS[@]}" -c "$src" -o "$obj"
  fi
}

PIDS=()
OBJS=()
while IFS= read -r src; do
  rel="${src#$POSELIB_DIR/PoseLib/}"
  safe="${rel//\//_}"
  obj="$OBJ_DIR/${safe%.cc}.o"
  OBJS+=("$obj")
  compile_one "$src" "$obj" &
  PIDS+=($!)
  if [ "${#PIDS[@]}" -ge "$JOBS" ]; then
    wait "${PIDS[0]}"
    PIDS=("${PIDS[@]:1}")
  fi
done < <(find "$POSELIB_DIR/PoseLib" -name '*.cc' | sort)
for pid in "${PIDS[@]}"; do
  wait "$pid"
done

echo "[build] Linking $OUT_SO..."
"$CXX" "${COMMON_FLAGS[@]}" -shared -Wl,--no-undefined \
  "$SCRIPT_DIR/pc_worker_core.cpp" \
  "${OBJS[@]}" \
  -o "$OUT_SO" \
  -lm -lpthread

ls -lh "$OUT_SO"
echo "[build] Running C++ ba_snapshot_io round-trip self-test..."
python3 - "$OUT_SO" <<'PY'
import ctypes, sys, tempfile, os
lib = ctypes.CDLL(sys.argv[1])
lib.pc_test_snapshot_roundtrip.argtypes = [ctypes.c_char_p]
lib.pc_test_snapshot_roundtrip.restype = ctypes.c_int
p = os.path.join(tempfile.gettempdir(), "es_ba_snap_rt_test.bin").encode()
rc = lib.pc_test_snapshot_roundtrip(p)
assert rc == 0, f"pc_test_snapshot_roundtrip failed with rc={rc}"
print("[build] ba_snapshot_io round-trip PASS (rc=0)")
PY
