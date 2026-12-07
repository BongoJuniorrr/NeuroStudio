#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_NAME="neurostudio-worker-demo:local"
WORK_DIR="$(mktemp -d)"
CONTAINERS=()

cleanup() {
  for cid in "${CONTAINERS[@]:-}"; do
    docker rm -f "$cid" >/dev/null 2>&1 || true
  done
  rm -rf "$WORK_DIR"
}
trap cleanup EXIT

MODE="${1:-all}"
case "$MODE" in
  all|--all|--normal-only|--negative-only|--self-test) ;;
  *)
    echo "Usage: $0 [--all|--normal-only|--negative-only|--self-test]" >&2
    exit 2
    ;;
esac

HOST_UID="$(id -u)"
HOST_GID="$(id -g)"

prepare_case_dir() {
  local case_name="$1"
  local case_dir="$WORK_DIR/$case_name"
  rm -rf "$case_dir"
  mkdir -p "$case_dir/dataset" "$case_dir/run"
  cat > "$case_dir/dataset/sample.csv" <<'EOF'
id,value
1,10.5
2,20.0
3,14.5
EOF
  cat > "$case_dir/run/task.json" <<'EOF'
{
  "kind": "demo_train",
  "dataset_path": "/workspace/dataset/sample.csv",
  "epochs": 3,
  "step_delay_seconds": 0.2,
  "timeout_seconds": 15
}
EOF
  echo "$case_dir"
}

verify_json_py() {
  local path="$1"
  shift
  python3 - "$path" "$@"
}

verify_negative_output() {
  local name="$1"
  local rc="$2"
  local status_path="$3"
  local error_log_path="$4"
  local combined_log_path="$5"
  local inspect_user="$6"
  local inspect_exit="$7"
  local inspect_run_rw="$8"

  python3 - "$name" "$rc" "$status_path" "$error_log_path" "$combined_log_path" "$inspect_user" "$inspect_exit" "$inspect_run_rw" <<'PY'
import json
import os
import sys
from pathlib import Path

name, rc_str, status_path, error_log_path, combined_log_path, inspect_user, inspect_exit, inspect_run_rw = sys.argv[1:9]
rc = int(rc_str)

if rc == 0:
    raise SystemExit(f"ERROR: Negative case '{name}' exited with 0 (expected non-zero)")
if rc in (125, 126, 127):
    raise SystemExit(f"ERROR: Negative case '{name}' hit Docker CLI/daemon/exec error (rc={rc})")

status_file = Path(status_path)
error_log_file = Path(error_log_path)
combined_log = Path(combined_log_path).read_text(encoding="utf-8", errors="replace") if os.path.isfile(combined_log_path) else ""

if name in ("dataset_rw", "network_bridge"):
    if not status_file.is_file():
        raise SystemExit(f"ERROR: Negative case '{name}' missing status.json (refusing to fabricate FAILED)")
    if not error_log_file.is_file():
        raise SystemExit(f"ERROR: Negative case '{name}' missing error.log")

    status = json.loads(status_file.read_text(encoding="utf-8"))
    if status.get("state") != "FAILED":
        raise SystemExit(f"ERROR: Negative case '{name}' status.state != FAILED: {status}")

    detail = str(status.get("message") or status.get("error") or "")
    error_log_text = error_log_file.read_text(encoding="utf-8", errors="replace")
    expected_marker = "dataset_readonly is False" if name == "dataset_rw" else "network_isolated is False"

    if expected_marker not in detail or expected_marker not in error_log_text:
        raise SystemExit(
            f"ERROR: Negative case '{name}' failed for wrong reason (expected '{expected_marker}'). "
            f"status={status}, error_log={error_log_text.strip()!r}"
        )
    print(f"PASS negative_{name}: rc={rc}, state=FAILED, matched '{expected_marker}'.")

elif name == "uid_zero":
    if status_file.is_file():
        status = json.loads(status_file.read_text(encoding="utf-8"))
        if status.get("state") != "FAILED":
            raise SystemExit(f"ERROR: Negative case 'uid_zero' status.state != FAILED: {status}")
        detail = str(status.get("error") or status.get("message") or "")
        if "SECURITY_VIOLATION" not in detail:
            raise SystemExit(f"ERROR: Negative case 'uid_zero' status missing SECURITY_VIOLATION: {status}")
        print(f"PASS negative_uid_zero: rc={rc}, state=FAILED, status.json confirmed SECURITY_VIOLATION.")
    else:
        # Rootless/userns-remap environments may prevent UID 0 inside container from writing host mount.
        # Do NOT fabricate FAILED; require all 3 pieces of evidence simultaneously.
        if rc != 1:
            raise SystemExit(f"ERROR: Negative case 'uid_zero' missing status.json and rc={rc} != 1")
        if "SECURITY_VIOLATION" not in combined_log:
            raise SystemExit("ERROR: Negative case 'uid_zero' missing status.json and SECURITY_VIOLATION in container logs")
        if inspect_user != "0:0":
            raise SystemExit(f"ERROR: Negative case 'uid_zero' Config.User={inspect_user!r} (expected '0:0')")
        if inspect_exit and inspect_exit != "1":
            raise SystemExit(f"ERROR: Negative case 'uid_zero' State.ExitCode={inspect_exit!r} (expected '1')")
        if inspect_run_rw != "true":
            raise SystemExit(f"ERROR: Negative case 'uid_zero' /workspace/run RW={inspect_run_rw!r} (expected 'true')")
        print("PASS negative_uid_zero: rc=1, log confirmed SECURITY_VIOLATION, inspect confirmed User=0:0 & /workspace/run RW=true.")

else:
    raise SystemExit(f"ERROR: Unknown negative case '{name}'")
PY
}

run_normal_case() {
  local case_dir
  case_dir="$(prepare_case_dir normal)"
  local cname="ns-worker-demo-normal-$$"
  CONTAINERS+=("$cname")

  echo "[2/3] Chạy normal case với đầy đủ cờ cách ly (UID=$HOST_UID, GID=$HOST_GID)..."
  docker run \
    --name "$cname" \
    --label "neurostudio.managed=true" \
    --user "${HOST_UID}:${HOST_GID}" \
    --network=none \
    --read-only \
    --tmpfs /tmp:rw,noexec,nosuid,size=64m \
    --cpus=1.0 \
    --memory=256m \
    --memory-swap=256m \
    --pids-limit=64 \
    --cap-drop=ALL \
    --security-opt=no-new-privileges:true \
    -v "$case_dir/dataset:/workspace/dataset:ro" \
    -v "$case_dir/run:/workspace/run:rw" \
    "$IMAGE_NAME" /workspace/run

  local net_mode dataset_rw exit_code
  net_mode="$(docker inspect -f '{{.HostConfig.NetworkMode}}' "$cname")"
  dataset_rw="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/workspace/dataset"}}{{.RW}}{{end}}{{end}}' "$cname")"
  exit_code="$(docker inspect -f '{{.State.ExitCode}}' "$cname")"

  if [ "$net_mode" != "none" ]; then
    echo "ERROR: docker inspect NetworkMode='$net_mode' (kỳ vọng 'none')." >&2
    exit 1
  fi
  if [ "$dataset_rw" != "false" ]; then
    echo "ERROR: docker inspect /workspace/dataset RW='$dataset_rw' (kỳ vọng 'false')." >&2
    exit 1
  fi
  if [ "$exit_code" != "0" ]; then
    echo "ERROR: Normal case thoát với ExitCode=$exit_code (kỳ vọng 0)." >&2
    exit 1
  fi

  verify_json_py "$case_dir/run/status.json" "$case_dir/run/result.json" <<'PY'
import json, math, sys
from pathlib import Path
status_path = Path(sys.argv[1])
if not status_path.is_file():
    raise SystemExit(f"ERROR: Missing normal status.json at {status_path}")
status = json.loads(status_path.read_text(encoding="utf-8"))
result = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
assert status.get("state") == "COMPLETED", f"Unexpected status: {status}"
assert result.get("rows") == 3, f"Unexpected rows: {result}"
assert math.isclose(result.get("mean", 0.0), 15.0, rel_tol=1e-9), f"Unexpected mean: {result}"
iso = result.get("isolation", {})
assert iso.get("uid", 0) != 0 and iso.get("gid", 0) != 0, f"Root uid/gid: {iso}"
assert iso.get("dataset_readonly") is True, f"dataset_readonly not True: {iso}"
assert iso.get("network_isolated") is True, f"network_isolated not True: {iso}"
print("PASS normal_case: COMPLETED, NetworkMode=none, dataset RW=false, isolation verified.")
PY

  docker rm -f "$cname" >/dev/null 2>&1 || true

  echo "[3/3] Kết quả normal case tại status.json và result.json:"
  cat "$case_dir/run/status.json"
  echo
  cat "$case_dir/run/result.json"
  echo
}

run_negative_case() {
  local name="$1"
  local user_arg="$2"
  local net_arg="$3"
  local dataset_mode="$4"

  local case_dir
  case_dir="$(prepare_case_dir "neg-$name")"
  local cname="ns-worker-demo-neg-${name}-$$"
  local run_log="$case_dir/docker_run.log"
  CONTAINERS+=("$cname")

  echo "[NEG] Chạy negative case '$name' (user=$user_arg, net=$net_arg, dataset=$dataset_mode)..."
  set +e
  docker run \
    --name "$cname" \
    --label "neurostudio.managed=true" \
    --user "$user_arg" \
    --network="$net_arg" \
    --read-only \
    --tmpfs /tmp:rw,noexec,nosuid,size=64m \
    --cpus=1.0 \
    --memory=256m \
    --memory-swap=256m \
    --pids-limit=64 \
    --cap-drop=ALL \
    --security-opt=no-new-privileges:true \
    -v "$case_dir/dataset:/workspace/dataset:${dataset_mode}" \
    -v "$case_dir/run:/workspace/run:rw" \
    "$IMAGE_NAME" /workspace/run >"$run_log" 2>&1
  local rc=$?
  set -e

  if [ "$rc" -eq 0 ]; then
    echo "ERROR: Negative case '$name' lại trả exit code 0 (kỳ vọng != 0)." >&2
    exit 1
  fi
  if [ "$rc" -eq 125 ] || [ "$rc" -eq 126 ] || [ "$rc" -eq 127 ]; then
    echo "ERROR: Negative case '$name' gặp lỗi hạ tầng/CLI Docker (rc=$rc)." >&2
    cat "$run_log" >&2 || true
    docker rm -f "$cname" >/dev/null 2>&1 || true
    exit 1
  fi

  local inspect_user="" inspect_exit="" inspect_run_rw="" container_logs=""
  inspect_user="$(docker inspect -f '{{.Config.User}}' "$cname" 2>/dev/null || true)"
  inspect_exit="$(docker inspect -f '{{.State.ExitCode}}' "$cname" 2>/dev/null || true)"
  inspect_run_rw="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/workspace/run"}}{{.RW}}{{end}}{{end}}' "$cname" 2>/dev/null || true)"
  container_logs="$(docker logs "$cname" 2>&1 || true)"

  local combined_log="$case_dir/combined.log"
  {
    cat "$run_log" 2>/dev/null || true
    if [ -n "$container_logs" ]; then
      printf '\n%s\n' "$container_logs"
    fi
  } > "$combined_log"

  verify_negative_output \
    "$name" \
    "$rc" \
    "$case_dir/run/status.json" \
    "$case_dir/run/error.log" \
    "$combined_log" \
    "$inspect_user" \
    "$inspect_exit" \
    "$inspect_run_rw"

  docker rm -f "$cname" >/dev/null 2>&1 || true
}

run_self_test() {
  echo "[SELF-TEST] Kiểm thử negative harness với mock Docker CLI (không cần Docker daemon)..."
  local mock_bin="$WORK_DIR/mock-bin"
  mkdir -p "$mock_bin"

  cat > "$mock_bin/docker" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail

cmd="${1:-}"
shift || true

case "$cmd" in
  run)
    run_host_dir=""
    prev=""
    for arg in "$@"; do
      if [ "$prev" = "-v" ]; then
        case "$arg" in
          *:/workspace/run:rw)
            run_host_dir="${arg%%:/workspace/run:rw}"
            ;;
        esac
      fi
      prev="$arg"
    done

    case "${MOCK_SCENARIO:-}" in
      rc_125)
        echo "docker: Error response from daemon: mock daemon error." >&2
        exit 125
        ;;
      rc_126)
        echo "docker: Error response from daemon: permission denied." >&2
        exit 126
        ;;
      rc_127)
        echo "docker: Error response from daemon: executable file not found." >&2
        exit 127
        ;;
      no_status_no_log)
        echo "Traceback (most recent call last): generic unrelated failure" >&2
        exit 1
        ;;
      wrong_failure_reason)
        printf '%s\n' '{"state":"FAILED","message":"FileNotFoundError: sample.csv not found"}' > "$run_host_dir/status.json"
        printf '%s\n' 'FileNotFoundError: sample.csv not found' > "$run_host_dir/error.log"
        exit 1
        ;;
      uid_zero_wrong_user)
        echo "SECURITY_VIOLATION: Worker must not run as root (UID=0/GID=0)." >&2
        exit 1
        ;;
      valid_dataset_rw)
        printf '%s\n' '{"state":"FAILED","message":"RuntimeError: Isolation/verification failed: dataset_readonly is False (writable)"}' > "$run_host_dir/status.json"
        printf '%s\n' 'RuntimeError: Isolation/verification failed: dataset_readonly is False (writable)' > "$run_host_dir/error.log"
        exit 1
        ;;
      valid_network_bridge)
        printf '%s\n' '{"state":"FAILED","message":"RuntimeError: Isolation/verification failed: network_isolated is False (eth0)"}' > "$run_host_dir/status.json"
        printf '%s\n' 'RuntimeError: Isolation/verification failed: network_isolated is False (eth0)' > "$run_host_dir/error.log"
        exit 1
        ;;
      valid_uid_zero_with_status)
        echo "SECURITY_VIOLATION: Worker must not run as root (UID=0/GID=0)." >&2
        printf '%s\n' '{"state":"FAILED","error":"SECURITY_VIOLATION: Worker must not run as root (UID=0/GID=0)."}' > "$run_host_dir/status.json"
        exit 1
        ;;
      valid_uid_zero_without_status)
        echo "SECURITY_VIOLATION: Worker must not run as root (UID=0/GID=0)." >&2
        exit 1
        ;;
      *)
        echo "Unknown MOCK_SCENARIO=${MOCK_SCENARIO:-}" >&2
        exit 99
        ;;
    esac
    ;;
  inspect)
    fmt="${2:-}"
    case "$fmt" in
      *Config.User*)
        if [ "${MOCK_SCENARIO:-}" = "uid_zero_wrong_user" ]; then
          echo "1000:1000"
        else
          echo "0:0"
        fi
        ;;
      *State.ExitCode*)
        echo "1"
        ;;
      *Mounts*)
        echo "true"
        ;;
      *)
        echo ""
        ;;
    esac
    ;;
  logs)
    if [ "${MOCK_SCENARIO:-}" = "valid_uid_zero_without_status" ] || [ "${MOCK_SCENARIO:-}" = "valid_uid_zero_with_status" ]; then
      echo "SECURITY_VIOLATION: Worker must not run as root (UID=0/GID=0)."
    fi
    ;;
  rm)
    exit 0
    ;;
  *)
    exit 0
    ;;
esac
MOCK
  chmod +x "$mock_bin/docker"

  export PATH="$mock_bin:$PATH"

  assert_harness_rejects() {
    local scenario="$1"
    local case_name="$2"
    local user_arg="$3"
    local net_arg="$4"
    local ds_mode="$5"

    set +e
    (
      MOCK_SCENARIO="$scenario" run_negative_case "$case_name" "$user_arg" "$net_arg" "$ds_mode"
    ) >/dev/null 2>&1
    local rc=$?
    set -e
    if [ "$rc" -eq 0 ]; then
      echo "SELF-TEST FAIL: scenario '$scenario' ($case_name) đáng lẽ phải bị từ chối nhưng lại PASS." >&2
      exit 1
    fi
    echo "SELF-TEST OK (rejected as expected, rc=$rc): $scenario [$case_name]"
  }

  assert_harness_accepts() {
    local scenario="$1"
    local case_name="$2"
    local user_arg="$3"
    local net_arg="$4"
    local ds_mode="$5"

    MOCK_SCENARIO="$scenario" run_negative_case "$case_name" "$user_arg" "$net_arg" "$ds_mode"
    echo "SELF-TEST OK (accepted valid failure): $scenario [$case_name]"
  }

  # 1. Các kịch bản lỗi hạ tầng / sai nguyên nhân phải bị từ chối (exit != 0)
  assert_harness_rejects "rc_125" "dataset_rw" "1000:1000" "none" "rw"
  assert_harness_rejects "rc_126" "network_bridge" "1000:1000" "bridge" "ro"
  assert_harness_rejects "rc_127" "uid_zero" "0:0" "none" "ro"
  assert_harness_rejects "no_status_no_log" "uid_zero" "0:0" "none" "ro"
  assert_harness_rejects "no_status_no_log" "dataset_rw" "1000:1000" "none" "rw"
  assert_harness_rejects "wrong_failure_reason" "dataset_rw" "1000:1000" "none" "rw"
  assert_harness_rejects "wrong_failure_reason" "network_bridge" "1000:1000" "bridge" "ro"
  assert_harness_rejects "uid_zero_wrong_user" "uid_zero" "0:0" "none" "ro"

  # 2. Các kịch bản negative hợp lệ phải PASS
  assert_harness_accepts "valid_dataset_rw" "dataset_rw" "1000:1000" "none" "rw"
  assert_harness_accepts "valid_network_bridge" "network_bridge" "1000:1000" "bridge" "ro"
  assert_harness_accepts "valid_uid_zero_with_status" "uid_zero" "0:0" "none" "ro"
  assert_harness_accepts "valid_uid_zero_without_status" "uid_zero" "0:0" "none" "ro"

  echo "PASS --self-test: Tất cả kiểm thử harness (8 reject + 4 accept) đều đạt."
}

if [ "$MODE" = "--self-test" ]; then
  run_self_test
  exit 0
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "ERROR: Không tìm thấy lệnh 'docker'. Hãy cài Docker Engine / Docker Desktop trước." >&2
  exit 1
fi

if [ "$HOST_UID" -eq 0 ] || [ "$HOST_GID" -eq 0 ]; then
  echo "ERROR: Không chạy run_demo.sh bằng root hoặc sudo (UID=$HOST_UID, GID=$HOST_GID)." >&2
  echo "Hãy chạy bằng user thường (non-root) để tránh ghi đè USER 10001:10001 bằng UID/GID 0." >&2
  exit 1
fi

echo "[1/3] Build image $IMAGE_NAME..."
docker build -t "$IMAGE_NAME" "$SCRIPT_DIR"

if [ "$MODE" = "all" ] || [ "$MODE" = "--all" ] || [ "$MODE" = "--normal-only" ]; then
  run_normal_case
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "--all" ] || [ "$MODE" = "--negative-only" ]; then
  run_negative_case "uid_zero" "0:0" "none" "ro"
  run_negative_case "dataset_rw" "${HOST_UID}:${HOST_GID}" "none" "rw"
  run_negative_case "network_bridge" "${HOST_UID}:${HOST_GID}" "bridge" "ro"
fi
