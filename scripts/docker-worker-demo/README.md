# Docker Worker Isolation Demo

Thư mục này chứa bản minh họa tác vụ vô hại (harmless demo) cho đề xuất cách ly worker trong [docs/DOCKER_WORKER_RFC.md](../../docs/DOCKER_WORKER_RFC.md).

## Thành phần

- `Dockerfile`: Image `python:3.12-slim` tối giản chạy bằng user không phải root (`appuser`, UID/GID `10001`).
- `demo_worker.py`: Script Python thuần (chỉ dùng thư viện chuẩn) mô phỏng hợp đồng I/O của `src/neurostudio/worker.py` (`task.json`, `status.json`, `events.jsonl`, `result.json`, `error.log`, cờ `cancel`, `timeout_seconds`), đồng thời tự kiểm tra và **bắt buộc thoát lỗi (`FAILED`, exit code `1`)** nếu vi phạm bất kỳ điều kiện nào sau đây:
  - `uid != 0` và `gid != 0` (non-root)
  - `/workspace/dataset/sample.csv` tồn tại và cả thư mục lẫn file có sẵn đều chỉ đọc (`EROFS`/`EACCES`/`EPERM` khi tạo file mới và khi mở `r+` vào chính file CSV)
  - Mạng bị cô lập (`network_isolated: true`): chỉ có interface `lo` trong `/sys/class/net`, không có route ngoài trong `/proc/net/route`, và kết nối TCP ra ngoài thất bại với `ENETUNREACH`/`EHOSTUNREACH`
  - Kết quả tính toán mẫu chính xác (`rows == 3`, `mean == 15.0`)
- `run_demo.sh`: Script tự động build image, từ chối chạy nếu host UID/GID là `0` (tránh `sudo`/`root` ghi đè `USER 10001:10001`), kiểm tra `docker inspect` (`NetworkMode == "none"`, mount `/workspace/dataset` có `"RW": false`), và chạy cả **normal case** lẫn **negative tests**.

## Điều kiện tiên quyết

- Linux / macOS / WSL2 có **Docker Engine** hoặc **Docker Desktop** đang chạy (`docker info` thành công).
- Chạy bằng **user thường (non-root)** có quyền gọi `docker` (không dùng `sudo` hoặc `root`).

## Cách chạy

```bash
chmod +x scripts/docker-worker-demo/run_demo.sh
./scripts/docker-worker-demo/run_demo.sh
```

Các chế độ tùy chọn:
- `./scripts/docker-worker-demo/run_demo.sh --all` (mặc định): chạy cả normal case và 3 negative cases.
- `./scripts/docker-worker-demo/run_demo.sh --normal-only`: chỉ chạy normal case.
- `./scripts/docker-worker-demo/run_demo.sh --negative-only`: chỉ chạy 3 negative cases (`--user 0:0`, dataset `:rw`, `--network=bridge`).
- `./scripts/docker-worker-demo/run_demo.sh --self-test`: chạy kiểm thử harness bằng mock Docker CLI (không cần Docker daemon) để xác minh runner từ chối các lỗi `125/126/127`, thiếu `status.json`/log hoặc `FAILED` sai nguyên nhân.

### Chạy kiểm thử cú pháp / self-test không cần Docker

Nếu máy chưa có Docker, có thể kiểm tra cú pháp Python/shell và chạy self-test harness trực tiếp:

```bash
python3 -m py_compile scripts/docker-worker-demo/demo_worker.py
bash -n scripts/docker-worker-demo/run_demo.sh
./scripts/docker-worker-demo/run_demo.sh --self-test
```

## Kết quả kỳ vọng (khi có Docker)

- **Normal case:**
  - `docker inspect` xác nhận `NetworkMode == "none"`, mount `/workspace/dataset` có `"RW": false`, `ExitCode == 0`.
  - `result.json` trả về `rows: 3`, `mean: 15.0`, `min: 10.5`, `max: 20.0`, `isolation.uid != 0`, `isolation.gid != 0`, `isolation.dataset_readonly: true`, `isolation.network_isolated: true`.
  - `status.json` có `"state": "COMPLETED"`.
- **Negative cases (`uid_zero`, `dataset_rw`, `network_bridge`):**
  - Mọi case đều phải thoát với exit code khác `0` và **không** thuộc nhóm lỗi CLI/daemon Docker (`125`, `126`, `127`); harness tuyệt đối không tự dựng `status = {"state": "FAILED"}` khi thiếu file.
  - `dataset_rw` và `network_bridge`: bắt buộc có `status.json` (`"state": "FAILED"`), `error.log`, và thông báo khớp đúng probe thất bại (`dataset_readonly is False` hoặc `network_isolated is False`).
  - `uid_zero`: nếu ghi được `status.json` thì kiểm tra `"state": "FAILED"` và `SECURITY_VIOLATION`; nếu môi trường rootless/userns-remap không cho `UID 0` ghi vào mount host thì phải đối chiếu đồng thời `rc == 1`, log container có `SECURITY_VIOLATION`, và `docker inspect` xác nhận container chạy với `User == "0:0"`.

## Hạn chế của bản demo

- Chỉ dùng Python stdlib (không cài `torch`/`scikit-learn`) để giữ dung lượng nhẹ và build nhanh.
- Chưa thử nghiệm GPU passthrough (`--gpus`) hay runtime gVisor (`--runtime=runsc`).
