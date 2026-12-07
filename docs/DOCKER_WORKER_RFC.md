# RFC: Cách ly Worker Huấn luyện bằng Docker Container

- **Trạng thái:** Đề xuất (Tuần 2 — T2)
- **Người thực hiện:** Bùi Chiến Thắng (`docs/7-chienthang-docker-worker-rfc`)
- **Issue liên quan:** #7 (độc lập với các PR Auth T2 #3, #4, #5, #6, #8, #16)
- **Phạm vi tài liệu:** Khảo sát hiện trạng `supervisor.py`, `worker.py`, `engine/objectives.py` và đề xuất kiến trúc cách ly worker huấn luyện bằng Docker cùng các lớp bảo mật bổ sung cho mã không tin cậy. Tài liệu này **không** thay đổi mã nguồn production (`src/`, `apps/`, `tests/`).

---

## 1. Bối cảnh và Mục tiêu

Theo [ARCHITECTURE.md](ARCHITECTURE.md), Neuro Studio đang vận hành theo mô hình single-user cục bộ: FastAPI (`src/neurostudio/api.py`) nhận yêu cầu, ghi dữ liệu vào SQLite WAL (`studio.db`) và hệ thống tệp workspace, sau đó giao tác vụ ML cho `Supervisor` (`src/neurostudio/supervisor.py`) chạy `worker.py` dưới dạng tiến trình con (`subprocess.Popen`).

Khi hệ thống mở rộng sang mô hình **multi-user** (Tuần 2–5 theo [API.md](API.md)) và cho phép người dùng định nghĩa mã Python tùy chỉnh (`metric_code`, `loss_code` trong `engine/objectives.py`), mô hình subprocess hiện tại bộc lộ các rủi ro nghiêm trọng:

1. **Thực thi mã tùy ý không cô lập:** `custom_function()` dùng `exec(compile(...), namespace)` trực tiếp trong tiến trình worker với đầy đủ quyền hệ điều hành của tiến trình API/Supervisor.
2. **Không có ranh giới dữ liệu giữa các tài khoản:** Worker có thể đọc/ghi toàn bộ workspace (`studio.db`, `datasets/`, `runs/` của người dùng khác) nếu biết đường dẫn.
3. **Thiếu giới hạn tài nguyên hệ thống:** Chưa có giới hạn RAM, swap, số lượng tiến trình (PIDs), I/O đĩa hay cô lập mạng ở mức hệ điều hành (đặc biệt trên Linux/VPS).

**Mục tiêu của RFC này:**
- Khảo sát chính xác luồng thực thi, đường dẫn đọc/ghi và giới hạn hiện tại trong mã nguồn.
- Đề xuất phương án cách ly worker bằng Docker container (mount thư mục riêng, giới hạn CPU/RAM/GPU/PIDs, chính sách mạng, user non-root, cơ chế hủy/timeout/dọn container).
- Phân biệt rõ giới hạn bảo mật của Docker container tiêu chuẩn so với yêu cầu sandbox cho mã không tin cậy.
- Đề xuất kế hoạch thử nghiệm, bảng rủi ro, chi phí vận hành và tiêu chí cho giai đoạn tích hợp sau T2.

---

## 2. Khảo sát hiện trạng mã nguồn

### 2.1. `src/neurostudio/supervisor.py`

- **Khởi tạo & phục hồi (`Supervisor.__init__`, `Supervisor.start`):**
  - Xác định `self.root = store.root` (thư mục dữ liệu workspace, có thể cấu hình qua `NEUROSTUDIO_DATA` trong `util.py`).
  - Xác định `self.engine_python` từ tham số hoặc biến môi trường `NEUROSTUDIO_ENGINE_PYTHON` (mặc định `sys.executable`).
  - Khi `start()` chạy, kiểm tra các job chưa kết thúc (`TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'INTERRUPTED'}`): đọc `runs/<id>/process.json` (`pid`, `created`) để diệt tiến trình mồ côi an toàn (tránh PID reuse) bằng `psutil` và chuyển trạng thái job sang `INTERRUPTED`.
- **Nộp và chuẩn bị job (`Supervisor.submit`, `Supervisor.ready`):**
  - Thư mục mỗi lần chạy là `self.directory(id) = self.root / 'runs' / id`.
  - Ghi `task.json` bằng `atomic_json`. `Supervisor.loop()` chỉ nhận job ở trạng thái `QUEUED` khi đã có file đánh dấu `ready`.
- **Thực thi subprocess (`Supervisor.loop`):**
  - Thiết lập biến môi trường:
    - `PYTHONPATH`: thêm thư mục cha của package `neurostudio`.
    - `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`.
    - `PYTHONUNBUFFERED=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
  - Mở `out / 'worker.log'` ở chế độ append binary (`ab`) làm `stdout` và `stderr` cho:
    ```python
    subprocess.Popen(
        [self.engine_python, '-m', 'neurostudio.worker', str(out)],
        env=env, stdout=log, stderr=log,
        start_new_session=(os.name != 'nt'),
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0,
    )
    ```
  - Lưu `process.json` (`pid`, `created`).
  - Polling mỗi `0.15s`: đọc `status.json` để đồng bộ trạng thái lên `store` (`studio.db`).
- **Hủy, timeout và fallback GPU (`Supervisor.cancel`, `kill_tree`):**
  - `cancel(id, stop=False)` tạo file cờ `cancel` hoặc `stop` trong `runs/<id>/` và đổi trạng thái DB sang `CANCEL_REQUESTED` / `STOP_REQUESTED`.
  - `timeout` lấy từ `job['spec'].get('timeout_seconds', ...)` (mặc định `3600` giây).
  - Nếu `self.halt.is_set()`, có file `cancel`, hoặc quá `timeout`: chờ tối đa `3` giây rồi gọi `kill_tree(self.process)` (dùng `psutil` gửi `terminate()`, đợi 2s, rồi `kill()` toàn bộ cây tiến trình con).
  - Nếu thấy `retry-device.json` khi `status.state == 'PREPARING'` và chưa có `force_cpu_reason`, Supervisor tự cập nhật `task.json` và đưa job về `QUEUED` để chạy lại bằng CPU.

### 2.2. `src/neurostudio/worker.py`

- **Giao tiếp qua tệp (File-based IPC):**
  - Nhận 1 tham số dòng lệnh `directory` (`out = Path(args.directory)`).
  - **Đọc:** `task.json`, `cancel`, `stop`, `compiled-project/runtime.py`, đường dẫn `dataset['path']`, `resume` checkpoint, `archive`, v.v.
  - **Ghi vào `out` (`runs/<run_id>/`):**
    - `events.jsonl` (append từng dòng JSON có `seq`, `run_id`, `type`, `time`, `data`).
    - `status.json` (ghi nguyên tử qua `atomic_json` mỗi khi `emit('status', ...)`).
    - `manifest.json`, `result.json`, `retry-device.json`, `error.log`, `last.pt` / artifacts mô hình.
- **Cô lập tiến trình hiện tại:**
  - Gọi `neurostudio.winjob.bind_worker()` để gắn tiến trình vào Windows Job Object (kill-on-close). Trên Linux/POSIX, `bind_worker()` trả về `False` và **không có tác dụng**.
- **Phân loại các `kind` tác vụ trong `worker.py`:**

| Nhóm tác vụ | Các `kind` trong `worker.py` | Truy cập mạng | Đọc/Ghi ngoài `runs/<id>` |
|---|---|---|---|
| Huấn luyện & đánh giá cục bộ | `train`, `task_train`, `task_study`, `task_evaluate`, `task_predict`, `exploration`, `study`, `profile`, `evaluate`, `inference`, `clean`, `feature_maps`, `preview`, `explain`, `doctor` | Không cần | Đọc `dataset['path']`, `resume` checkpoint, `run_directory`; ghi `output_dataset` (với `clean`) |
| Xuất gói | `export`, `task_export`, `exploration_export` | Không cần | Đọc `run_directory`, ghi `exports/<id>` |
| Nhập/tải dữ liệu & bảo trì | `download`, `benchmark_download`, `import`, `task_import`, `offline_bundle`, `backup`, `restore` | Có (`download`, `benchmark_download`) | Đọc/ghi `datasets/`, `benchmarks/`, `exports/`, `backups/`, `root` |

### 2.3. `src/neurostudio/engine/objectives.py` và mã tùy chỉnh

- **`formula(expression, values)` (dòng 11–27):**
  - Dùng `ast.parse(expression, mode='eval')`, giới hạn độ dài `<= 400` ký tự, `<= 80` nút AST, hằng số `<= 1e6`, số mũ `<= 10`, chỉ cho phép phép toán số học và `min/max/abs/sqrt/log/exp`. Đây là biểu thức thuần toán học, bề mặt tấn công nhỏ.
- **`custom_function(code, name)` (dòng 30–38):**
  - Được gọi bởi `add_custom()` (cho `metric_code` -> `custom_metrics`) và `loss_value()` (cho `loss_code` -> `custom_loss`). Độ dài tối đa khai báo trong `core/schema.py` là `12000` ký tự.
  - Thực thi trực tiếp:
    ```python
    namespace = {'np': np, 'torch': torch, 'math': math}
    exec(compile(code, '<user-' + name + '>', 'exec'), namespace)
    ```
  - **Rủi ro bảo mật:**
    1. `exec()` tự động cung cấp `__builtins__` đầy đủ: mã người dùng có thể `import os, subprocess, socket, sqlite3` để đọc `studio.db`, đánh cắp dữ liệu người dùng khác, hoặc mở reverse shell.
    2. Ngay cả khi gán `'__builtins__': {}`, ngôn ngữ Python cho phép leo thang qua introspection (`().__class__.__bases__[0].__subclasses__()`).
    3. Không có giới hạn thời gian/bộ nhớ riêng cho từng lần gọi `custom_loss` hay `custom_metrics` (vòng lặp vô hạn hoặc cấp phát tensor/mảng khổng lồ làm treo/OOM tiến trình).

### 2.4. Đường dẫn đọc/ghi và giới hạn tài nguyên hiện có

- **Đường dẫn trong `api.py` & `storage.py`:**
  - `store.root` chứa: `studio.db` (SQLite WAL), `setup.json`, `engine.json`, `datasets/<dataset_id>/`, `runs/<run_id>/`, `exports/<id>/`, `benchmarks/`.
  - `api.py` truyền **đường dẫn tuyệt đối trên host** vào `task.json` (ví dụ `dataset['path']`, `resume`, `run_directory`, `output_directory`). Nếu chạy worker trong container, các đường dẫn này cần được ánh xạ nhất quán.
- **Giới hạn hiện tại:**
  - Chỉ có: giới hạn upload HTTP (`100–110 MB`), giới hạn độ dài `metric_code`/`loss_code` (`12000` ký tự), giới hạn thời gian chạy `timeout_seconds` (`3600s` mặc định, `task_study` tối đa `86400s`), và `OMP/MKL/OPENBLAS_NUM_THREADS=2`.
  - **Chưa có:** giới hạn RAM, giới hạn swap, giới hạn PIDs, giới hạn dung lượng đĩa ghi ra, cô lập network, hay cô lập filesystem theo `owner_id`.

---

## 3. Kiến trúc đề xuất: Docker Worker Isolation

### 3.1. Sơ đồ tổng thể và luồng thực thi

Nguyên tắc thiết kế cốt lõi là **giữ nguyên hợp đồng giao tiếp dựa trên thư mục `runs/<run_id>/`** (`task.json`, `status.json`, `events.jsonl`, `cancel`, `stop`, `manifest.json`, `result.json`) để `api.py`, `storage.py` và Frontend (SSE `/api/v1/runs/{id}/events`) không phải thay đổi giao thức, đồng thời **coi toàn bộ dữ liệu trong thư mục `:rw` của worker là không tin cậy** khi host đọc lại.

```mermaid
flowchart LR
    API["FastAPI (api.py)\nXác thực & Ownership"] -->|"enqueue + stage task.json"| DB[("studio.db\n(KHÔNG mount vào worker)\nGiữ cancel/timeout/attempt/container_id")]
    API -->|"ghi task.json, compiled-project/"| RunDir["Host: <root>/tenants/<owner_id>/runs/<run_id>/"]
    Sup["Supervisor / DockerRunner"] -->|"docker run -d ... ns-worker-<run_id>"| Container["Docker Container (Non-root, --read-only, --network=none)"]
    RunDir <-->|"bind mount :rw (/workspace/runs/<run_id>)"| Container
    DataDir["Host: <root>/tenants/<owner_id>/datasets/<ds_id>/"] -->|"bind mount :ro (/workspace/dataset)"| Container
    CkptDir["Host: <root>/tenants/<owner_id>/runs/<parent_id>/ (last.pt, best.pt, config.json)"] -->|"bind mount :ro (/workspace/resume)"| Container
    ModelCache["Host: Pre-fetched Model Cache (TORCH_HOME / HF_HOME)"] -->|"bind mount :ro (/workspace/cache)"| Container
    Container -->|"ghi status.json, events.jsonl, artifacts"| RunDir
    Sup -->|"đọc an toàn (dirfd + O_NOFOLLOW + O_NONBLOCK + fstat/S_ISREG + max_bytes) / inspect / rm -f"| Container
```

#### Luồng vòng đời một Job trong Docker

```mermaid
sequenceDiagram
    participant API as FastAPI + Supervisor
    participant DB as Control Plane (studio.db)
    participant FS as Host RunDir (runs/<run_id>)
    participant Docker as Docker Engine
    participant W as Worker Container

    API->>DB: Lưu trạng thái QUEUED, timeout_seconds, attempt
    API->>FS: Ghi task.json (path đã chuẩn hóa) + compiled-project/ + ready
    API->>Docker: docker run -d --name ns-worker-<run_id> ... (không dùng --rm thuần)
    API->>DB: Lưu bền vững container_id
    Docker->>W: Khởi chạy python -m neurostudio.worker /workspace/runs/<run_id>
    loop Polling mỗi 0.2s–0.5s
        API->>FS: Đọc an toàn status.json (O_NOFOLLOW + O_NONBLOCK + fstat/S_ISREG + max_bytes)
        API->>Docker: Kiểm tra container còn sống (inspect/wait)
    end
    alt Người dùng bấm Cancel hoặc quá timeout_seconds (Control Plane cưỡng chế)
        API->>DB: Ghi CANCEL_REQUESTED / timeout deadline
        API->>FS: Tạo file cờ hợp tác cancel
        API->>Docker: Chờ grace period (3–5s)
        alt Container chưa tự thoát (kể cả khi worker xóa cờ cancel)
            API->>Docker: docker kill --signal=SIGTERM -> chờ 2s -> SIGKILL
        end
    else Người dùng bấm Stop sau epoch (STOP_REQUESTED)
        API->>DB: Ghi STOP_REQUESTED + stop_timeout riêng
        API->>FS: Tạo file cờ hợp tác stop
        API->>Docker: Chờ worker hoàn tất epoch hiện tại & lưu checkpoint -> thoát êm (INTERRUPTED)
        alt Vượt stop_timeout / deadline tổng thể của host
            API->>Docker: docker kill --signal=SIGTERM -> chờ 2s -> SIGKILL
        end
    end
    W-->>FS: Ghi terminal status.json + events.jsonl + error.log
    Note over API,Docker: Khối finally luôn chạy trên mọi nhánh lỗi (JSON hỏng / mất kết nối Docker)
    API->>Docker: docker inspect (ExitCode, OOMKilled) -> ghi log/trạng thái -> docker rm -f
    API->>DB: Xác nhận container đã dừng hẳn rồi mới giải phóng slot
```

### 3.2. Chính sách Mount, Ranh giới Tin cậy và Ánh xạ Đường dẫn

1. **Phân tách thư mục theo chủ sở hữu (`owner_id`):**
   - Với giai đoạn multi-user (T4–T5), tách lưu trữ file theo `owner_id` (ví dụ `<root>/tenants/<owner_id>/datasets/...` và `<root>/tenants/<owner_id>/runs/...`).
   - Trước khi khởi chạy container, `Supervisor` xác nhận `dataset`, `run_directory` và `resume_from` thuộc cùng `owner_id` với job (hoặc là dataset công khai/mẫu hệ thống chỉ đọc).
2. **Ranh giới tin cậy khi Host đọc output từ thư mục `:rw` của Worker:**
   - **Toàn bộ dữ liệu trong thư mục `:rw` (`/workspace/runs/<run_id>`) được coi là không tin cậy.** Hiện tại `util.read_json` và `GET /runs/{id}` đọc trực tiếp qua `Path.read_text()`, có thể bị mã độc trong worker lợi dụng bằng cách tạo symlink trỏ ra tệp nhạy cảm trên host (như `studio.db`, `/etc/passwd`) hoặc tạo FIFO / tệp khổng lồ gây treo hoặc tràn RAM của API server.
   - **Quy tắc đọc an toàn phía Host (trước khi tích hợp production):**
     - Mở tệp bằng **directory file descriptor (`dir_fd`)** của `run_dir` kết hợp đầy đủ cờ `os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK` trong lời gọi `os.open()` **trước khi** gọi `os.fstat(fd)` để kiểm tra `stat.S_ISREG(st.st_mode)` (chống symlink và race condition TOCTOU).
     - **Lý do kỹ thuật của `os.O_NONBLOCK`:** Nếu worker tạo FIFO (named pipe) tại `result.json` hoặc `status.json`, lời gọi `open()` thông thường (blocking) sẽ bị treo ngay ở tầng kernel khi chưa có writer ở đầu kia, trước khi kịp chạy tới bước `os.fstat(fd)` để từ chối FIFO; việc truyền `os.O_NONBLOCK` giúp `os.open()` trả về tức thì để `os.fstat(fd)` phát hiện tệp không phải regular file và đóng FD ngay lập tức.
     - Kiểm tra `stat.S_ISREG(st.st_mode)` trên FD đã mở (`os.fstat(fd)`): **chỉ đọc regular file**, từ chối thẳng symlink, FIFO, socket hoặc device node (đóng FD ngay trong khối `finally`).
     - Giới hạn kích thước tối đa (`max_bytes`, ví dụ `1–4 MB` cho `status.json`/`result.json`/`manifest.json`) và validate JSON schema chặt chẽ trước khi ghi vào DB hoặc trả về API.
     - **Không tin tưởng** bất kỳ đường dẫn host nào hay `owner_id` tự khai báo bên trong output của worker; tách metadata điều khiển/staging của host (`studio.db`, `container_id`, `attempt`, `cancel` state, `timeout_seconds`) khỏi vùng worker được phép ghi.
3. **Giữ đúng `run_id` thật và đủ bộ Companion Files khi `resume`:**
   - **Giữ `run_id` thật:** `worker.py` hiện lấy `out.name` làm `run_id` trong `events.jsonl` và `manifest.json` (nếu mount cố định `/workspace/run` thì mọi job đều bị ghi thành `run_id = "run"`). Do đó, thư mục run phải được mount tại `/workspace/runs/<run_id>` và truyền đối số `/workspace/runs/<run_id>` cho `neurostudio.worker`. Ở giai đoạn tích hợp, cập nhật thêm `worker.py` để ưu tiên dùng `run_id` đã xác thực từ control plane (`NS_RUN_ID` hoặc `task.json` đã khóa quyền).
   - **Đủ bộ file khi `resume`:** `engine/portable.py` khi resume không chỉ đọc `last.pt` mà còn tìm `best.pt` (báo lỗi `BEST_CHECKPOINT_MISSING` nếu thiếu) và `config.json` (đối với checkpoint cũ) trong cùng thư mục. Vì vậy, khi resume phải stage/mount chỉ đọc (`:ro`) **đầy đủ bộ artifact đã xác thực ownership/SHA256** (tối thiểu `last.pt`, `best.pt`, và `config.json` nếu có) vào cùng thư mục `/workspace/resume/` (hoặc cập nhật engine để đọc tường minh đường dẫn từng artifact).
4. **Bảng quy tắc Mount cơ bản cho mỗi container:**

| Đường dẫn trên Host | Đường dẫn trong Container | Quyền | Mục đích |
|---|---|---|---|
| `<run_dir>` (`.../runs/<run_id>`) | `/workspace/runs/<run_id>` | `rw` | Đọc `task.json`, `compiled-project/`, giữ đúng `run_id = <run_id>`, ghi `status.json`, `events.jsonl`, checkpoints, `worker.log` |
| `<dataset_dir>` (nếu có) | `/workspace/dataset` | `ro` | Đọc dữ liệu huấn luyện/đánh giá; chặn sửa đổi hoặc đầu độc dữ liệu gốc |
| `<parent_run>` hoặc thư mục staging `{last.pt, best.pt, config.json}` (nếu resume) | `/workspace/resume` | `ro` | Đọc đầy đủ bộ companion files khi resume |
| `<model_cache_dir>` (nếu dùng pretrained) | `/workspace/cache` | `ro` | Đọc trọng số pretrained đã pre-fetch trên host (`TORCH_HOME`, `HF_HOME`) khi `--network=none` |
| `<shared_benchmarks>` (nếu dùng) | `/workspace/benchmarks` | `ro` | Dataset benchmark dùng chung chỉ đọc |
| *(Không mount)* | `/tmp` | `rw,noexec,nosuid` (`tmpfs`) | Lưu file tạm trong RAM, giới hạn dung lượng (vd `512m`) |

5. **Ma trận Mount, Quyền và Ánh xạ Output theo từng `kind`:**

| Nhóm `kind` | Input Mounts (`:ro`) | Output Mounts (`:rw`) | Đường dẫn Output lưu DB (do Host tự dựng) |
|---|---|---|---|
| `train`, `task_train`, `task_study` | `/workspace/dataset` (`:ro`), `/workspace/resume` (`:ro`, nếu resume), `/workspace/cache` (`:ro`, nếu pretrained) | `/workspace/runs/<run_id>` (`:rw`) | `runs/<run_id>/` (từ `run_id` tin cậy của host) |
| `task_evaluate`, `task_predict`, `inference`, `evaluate`, `feature_maps`, `preview`, `explain` | `/workspace/dataset` (`:ro`), `/workspace/parent_run` (`:ro`; riêng nhánh `holdout()` ghi `test-evaluation.json` / `test-predictions.json` chỉ mở `:rw` hẹp hoặc ghi vào `runs/<run_id>` rồi host hợp nhất) | `/workspace/runs/<run_id>` (`:rw`) | `runs/<run_id>/` (hoặc artifact đánh giá trên `parent_run` đã xác thực) |
| `clean` | `/workspace/dataset` (`:ro`) | `/workspace/runs/<run_id>` (`:rw`), `/workspace/output_dataset` (`:rw` theo `<output_dataset_id>` do host cấp) | `result.dataset.path` = `<root>/tenants/<owner_id>/datasets/<output_dataset_id>/` |
| `export`, `task_export`, `exploration_export` | `/workspace/parent_run` (`:ro`) | `/workspace/runs/<run_id>` (`:rw`), `/workspace/exports/<export_id>` (`:rw`) | `output_directory` = `<root>/tenants/<owner_id>/exports/<export_id>/` |
| Các `kind` chưa có profile mount riêng (hoặc tác vụ mạng/bảo trì như `download`, `benchmark_download`, `backup`, `restore`) | **Từ chối chạy trong untrusted worker** | **Từ chối chạy trong untrusted worker** | Trả lỗi cấu hình rõ ràng ngay từ đầu; **tuyệt đối không** mount cả thư mục tenant để chạy tạm |

6. **Quy tắc ánh xạ đường dẫn hai chiều (Host <-> Container):**
   - **Host -> Container:** `DockerRunner` sinh `task.container.json` với đường dẫn đã quy đổi sang `/workspace/dataset/...`, `/workspace/resume/...`, `/workspace/parent_run/...`, `/workspace/output_dataset/...`, `/workspace/exports/<export_id>/...`.
   - **Container -> Host (lưu DB):** Host tự dựng đường dẫn lưu vào `studio.db` (`result.dataset.path`, `output_directory`, `manifest`) dựa trên `<owner_id>`, `<run_id>`, `<output_dataset_id>`, `<export_id>` tin cậy do host cấp phát; **tuyệt đối không** lưu thẳng đường dẫn `/workspace/...` hay bất kỳ đường dẫn tùy ý nào do worker trả về.
7. **Danh sách tuyệt đối KHÔNG mount vào worker:**
   - `studio.db`, `studio.db-wal`, `studio.db-shm` (dữ liệu tài khoản và toàn bộ dự án).
   - File `.env`, khóa ký token (`AuthService` secret), cấu hình hệ thống.
   - `/var/run/docker.sock` (chống container escape chiếm quyền root toàn host).
   - Thư mục gốc của `owner_id` hoặc thư mục của `owner_id` khác.

### 3.3. Giới hạn Tài nguyên (CPU / RAM / GPU / PIDs / Disk)

| Tài nguyên | Cấu hình Docker đề xuất (mỗi worker) | Ghi chú kỹ thuật |
|---|---|---|
| **CPU** | `--cpus=2.0` (hoặc cấu hình theo gói `1.0`–`4.0`) + giữ `OMP/MKL/OPENBLAS_NUM_THREADS=2` | Ngăn một job chiếm hết CPU của API server và các user khác |
| **RAM & Swap** | `--memory=4g --memory-swap=4g` | Đặt `memory-swap == memory` để tắt swap, tránh thrashing toàn máy chủ khi OOM |
| **Shared Memory** | `--shm-size=512m` | Mặc định Docker chỉ cấp `64m` cho `/dev/shm`, dễ làm crash PyTorch `DataLoader(num_workers>0)` |
| **Số tiến trình** | `--pids-limit=128` | Chặn fork bomb từ `metric_code` / `loss_code` hoặc thư viện sinh nhiều worker con |
| **Root Filesystem** | `--read-only` + `--tmpfs /tmp:rw,noexec,nosuid,size=512m` | Ngăn mã độc ghi đè binary hệ thống hoặc làm đầy overlayfs của Docker |
| **Disk Quota (RunDir)** | Giới hạn ngoài Docker (XFS `prjquota` / loop volume / kiểm tra kích thước định kỳ) | Docker không giới hạn dung lượng bind mount `:rw`; cần kiểm soát để tránh đầy ổ đĩa host |
| **GPU (tùy chọn)** | `--gpus '"device=0"'` (NVIDIA Container Toolkit) | **Lưu ý:** Docker không chia cứng VRAM giữa nhiều container trên cùng 1 GPU. Cần hàng đợi riêng cho GPU (chạy tuần tự 1 GPU job/lúc hoặc dùng NVIDIA MIG trên GPU hỗ trợ) kết hợp `torch.cuda.set_per_process_memory_fraction(...)` |

### 3.4. Chính sách Mạng (Network Policy) và Chuẩn bị Pretrained Model

- **Mặc định `--network=none`:** Áp dụng cho **tất cả** tác vụ chạy mô hình, xử lý dữ liệu và có khả năng chạy `metric_code`/`loss_code` (`train`, `task_train`, `task_study`, `task_evaluate`, `task_predict`, `exploration`, `study`, `profile`, `evaluate`, `inference`, `clean`, `feature_maps`, `preview`, `explain`, `doctor`). Container không có interface mạng ngoài `lo`, chặn hoàn toàn:
  - Rò rỉ dữ liệu ra ngoài (exfiltration).
  - Tấn công SSRF vào `127.0.0.1` (API nội bộ), mạng LAN/Docker bridge, hoặc cloud metadata (`169.254.169.254`).
  - Lợi dụng worker làm proxy/botnet.
- **Chuẩn bị Pretrained Model trước khi khóa mạng worker:**
  - `task_train` -> `engine/tasks.py:train` gọi `make_model(..., initialize=True)`, có thể tải trọng số từ `torchvision` hoặc Hugging Face `from_pretrained(source, revision=...)`. Khi cache trống và container chạy `--network=none`, worker sẽ lỗi ngay lập tức.
  - **Luồng chuẩn đề xuất:**
    1. **Pre-fetch/Stage trên Host trước khi enqueue:** Control plane (hoặc dịch vụ fetcher tách biệt có allowlist domain) tải sẵn trọng số model tin cậy trên host, **khóa chặt `revision`/commit hash và kiểm tra SHA256**.
    2. **Mount chỉ đọc (`:ro`) + Offline Mode:** Mount thư mục cache/model đã xác thực vào `/workspace/cache` (`:ro`), cấu hình biến môi trường `TORCH_HOME=/workspace/cache/torch`, `HF_HOME=/workspace/cache/huggingface`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`.
    3. **Lộ trình giai đoạn đầu:** Nếu chưa dựng bước pre-fetch, giới hạn rõ danh sách pretrained model được hỗ trợ sẵn bên trong worker image và từ chối model ngoài danh sách trước khi tạo container.
- **Tách riêng tác vụ cần Internet (`download`, `benchmark_download`):**
  - Các tác vụ này **không** nhận `metric_code`/`loss_code` do người dùng viết.
  - Không chạy chung profile với untrusted worker; nên tách thành fetcher service riêng hoặc container có firewall egress (chỉ mở HTTPS tới danh sách domain dataset được duyệt, chặn toàn bộ IP private/loopback/link-local).

### 3.5. User không phải Root và Linux Hardening

- Trong `Dockerfile` của worker image: tạo user cố định không có đặc quyền (ví dụ `uid=10001`, `gid=10001`, không có `sudo`).
- Khi chạy container:
  - `--user <host_uid>:<host_gid>` (hoặc đồng bộ UID với quyền thư mục `runs/<run_id>` trên host để worker ghi được `status.json` và `events.jsonl` mà không cần `chmod 777`; tuyệt đối từ chối chạy với UID/GID `0`).
  - `--cap-drop=ALL` (gỡ bỏ toàn bộ Linux capabilities).
  - `--security-opt=no-new-privileges:true` (chặn leo thang quyền qua setuid/setgid binaries).
  - Đặt `HOME=/tmp` để các thư viện Python/PyTorch/Matplotlib không cố ghi vào `/` đang ở chế độ `--read-only`, kết hợp `TORCH_HOME` / `HF_HOME` trỏ tới `/workspace/cache` (`:ro`) và `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`.

### 3.6. Dọn Container và Xử lý Hủy / Dừng / Timeout / Lỗi

1. **Định danh và gắn nhãn container:**
   - `--name ns-worker-<run_id>`
   - `--label neurostudio.managed=true --label neurostudio.run_id=<run_id> --label neurostudio.owner_id=<owner_id>`
   - **Không dùng `--rm` thuần túy** cho container production: chạy `docker run -d` để `Supervisor` đọc được `docker inspect` (`OOMKilled`, `ExitCode`) và lưu bằng chứng trước khi tự gọi `docker rm -f`.
2. **Tách quyền điều khiển Cancel / Timeout / Retry khỏi cờ trong vùng `:rw`:**
   - Do worker có quyền ghi trên `/workspace/runs/<run_id>` (`:rw`), mã độc trong worker có thể xóa file cờ `cancel` hoặc sửa `task.json` / `retry-device.json` để vô hiệu hóa việc hủy hoặc thao túng số lần thử lại.
   - **Quy tắc bắt buộc:** File cờ `cancel` / `stop` trong thư mục mount chỉ là **tín hiệu hợp tác** giúp worker tự thoát êm. Toàn bộ trạng thái điều khiển gồm `CANCEL_REQUESTED`, `STOP_REQUESTED`, `timeout_seconds` / deadline, số lần thử lại (`attempt`) và `container_id` phải do **control plane (host/DB)** lưu giữ và cưỡng chế thực thi độc lập, bất kể worker có xóa cờ hay sửa tệp trong `:rw`.
3. **Tách nhánh `Stop` sau epoch khỏi grace period `3–5s` của `Cancel` / `Timeout`:**
   - **Nhánh `Cancel` (`CANCEL_REQUESTED`) và `Timeout`:** Nếu container không tự thoát sau grace period `3–5` giây kể từ khi có yêu cầu hủy (hoặc ngay khi vượt `timeout_seconds` theo đồng hồ của host), `Supervisor` cưỡng chế `docker kill --signal=SIGTERM ns-worker-<run_id>`, chờ tối đa 2 giây rồi `SIGKILL` / `docker rm -f`.
   - **Nhánh `Stop` (`STOP_REQUESTED`):** `Stop` là dừng hợp tác cuối epoch để worker kịp lưu checkpoint và thoát êm (`INTERRUPTED`). Một epoch hợp lệ có thể kéo dài hơn 5 giây, nên **không** áp dụng grace period `3–5s` cho `Stop`. `Supervisor` chờ worker hoàn tất epoch hiện tại và chỉ ngắt cưỡng bức nếu vượt `stop_timeout` cấu hình riêng hoặc deadline tổng thể của host.
4. **Phân loại OOM chính xác (không suy ra OOM chỉ từ Exit Code `137`):**
   - Exit code `137` (`128 + SIGKILL`) có thể đến từ `cancel`, `timeout`, `docker rm -f` hoặc tiến trình tự thoát `137` khi `OOMKilled == false`.
   - **Thứ tự phân loại bắt buộc:**
     1. Ưu tiên nguyên nhân do host chủ động dừng (`CANCEL_REQUESTED`, `STOP_REQUESTED`, `timeout`, shutdown) trước.
     2. Chỉ kết luận lỗi OOM (`FAILED` với thông báo vượt RAM) khi `docker inspect` trả về `State.OOMKilled == true` (hoặc có sự kiện cgroup OOM đáng tin cậy).
     3. Nếu `ExitCode == 137` nhưng `State.OOMKilled == false` và không do host hủy, phân loại là `CRASH / SIGKILL` (không gán nhầm OOM).
   - Phải thực hiện `docker inspect` và ghi nhận trạng thái/log trước khi gọi `docker rm -f`.
5. **Thu hồi Container trên mọi nhánh lỗi (`finally` & Reconciliation):**
   - Nếu `status.json` hỏng cú pháp JSON, sai schema, đọc output lỗi, hoặc mất kết nối Docker CLI/SDK giữa chừng khi container vẫn còn sống, `Supervisor` **không được** chỉ đặt `process = None` rồi giải phóng slot.
   - Phải lưu `container_id` bền vững vào DB ngay khi tạo container, thực hiện chuỗi `kill -> wait -> inspect -> lưu bằng chứng/log -> rm -f` trong khối `finally` (và có vòng đối soát nền khi kết nối Docker phục hồi), và **chỉ giải phóng slot chạy** sau khi đã xác nhận container dừng hẳn.
6. **Dọn dẹp khi Supervisor khởi động lại (Crash Recovery):**
   - Trong `Supervisor.start()`, thay vì chỉ dựa vào `process.json`, liệt kê toàn bộ container có nhãn `neurostudio.managed=true`, đối chiếu với DB: bất kỳ container nào không còn thuộc job đang chạy hợp lệ đều bị `inspect -> lưu log -> docker rm -f` để tránh rò rỉ container mồ côi.

---

## 4. Phân biệt Docker Container với Ranh giới Bảo mật cho Mã Không Tin Cậy

Docker container tiêu chuẩn (`runc`) **chỉ là cơ chế đóng gói và cô lập tiến trình mức OS** (dựa trên Linux namespaces, cgroups, capabilities và seccomp mặc định). Khi triển khai cho **mã Python không tin cậy từ bên ngoài** (`metric_code`, `loss_code` hoặc script tùy ý), Docker tiêu chuẩn **không đủ** làm ranh giới bảo mật đơn lẻ:

| Khía cạnh | Docker container tiêu chuẩn (`runc`) | Ranh giới cần bổ sung cho mã không tin cậy |
|---|---|---|
| **Kernel** | Dùng chung Linux kernel với host. Một lỗ hổng syscall trên kernel cho phép thoát container (container escape). | Dùng **gVisor (`runsc`)** (user-space kernel chặn syscall trực tiếp) hoặc **Kata Containers / Firecracker microVM** (tách kernel riêng qua ảo hóa phần cứng). |
| **GPU & Driver** | Mount GPU (`--gpus`) đưa driver NVIDIA/CUDA vào container; bề mặt tấn công driver lớn, không cô lập VRAM cứng giữa nhiều tenant. | Cô lập theo node/VM riêng cho job GPU, dùng **NVIDIA MIG** (nếu phần cứng hỗ trợ), hoặc chỉ chạy mã không tin cậy trên CPU microVM trước khi tích hợp GPU multi-tenant. |
| **Tài nguyên I/O & Disk** | `--memory` / `--cpus` không chặn được ghi đầy bind mount `:rw` hay bão IOPS đĩa. | Bổ sung `--device-read-bps` / `--device-write-bps`, quota thư mục (XFS project quota / loop image giới hạn dung lượng) và giới hạn số file (inodes). |
| **Ngôn ngữ Python (`exec`)** | `custom_function()` vẫn gọi `exec()` với `__builtins__` đầy đủ bên trong container. | Kết hợp kiểm tra AST tĩnh (cấm `import`, `open`, `__dunder__`, `eval`, `exec`, `compile`) hoặc chỉ cho phép biểu thức an toàn kiểu `formula()` trong `objectives.py` đối với người dùng công cộng. |
| **Hạ tầng xung quanh** | Nếu API + DB + Worker cùng nằm trên 1 VPS, việc chiếm được host đồng nghĩa lộ toàn bộ `studio.db` và secrets. | Tách Worker Node riêng biệt với Control Plane (API + DB + AuthService), giao tiếp qua hàng đợi/object storage có phân quyền ngắn hạn theo từng job. |

**Kết luận kiến trúc:**
- **Giai đoạn nội bộ / lớp học tin cậy vừa phải:** Docker hardened (`--network=none`, `--read-only`, non-root, `--cap-drop=ALL`, `--pids-limit`, `--memory`, `--cpus`, mount hẹp theo `owner_id`) là bước nâng cấp thực tế và hiệu quả ngay.
- **Giai đoạn mở public cho mã người dùng bên ngoài:** Bắt buộc bổ sung gVisor/microVM, tách Worker Node khỏi DB/Auth và kiểm soát AST/tắt `exec` tùy ý.

---

## 5. Bảng Rủi ro và Biện pháp Giảm thiểu

| STT | Rủi ro | Mức độ | Nguyên nhân | Biện pháp giảm thiểu |
|---|---|---|---|---|
| R1 | Thoát container qua kernel/driver hoặc `docker.sock` | Nghiêm trọng | Dùng chung kernel trên `runc` hoặc cấu hình sai mount socket | Không bao giờ mount `docker.sock`; drop toàn bộ capabilities; bật `no-new-privileges`; dùng gVisor/microVM nếu mở public |
| R2 | Mã `custom_metrics`/`custom_loss` làm treo CPU hoặc tràn RAM/PIDs | Cao | `exec()` trong `objectives.py` không có giới hạn OS | Áp dụng `--cpus`, `--memory`, `--memory-swap`, `--pids-limit`, `timeout_seconds` và kill container quá hạn |
| R3 | Lộ dữ liệu giữa các người dùng qua đường dẫn mount | Cao | `task.json` dùng đường dẫn chung trong `store.root` | Tách thư mục theo `owner_id`; mount `:ro` chỉ đúng `dataset` của job; không mount `studio.db` hay thư mục user khác |
| R4 | Ghi đầy ổ đĩa host qua `worker.log`, checkpoints hoặc `events.jsonl` | Trung bình | Bind mount `:rw` không tự giới hạn dung lượng trên Docker | Giới hạn kích thước log, áp dụng disk quota mức filesystem/project quota, dọn `runs/` cũ theo chính sách lưu trữ |
| R5 | Container mồ côi khi API/Supervisor restart hoặc crash | Trung bình | Tiến trình quản lý chết trước khi gọi `docker rm` | Gắn label `neurostudio.managed=true`; dọn mọi container mồ côi trong `Supervisor.start()` |
| R6 | `DataLoader` PyTorch crash do `/dev/shm` nhỏ | Trung bình | Mặc định Docker cấp `64MB` cho `/dev/shm` | Cấp `--shm-size=512m` (hoặc cấu hình theo RAM job) |
| R7 | Sai lệch quyền file (root-owned files) trên host | Thấp | Container chạy user `root` mặc định tạo file trong `:rw` mount | Chạy `--user <uid>:<gid>` khớp user sở hữu workspace trên host |

---

## 6. Kế hoạch Thử nghiệm và Tiêu chí Giai đoạn Sau

### 6.1. Kế hoạch thử nghiệm (Test Plan)

1. **Kiểm thử đơn vị (Unit tests — có thể mock Docker CLI):**
   - Kiểm tra hàm dựng lệnh `docker run`: đầy đủ cờ `--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, `--pids-limit`, `--memory`, `--cpus`, `--user`, mount `/workspace/runs/<run_id>` giữ đúng `run_id` thật.
   - Kiểm tra ánh xạ đường dẫn hai chiều theo ma trận `kind`, từ chối mount ngoài thư mục `owner_id`, và từ chối rõ ràng các `kind` chưa có profile mount riêng.
   - Kiểm tra bộ đọc an toàn phía host: mở bằng `dir_fd + O_NOFOLLOW + O_NONBLOCK` trước `os.fstat(fd)`, từ chối symlink trỏ ngoài `run_dir`, FIFO (không bị treo tại `open()`), device node và tệp vượt `max_bytes`.
2. **Kiểm thử tích hợp với Docker Engine thật (Integration tests):**

| Mã TC | Kịch bản kiểm thử | Kết quả kỳ vọng |
|---|---|---|
| TC-01 | **Normal run & Non-root:** Worker chạy tác vụ chuẩn với UID/GID != 0 | `status.json` = `COMPLETED`, `events.jsonl` có `run_id` thật, file output thuộc UID host |
| TC-02 | **Host đọc output an toàn (Symlink / FIFO / Oversize):** Worker tạo symlink trỏ `/etc/passwd`, FIFO hoặc `status.json` quá lớn trong `:rw` | Host mở bằng `dir_fd + O_NOFOLLOW + O_NONBLOCK` trước `os.fstat(fd)`, kiểm tra `S_ISREG` & `max_bytes` -> từ chối đọc ngay lập tức (không treo trên FIFO), không rò rỉ dữ liệu hay treo API |
| TC-03 | **Worker xóa cờ `cancel` / sửa `task.json`:** Worker xóa file `cancel` hoặc sửa `retry-device.json` để trốn hủy | Control plane vẫn căn cứ `CANCEL_REQUESTED` / deadline trong DB để cưỡng chế `SIGTERM` -> `SIGKILL` -> `docker rm -f` |
| TC-04 | **Tách nhánh `Stop` epoch dài > 5s:** Gửi `STOP_REQUESTED` khi epoch kéo dài `> 5s` | Không bị kill nhầm sau 3–5s; worker hoàn tất epoch, lưu checkpoint và thoát êm (`INTERRUPTED`) |
| TC-05 | **Giữ đúng `run_id` thật:** Chạy song song/tuần tự 2 job khác nhau | `events.jsonl` và `manifest.json` ghi đúng `run_id` riêng của từng job (không bị gán cứng `"run"`) |
| TC-06 | **Resume đủ companion files:** Resume với bộ `last.pt`, `best.pt`, `config.json` (và trường hợp không có epoch mới) | Mount đủ vào `/workspace/resume` (`:ro`), không lỗi `BEST_CHECKPOINT_MISSING`, giữ nguyên `best.pt` khi không có epoch mới |
| TC-07 | **Pretrained model offline:** Chạy `task_train` với cache ban đầu trống nhưng đã pre-fetch & mount `:ro` vào `/workspace/cache` | Chạy thành công với `--network=none`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` |
| TC-08 | **Phân biệt `OOMKilled=true` vs `ExitCode=137`:** (a) Vượt `--memory`; (b) Thoát/bị `SIGKILL` khi `OOMKilled=false` | (a) Phân loại `OOM`; (b) Phân loại `CRASH / SIGKILL`, không báo nhầm OOM |
| TC-09 | **Thu hồi container trên mọi nhánh lỗi:** `status.json` hỏng cú pháp hoặc Docker SDK/CLI lỗi tạm thời | Khối `finally` / reconciliation vẫn `kill -> wait -> inspect -> lưu log -> rm -f`, chỉ giải phóng slot khi container đã dừng |
| TC-10 | **Negative tests cho Demo (`run_demo.sh`):** Chạy với `--user 0:0`, dataset `:rw`, hoặc `--network=bridge` | Cả 3 kịch bản đều trả `status.json` = `FAILED` và exit code khác `0` |

### 6.2. Tiêu chí nghiệm thu để chuyển sang giai đoạn triển khai (T3–T5)

- [ ] Toàn bộ test tích hợp ở mục 6.1 đạt trên môi trường Linux có Docker Engine.
- [ ] Đã tích hợp `owner_id` từ tầng Storage/Auth (T4) để tách thư mục `tenants/<owner_id>/` trước khi bật multi-user Docker worker.
- [ ] Có chính sách dọn dẹp container mồ côi và giới hạn dung lượng đĩa cho `runs/`.
- [ ] Có quyết định rõ của nhóm hạ tầng về việc: chỉ cho phép người dùng nội bộ dùng `custom_code` trên Docker hardened, hay bật gVisor/Kata cho người dùng công cộng.

---

## 7. Chi phí Vận hành và Trạng thái Demo

### 7.1. Chi phí vận hành ước tính

- **Dung lượng Image:**
  - Image CPU nhẹ (`python:3.12-slim` + `numpy`/`scikit-learn`/`torch-cpu`): khoảng `1.2 – 2.5 GB`.
  - Image GPU (`CUDA runtime` + `torch` + `torchvision`): khoảng `6 – 10 GB` trên đĩa host.
- **Overhead khởi động:** Tạo/xóa container mất khoảng `0.3 – 1.5 giây` mỗi job (không đáng kể so với tác vụ huấn luyện, nhưng cần lưu ý với các tác vụ rất ngắn như `preview` hoặc `task_predict` — có thể giữ nguyên hoặc dùng warm-worker pool không chia sẻ giữa các user).
- **Quản trị:** Cần Docker Engine trên Linux VPS (hoặc Docker Desktop/WSL2 trên máy dev Windows), giám sát dung lượng `/var/lib/docker`, và cấu hình log rotation.

### 7.2. Trạng thái chạy Demo trên môi trường hiện tại

- **Bộ demo đã hoàn thiện tại:** [scripts/docker-worker-demo/](../scripts/docker-worker-demo/) (`Dockerfile`, `demo_worker.py`, `run_demo.sh`, `README.md`).
- **Môi trường kiểm chứng thực tế:** Arch Linux, Docker Engine, chạy dưới tài khoản người dùng thường (`tabby`, `uid=1000`, `gid=1000`; script từ chối thực thi nếu `UID=0` hoặc `GID=0`).
- **Cập nhật hoàn tất theo review:**
  - Đã bổ sung `os.O_NONBLOCK` kết hợp `os.O_NOFOLLOW | os.O_RDONLY` trước `os.fstat(fd)` trong thiết kế bộ đọc an toàn phía host (Mục 3.1, 3.2 và 6.1) để tránh treo trên FIFO.
  - Đã siết chặt negative runner trong `run_demo.sh`: từ chối `rc` `125/126/127`, loại bỏ fallback tự dựng `FAILED`, kiểm tra đúng nguyên nhân từng negative case (`dataset_readonly is False`, `network_isolated is False`, `SECURITY_VIOLATION` + `docker inspect` khi `uid_zero` không ghi được `status.json`), và bổ sung chế độ `--self-test` (mock Docker CLI).
- **Kết quả kiểm tra:**
  - **Kiểm tra cú pháp & định dạng:** `python3 -m py_compile scripts/docker-worker-demo/demo_worker.py`, `bash -n scripts/docker-worker-demo/run_demo.sh` và `git diff --check` đều đạt (`exit 0`).
  - **Self-test harness (`./scripts/docker-worker-demo/run_demo.sh --self-test`):** Đạt (tất cả kịch bản giả lập lỗi `125/126/127`, thiếu `status.json`/log và `FAILED` sai nguyên nhân đều bị harness từ chối với exit code khác `0`; các kịch bản negative hợp lệ đều đạt).
  - **Chặn quyền root (`sudo ./scripts/docker-worker-demo/run_demo.sh`):** Từ chối thực thi ngay từ đầu với lỗi `UID=0, GID=0`, đảm bảo không ghi đè user non-root.
  - **Chạy thật với Docker daemon (`./scripts/docker-worker-demo/run_demo.sh`):**
    - **Normal run:** Build image `neurostudio-worker-demo:local` và chạy container thành công (`state: COMPLETED`, `rows: 3`, `mean: 15.0`, `uid=1000`, `gid=1000`, `dataset_readonly: true`, `network_isolated: true`).
    - **Negative cases:** Đã chạy kiểm chứng thực tế cả 3 kịch bản (`uid_zero` xác nhận `rc=1` + log `SECURITY_VIOLATION` + `docker inspect` `User=0:0`; `dataset_rw` và `network_bridge` xác nhận `rc=1`, `state=FAILED` khớp đúng nguyên nhân probe thất bại).
