# Quy tắc làm việc và quy trình Git/GitHub

Áp dụng cho Ban Chuyên Môn LAILA tại [NeuroStudio-LAILA](https://github.com/maithedung79/NeuroStudio-LAILA).

**Luồng chung:** đọc issue → cập nhật main → tạo branch → sửa và kiểm thử → commit → push → mở PR → xử lý review → merge → đồng bộ lại.

## 1. Nguyên tắc chung

- Mỗi người có branch riêng; mỗi PR giải quyết một issue hoặc một đầu việc rõ ràng.
- Không push trực tiếp lên main; không dùng quyền quản trị để bỏ qua review hoặc CI.
- Chỉ sửa file được giao. Nếu cần sửa file chung hoặc file của người khác, thống nhất trong issue/PR và chỉ định một người thực hiện.
- Không commit mật khẩu, token, .env, database đang sử dụng, dữ liệu riêng, log, môi trường ảo, node_modules hoặc file tạm.
- Không tự đổi hợp đồng API, thêm thư viện, sửa lockfile, CI hay cấu hình bảo mật ngoài phạm vi.
- Không tự approval PR của mình. Cộng tác viên chỉ push lên branch công việc và mở PR; chỉ @maithedung79 được chốt merge vào main qua PR sau kiểm tra/review. CI xanh chưa thay thế review.
- Cài đặt và lệnh chạy: [SETUP.md](SETUP.md). Hợp đồng module: [API.md](API.md).

## 2. Tên branch

Mẫu: `<loại>/<số-issue>-<người-làm>-<tính-năng>`.

Ví dụ `feat/3-phuclam-auth-api` cho biết: thêm tính năng, issue #3, Phúc Lâm phụ trách, phần API xác thực.

- **Loại:** dùng các loại trong bảng dưới.
- **Issue:** ghi số, không có dấu #.
- **Người làm:** dùng tên viết liền, không dấu, chữ thường và thống nhất theo bảng phân công T2. Nếu trùng tên, thống nhất thêm họ/tên đệm.
- **Tính năng:** mô tả ngắn bằng tiếng Anh, ngăn cách các từ bằng dấu gạch ngang.
- Không dùng khoảng trắng hoặc tên chung chung như `fix`, `test`, `new-branch`, `code-cua-minh`.

| Loại | Mục đích | Ví dụ |
| --- | --- | --- |
| feat | Tính năng | `feat/3-phuclam-auth-api` |
| fix | Sửa lỗi | `fix/5-trungkien-token-expiry` |
| test | Chỉ bổ sung/sửa kiểm thử | `test/6-vanphong-auth-contracts` |
| docs | Tài liệu | `docs/7-chienthang-docker-worker-rfc` |
| refactor | Đổi cấu trúc, giữ hành vi | `refactor/3-phuclam-auth-errors` |
| chore | Bảo trì đã thống nhất | `chore/16-thedung-client-test-command` |

### Tên branch cho các đầu việc T2

| Người phụ trách | Issue | Tên branch |
| --- | --- | --- |
| Võ Trần Phúc Lâm | #3 | `feat/3-phuclam-auth-api` |
| Trần Anh Minh | #4 | `feat/4-anhminh-user-repository` |
| Phạm Đình Trung Kiên | #5 | `feat/5-trungkien-auth-service` |
| Lê Văn Phong | #6 | `test/6-vanphong-auth-contracts` |
| Bùi Chiến Thắng | #7 | `docs/7-chienthang-docker-worker-rfc` |
| Trần Tuấn Khang | #8 | `feat/8-tuankhang-auth-ui` |
| Mai Thế Dũng | #16 | `feat/16-thedung-auth-client` |

Việc nhỏ chưa có issue dùng `<loại>/<người-làm>-<tính-năng>`, ví dụ `docs/thedung-contributing-workflow`. Khi tạo branch cho một đầu việc có issue, dùng đủ cả bốn phần.

Tên branch là quy ước quản lí, không tự giới hạn quyền GitHub theo người có tên trên branch. Branch đang có PR giữ nguyên tên để tránh gián đoạn; áp dụng mẫu mới khi tạo branch tiếp theo.

## 3. Commit message và comment review

Commit message là nội dung nhập bằng `git commit -m`. Mẫu: `<type>(<scope>): <mô tả ngắn>`.

- Type: feat, fix, test, docs, refactor, chore.
- Scope là module: auth, db, ui, client, workflow...
- Một commit gom một thay đổi có ý nghĩa. Tiêu đề nên ngắn, khoảng 72 ký tự trở xuống; mô tả điều đã đổi, tránh “update”, “done”, “fix bug”.
- Có thể viết mô tả bằng tiếng Việt rõ nghĩa; giữ type/scope theo quy ước.
- Khi sửa theo review, mặc định tạo commit mới trên cùng branch. Không amend/rebase commit đã được người khác dùng.

```text
feat(auth): add register and login routes
fix(auth): reject expired session tokens
test(db): cover duplicate usernames ignoring case
docs(workflow): explain pull request review process
```

Comment review cần có vị trí, vấn đề, lý do và đề nghị cụ thể:

> auth/service.py: verify_token đang chấp nhận token hết hạn. Nhờ kiểm tra exp với clock hiện tại và thêm test TOKEN_EXPIRED.

Khi sửa xong, trả lời bằng commit và kết quả kiểm tra thực tế. Không bấm Resolve conversation khi vấn đề chưa được xử lý/thống nhất.

## 4. Lần đầu lấy dự án

```bash
git clone https://github.com/maithedung79/NeuroStudio-LAILA.git
cd NeuroStudio-LAILA
git remote -v
uv sync --extra engine --extra dev --locked
npm ci --prefix apps/web --no-audit --no-fund
```

Hướng dẫn này giả định origin là repo maithedung79/NeuroStudio-LAILA. Nếu dùng fork cá nhân, thống nhất remote và base PR trước. Xem [SETUP.md](SETUP.md) để cài môi trường phù hợp.

## 5. Quy trình cho mỗi đầu việc

Ví dụ dưới đây dùng issue #3 và branch feat/3-phuclam-auth-api. Thay bằng số issue, branch và file thật của mình.

### Bước 1 — Đọc issue, kiểm tra việc đang làm

Đọc yêu cầu, phạm vi file, hợp đồng, hạn nộp và tiêu chí nghiệm thu.

```bash
git status
git branch --show-current
```

Nếu còn thay đổi chưa commit, lưu bằng commit trên đúng branch hoặc stash có ghi chú trước khi chuyển branch. Không dùng lệnh xóa/hoàn tác để ép cây làm việc sạch.

### Bước 2 — Pull main mới nhất rồi tạo branch

Khi cây làm việc đã sạch:

```bash
git switch main
git pull --ff-only origin main
git switch -c feat/3-phuclam-auth-api
```

Nếu --ff-only thất bại do main local có commit riêng, dừng kiểm tra lịch sử; không reset hoặc force push.

### Bước 3 — Sửa và tự kiểm tra

Làm đúng phạm vi issue, dùng mock/fake nếu module người khác chưa hoàn thành.

```bash
git diff
git diff --check
uv run --no-sync ruff check src tests
uv run --no-sync pytest -v
```

Nếu sửa Frontend, chạy thêm:

```bash
npm run build --prefix apps/web
```

Chạy thêm test riêng được yêu cầu trong issue. Nếu chỉ sửa tài liệu, kiểm tra nội dung, liên kết, ví dụ lệnh và git diff --check; không cần cài toàn bộ ML để sửa văn bản. CI vẫn chạy theo workflow của repo.

Build Frontend có thể đổi src/neurostudio/static/: đọc diff trước khi quyết định commit. Không hoàn tác cả thư mục nếu chưa chắc không có việc cần giữ.

### Bước 4 — Stage file cụ thể và commit

```bash
git add src/neurostudio/auth/routes.py src/neurostudio/auth/dependencies.py tests/test_auth_routes.py
git diff --cached
git diff --cached --check
git commit -m "feat(auth): add authentication routes"
```

Chỉ stage file thực tế thuộc đầu việc của mình. Tránh git add . theo thói quen; luôn đọc diff đã stage để tránh lọt file tạm hoặc thay đổi ngoài phạm vi.

### Bước 5 — Push branch

```bash
git push -u origin feat/3-phuclam-auth-api
```

Các lần sau trên cùng branch dùng git push. Không push branch công việc vào main hoặc dùng --force khi gặp lỗi.

### Bước 6 — Mở Pull Request

Base là main, compare là branch công việc. Mở bằng GitHub hoặc CLI:

```bash
gh pr create --repo maithedung79/NeuroStudio-LAILA --base main --head feat/3-phuclam-auth-api
```

Chưa xong thì mở Draft PR; chuyển Ready for review khi đã tự kiểm tra.

Mẫu mô tả PR:

```markdown
## Thay đổi
- Hành vi thay đổi và lý do.
- Phạm vi file và cách dùng module.

## Kiểm tra
- Lệnh đã chạy và kết quả thực tế.
- Ảnh/demo nếu sửa giao diện.
- Trường hợp chưa kiểm tra hoặc giới hạn còn lại.

Closes #3
```

Closes #3 dùng khi PR hoàn tất toàn bộ issue; nếu chỉ làm một phần, dùng Refs #3 để tránh đóng sớm. Thay số issue cho đúng.

Dán link PR vào đúng dòng của mình, cột Pull Request trong tab DỰ ÁN, và đồng bộ hai sheet quản lí/chính thức. Không đổi phân công hoặc trạng thái của người khác.

### Bước 7 — Theo dõi CI và review

- Bắt buộc xanh hai check build (ubuntu-latest) và build (windows-latest).
- PR cần ít nhất một approval, review CODEOWNER và xử lý hết conversation theo cấu hình repo.
- CODEOWNER hiện tại là @maithedung79. Tác giả không thể tự approval; PR do trưởng ban viết cần người khác có quyền Write review trước khi trưởng ban chốt theo bảo vệ hiện hành. Không tự tắt bảo vệ để merge.
- CI đỏ: đọc log, sửa và push vào chính branch đó. Không tạo PR mới cho cùng việc.
- Trả lời từng góp ý; khi đã xử lý thì ghi commit/kết quả kiểm tra. Commit mới có thể làm approval cũ mất hiệu lực, cần review lại.
- Người review kiểm tra hành vi, hợp đồng, test và phạm vi; tránh góp ý mơ hồ hoặc chỉ bấm approve mà chưa đọc diff.

### Bước 8 — Cập nhật branch nếu main có code mới

Commit xong công việc hiện tại và kiểm tra cây làm việc sạch trước:

```bash
git fetch origin
git merge origin/main
```

Nếu có conflict, xử lý theo mục 6. Sau khi gộp, chạy lại test/build phù hợp rồi git push.

### Bước 9 — Merge, bàn giao và đồng bộ máy

Chỉ @maithedung79 chốt merge vào main sau khi CI/review/conversation đạt yêu cầu. Quy tắc main đang chặn cập nhật trực tiếp, xóa và force push; chỉ chủ repo được cập nhật qua PR. Cộng tác viên Write vẫn tạo/cập nhật branch công việc và mở PR bình thường. Quyền này áp dụng cho các branch không được bảo vệ, không phải cơ chế khóa từng branch theo tác giả.

Ưu tiên Squash and merge nếu có; tên commit squash theo quy ước ở mục 3. Người khác review PR do trưởng ban viết; tác giả không tự approval.

Khi PR đã merge trên GitHub, cập nhật trạng thái bàn giao và đồng bộ máy:

```bash
git switch main
git pull --ff-only origin main
git branch -d feat/3-phuclam-auth-api
```

Sau squash merge, git branch -d có thể báo chưa merge: giữ branch local, xác nhận PR và đối chiếu thay đổi trước khi dọn; không đổi ngay sang -D. Có thể bấm Delete branch trên PR đã merge để xóa branch remote không còn ai sử dụng.

## 6. Xử lý conflict và lỗi push

Khi merge conflict:

1. Chạy git status và mở từng file có conflict.
2. Đọc cả hai phía, bỏ dấu <<<<<<<, =======, >>>>>>> và giữ kết quả đúng hợp đồng.
3. Nếu đụng file người khác phụ trách, trao đổi trước khi chốt.
4. Stage từng file đã giải quyết, đọc diff, chạy lại test/build rồi commit và push.

Ví dụ, thay đường dẫn bằng file thật:

```bash
git add path/to/resolved-file.py
git diff --cached
git diff --cached --check
git commit -m "chore(auth): merge latest main"
git push
```

Nếu chưa biết cách gộp, git merge --abort quay về trước lần merge đó để nhờ hỗ trợ. Không dùng git reset --hard để bỏ qua conflict.

| Lỗi | Cách xử lý |
| --- | --- |
| Không có quyền push | Gửi tên tài khoản GitHub cho trưởng ban kiểm tra; không mượn mật khẩu/token. |
| Branch remote có commit mới | git fetch origin, đọc lịch sử/diff, phối hợp người đã push, merge branch remote đúng tên rồi test lại. |
| Main bị bảo vệ | Push branch công việc và mở PR. |
| File bị ignore | Đọc .gitignore, thống nhất vị trí file; không force-add file bí mật/tạm. |

Không dùng force push hoặc thay cấu hình bảo vệ nhánh để giải quyết nhanh.

## 7. Phân vùng làm việc song song T2 (04–10/12/2026)

Issue T2 là phân công hiện hành; roadmap T3–T5 trong tài liệu cũ sẽ được rà soát sau T2.

| Người phụ trách | Issue | File/thư mục sở hữu |
| --- | --- | --- |
| Võ Trần Phúc Lâm | [#3](https://github.com/maithedung79/NeuroStudio-LAILA/issues/3) | auth/routes.py, auth/dependencies.py, tests/test_auth_routes.py |
| Trần Anh Minh | [#4](https://github.com/maithedung79/NeuroStudio-LAILA/issues/4) | auth/repository.py, tests/test_auth_repository.py |
| Phạm Đình Trung Kiên | [#5](https://github.com/maithedung79/NeuroStudio-LAILA/issues/5) | auth/service.py, auth/session_store.py, hai file test tương ứng |
| Lê Văn Phong | [#6](https://github.com/maithedung79/NeuroStudio-LAILA/issues/6) | auth/contracts.py, auth/__init__.py, tests/test_auth_contracts.py, docs/API.md |
| Bùi Chiến Thắng | [#7](https://github.com/maithedung79/NeuroStudio-LAILA/issues/7) | docs/DOCKER_WORKER_RFC.md, scripts/docker-worker-demo/ |
| Trần Tuấn Khang | [#8](https://github.com/maithedung79/NeuroStudio-LAILA/issues/8) | apps/web/src/auth/ui/ |
| Mai Thế Dũng | [#16](https://github.com/maithedung79/NeuroStudio-LAILA/issues/16) | apps/web/src/auth/client/, docs/WEEK2_COORDINATION.md |

auth/... trong bảng là src/neurostudio/auth/.... Xem issue để biết đầy đủ file test và tiêu chí.

- Bắt đầu từ docs/API.md, mock/fake và test riêng. Có thể mở draft PR hợp đồng #6 sớm khi thuận tiện; đây không phải hạn nộp bắt buộc. Các nhánh dùng đặc tả đã có, không yêu cầu người khác hoàn thành trước hạn để mình bắt đầu làm.
- T2 nộp PR chậm nhất **23:59 ngày 10/12/2026**, giờ Việt Nam. Review/tích hợp bắt đầu **từ 11/12/2026**, sau hạn nộp; không bớt ngày làm của cộng tác viên để dành ngày review.
- Không tự sửa api.py, storage.py, main.tsx, CSS/i18n chung, tests/conftest.py, package/lockfile hoặc CI trong các PR T2.
- Đề nghị đổi giao diện trong issue; người sở hữu hợp đồng cập nhật một lần để mọi nhánh đồng bộ. Không tự viết thay chức năng người khác để test.

### Hạn nộp đủ 7 ngày từ T2 trở đi

Tuần làm việc tính từ thứ Sáu đến hết thứ Năm. Hạn cuối là 23:59 ngày cuối tuần, giờ Việt Nam (UTC+7), áp dụng cho nội dung và dự án. Tuần 1 đã qua giữ nguyên dữ liệu và thời hạn cũ.

| Tuần | Thời gian làm việc (đủ 7 ngày) | Hạn cuối | Review/tích hợp bắt đầu |
| --- | --- | --- | --- |
| T2 | 04–10/12/2026 | 23:59 ngày 10/12/2026 | Từ 11/12/2026 |
| T3 | 11–17/12/2026 | 23:59 ngày 17/12/2026 | Từ 18/12/2026 |
| T4 | 18–24/12/2026 | 23:59 ngày 24/12/2026 | Từ 25/12/2026 |
| T5 | 25–31/12/2026 | 23:59 ngày 31/12/2026 | Từ 01/01/2027 |

Các mốc trao đổi hoặc draft giữa tuần là khuyến khích, không phải hạn hoàn thành sớm. Việc phụ thuộc module thật được ghép sau hạn nộp; trong tuần dùng hợp đồng và fake để làm song song. Mốc bắt đầu review không phải cam kết hoàn tất review/merge trong cùng ngày.

## 8. Checklist xin review

- [ ] Đúng issue, branch và phạm vi file; không có thông tin bí mật/file tạm.
- [ ] Đọc diff, chạy kiểm tra phù hợp và báo kết quả thực tế.
- [ ] PR có mô tả, Closes/Refs đúng ý nghĩa, ảnh/demo hoặc giới hạn nếu cần.
- [ ] Link PR và trạng thái bàn giao trên hai sheet nhất quán.
- [ ] CI xanh, đã xử lý góp ý, có người khác review; chỉ chủ repo chốt merge vào main.
