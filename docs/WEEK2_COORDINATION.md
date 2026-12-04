# Điều phối T2 và bàn giao HTTP client Auth

T2: **04–10/12/2026**. Hạn nộp **23:59 ngày 10/12/2026**, giờ Việt Nam (UTC+7); review bắt đầu **từ 11/12/2026**. Mỗi người có trọn 7 ngày. Draft PR sớm là khuyến khích, không phải hạn hoàn thành sớm.

Phân công hiện hành nằm trong issues #3–#8, #16 và hai sheet quản lí/chính thức. Lộ trình chia tuần cũ trong MASTERPLAN.md cần rà soát lại sau T2; không dùng lịch cũ để giao lại UI/RFC hoặc yêu cầu ghép module thật trước hạn.

## 1. Chủ sở hữu file và nơi bàn giao PR

Một branch, một PR cho mỗi đầu việc. PR ghi `Closes #<issue>` khi hoàn tất, hoặc `Refs #<issue>` khi mới bàn giao một phần. Cập nhật URL PR trong issue và đúng dòng DỰ ÁN trên cả hai sheet; GitHub cũng hiển thị PR liên kết trong mục Development của issue.

| Người phụ trách | Issue / theo dõi PR | Branch | File/thư mục sở hữu |
| --- | --- | --- | --- |
| Võ Trần Phúc Lâm | [#3](https://github.com/maithedung79/NeuroStudio-LAILA/issues/3) | `feat/3-phuclam-auth-api` | `src/neurostudio/auth/routes.py`, `dependencies.py`; `tests/test_auth_routes.py` |
| Trần Anh Minh | [#4](https://github.com/maithedung79/NeuroStudio-LAILA/issues/4) | `feat/4-anhminh-user-repository` | `src/neurostudio/auth/repository.py`; `tests/test_auth_repository.py` |
| Phạm Đình Trung Kiên | [#5](https://github.com/maithedung79/NeuroStudio-LAILA/issues/5) | `feat/5-trungkien-auth-service` | `src/neurostudio/auth/service.py`, `session_store.py`; hai file test tương ứng |
| Lê Văn Phong | [#6](https://github.com/maithedung79/NeuroStudio-LAILA/issues/6) | `test/6-vanphong-auth-contracts` | `src/neurostudio/auth/contracts.py`, `__init__.py`; `tests/test_auth_contracts.py`; `docs/API.md` |
| Bùi Chiến Thắng | [#7](https://github.com/maithedung79/NeuroStudio-LAILA/issues/7) | `docs/7-chienthang-docker-worker-rfc` | `docs/DOCKER_WORKER_RFC.md`; demo nếu khả thi trong `scripts/docker-worker-demo/` |
| Trần Tuấn Khang | [#8](https://github.com/maithedung79/NeuroStudio-LAILA/issues/8) | `feat/8-tuankhang-auth-ui` | `apps/web/src/auth/ui/` |
| Mai Thế Dũng | [#16](https://github.com/maithedung79/NeuroStudio-LAILA/issues/16) | `feat/16-thedung-auth-client` | `apps/web/src/auth/client/`; tài liệu này |

Không sửa chung `api.py`, `storage.py`, `main.tsx`, CSS/i18n chung, `tests/conftest.py`, workflow CI hoặc package/lockfile trong các PR này. Nếu phát sinh thay đổi hợp đồng, trao đổi trong issue và để người sở hữu hợp đồng cập nhật một lần.

Mỗi nhánh tự kiểm thử bằng fake/mock. Có thể bắt đầu ngay từ [API.md](API.md); không yêu cầu người khác nộp sớm. Việc ghép backend, UI, bootstrap local và phân quyền toàn app nằm ngoài nghiệm thu client T2.

## 2. Ranh giới hợp đồng

### Backend

- #6 sở hữu dataclass/Protocol/exception trong API.md: UserRecord, AuthenticatedUser, UserRepository, AuthService, OwnershipRepository, DuplicateUserError và AuthError.
- #3 sở hữu HTTP router/dependencies, chuyển đổi cookie/Bearer/CSRF và lỗi HTTP; factory `create_auth_router(user_repo, auth_service)` nhận đối tượng thật hoặc fake.
- #4 sở hữu bảng users và repository, không làm bảng phiên. #5 sở hữu dịch vụ băm/ký token và lưu thu hồi phiên, không viết HTTP dependency.
- Cookie tài khoản là `neuro_auth` (HttpOnly), tách cookie bootstrap local `neuro_session`. Header `X-NeuroStudio` nhận token bootstrap local, không nhận access_token tài khoản.
- Khi tích hợp sau T2, nhóm backend cần đồng bộ các quyết định cookie/CSRF này vào API.md. Client không thay đổi middleware loopback/Origin hiện tại.

### Frontend

Nguồn type thật: [types.ts](../apps/web/src/auth/client/types.ts).

```ts
type AuthUser = {
  id: string; username: string; email: string; display_name: string; created_at: number;
};
type AuthSession = {
  user: AuthUser; access_token: string; token_type: 'bearer'; expires_at: number;
};
type AuthMe = {user: AuthUser; expires_at: number};
type RegisterInput = {username: string; email: string; password: string; display_name?: string};
type LoginInput = {identifier: string; password: string};
interface AuthClient {
  register(input: RegisterInput): Promise<AuthSession>;
  login(input: LoginInput): Promise<AuthSession>;
  me(): Promise<AuthMe>;
  logout(): Promise<{logged_out: true}>;
}
```

UI #8 nhận `client: AuthClient` qua props, có thể dùng kiểu tương đương cục bộ ở `ui/contracts.ts` để làm độc lập. TypeScript structural typing cho phép ghép với client thật sau. UI không import implementation HTTP để test form.

Factory: `createAuthClient({fetchImpl, getCsrfToken, baseUrl?})`. Hai callback được inject; baseUrl mặc định `/api/v1`, chỉ nhận đường dẫn cùng origin bắt đầu bằng `/`, không nhận URL ngoài, query hoặc fragment. Dấu `/` cuối được chuẩn hóa.

Ví dụ tạo client trong bước tích hợp sau T2, khi app đã có provider token bootstrap:

```ts
import {createAuthClient} from '../apps/web/src/auth/client/http.js';

export function makeAppAuthClient(readLocalCsrfToken: () => string) {
  return createAuthClient({
    fetchImpl: globalThis.fetch.bind(globalThis),
    getCsrfToken: readLocalCsrfToken,
  });
}
```

Đường dẫn import ví dụ tính từ file đặt trong docs; khi tích hợp, điều chỉnh theo vị trí file thật. Provider trả token từ bootstrap `/api/v1/session` hiện có của app, không trả token tài khoản. Client không tự khởi tạo bootstrap hoặc lưu token; app chính chưa được sửa trong PR của issue #16.

## 3. Hành vi HTTP client

| Hàm | Request | Thành công |
| --- | --- | --- |
| register | POST `/api/v1/auth/register`, JSON RegisterInput | AuthSession |
| login | POST `/api/v1/auth/login`, JSON LoginInput | AuthSession |
| me | GET `/api/v1/auth/me`, không body/CSRF header | AuthMe |
| logout | POST `/api/v1/auth/logout`, không body | `{logged_out: true}` |

- Tất cả request có `credentials: 'same-origin'`, `Accept: application/json`, `cache: 'no-store'`, `redirect: 'error'`. POST có `Content-Type: application/json` và token CSRF mới đọc tại mỗi lần gọi.
- Không trim/biến đổi mật khẩu, không log, không đọc/ghi localStorage và không giữ token trong client. Cookie HttpOnly do trình duyệt/server quản lý.
- Không tự thêm Bearer header hoặc dùng account access_token làm CSRF. Token trong response chỉ được trả về theo hợp đồng.
- Không retry tự động, kể cả 401. Caller quyết định hiển thị lỗi, đăng nhập lại hoặc khởi tạo lại bootstrap khi phù hợp.
- Response thành công được kiểm tra cấu trúc công khai. Các trường user ngoài hợp đồng (kể cả password_hash) không được sao chép vào kết quả.

Lỗi đều là AuthClientError (kế thừa Error), có `code`, `detail`, `status`; `message` bằng `detail`:

| Trường hợp | code | status |
| --- | --- | --- |
| Lỗi HTTP đúng hợp đồng | Giữ code/detail do server trả | HTTP status |
| Lỗi HTTP thiếu code/detail chuẩn | Fallback theo status hoặc HTTP_ERROR, mô tả chung | HTTP status |
| Mất kết nối/request bị từ chối | NETWORK_ERROR | 0 |
| JSON/schema thành công không hợp lệ | INVALID_RESPONSE | HTTP status |
| Provider CSRF ném lỗi | CSRF_UNAVAILABLE | 0 |
| Provider CSRF trả token rỗng | CSRF_REQUIRED | 0 |

Lỗi CSRF phía client xảy ra trước khi gửi credentials. Lỗi mạng không đính kèm request/cause gốc. Payload lỗi không đúng hợp đồng không bị stringify rồi đưa nguyên vào thông báo.

## 4. Chạy kiểm thử độc lập bằng Node 22

Từ thư mục gốc repo, cài dependencies đã khóa, không thêm package hoặc sửa lockfile:

```bash
npm ci --prefix apps/web --no-audit --no-fund
```

Biên dịch riêng đúng ba file client/test bằng TypeScript có sẵn, tạo output tạm ESM rồi chạy node:test:

```bash
node apps/web/node_modules/typescript/bin/tsc apps/web/src/auth/client/types.ts apps/web/src/auth/client/http.ts apps/web/src/auth/client/http.test.ts --target ES2022 --module ES2022 --moduleResolution Bundler --lib ES2022,DOM --strict --skipLibCheck --outDir .tmp/auth-client-tests
node -e "require('node:fs').writeFileSync('.tmp/auth-client-tests/package.json', JSON.stringify({type:'module'}))"
node --test .tmp/auth-client-tests/http.test.js
```

Chỉ chạy bước kế tiếp nếu bước trước thành công. Các lệnh dùng được trong PowerShell và shell Linux. `.tmp/` là output cục bộ, không đưa vào PR. Test chỉ dùng fetch/Response giả lập; không cần gọi backend, mở trình duyệt, cookie thật hoặc tài khoản thật.

Test tải các module node:test/node:assert bằng tên module động, để TypeScript của ứng dụng không cần thêm @types/node hay thay đổi tsconfig chung. Mã test không được import vào entrypoint ứng dụng.

Kiểm tra toàn frontend theo workflow hiện hành:

```bash
npm run build --prefix apps/web
git diff --check
```

CI hiện tại typecheck/build frontend và kiểm tra backend trên Ubuntu/Windows; chưa có bước tự chạy riêng node:test của client. Ghi kết quả chạy bộ test này trong PR; không tuyên bố CI đã chạy test client. Đề xuất thêm test vào CI ở đầu việc riêng nếu nhóm thống nhất.

## 5. Review và bàn giao

| PR của | Reviewer kỹ thuật dự kiến |
| --- | --- |
| #3 / #4 / #6 / #8 | Thế Dũng |
| #5 và client #16 của Thế Dũng | Văn Phong |
| RFC #7 | Trung Kiên |

Đây là phân công review kỹ thuật, không cấp quyền merge. Tuân thủ quy tắc main, CODEOWNERS và các check hiện hành; tác giả không tự approval. Có thể kiểm tra sớm khi người làm chủ động mở PR; không yêu cầu review hoặc tích hợp là điều kiện bắt đầu nhánh T2.

- [ ] Link PR cập nhật trong issue và hai sheet, trạng thái Chờ duyệt sau khi bàn giao.
- [ ] Phạm vi file khớp issue; không có thay đổi entrypoint, backend hoặc dependency chung.
- [ ] Client compile, node:test và frontend build đạt; ghi đúng Node/TypeScript đã dùng.
- [ ] Kiểm tra HTTP input/output, lỗi, cookies/CSRF và 401 không retry.
- [ ] Người khác review phần của tác giả; có kết quả CI, xử lý conversation trước merge.
- [ ] Ghép UI/backend thật và kiểm thử trình duyệt được lên lịch sau T2; không coi unit test giả lập là đã nghiệm thu E2E.
