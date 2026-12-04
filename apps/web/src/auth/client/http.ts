import type {AuthClient, AuthClientOptions, AuthMe, AuthSession, AuthUser} from './types.js';

export class AuthClientError extends Error {
  readonly code: string;
  readonly detail: string;
  /** HTTP status, or 0 when no response was received. */
  readonly status: number;

  constructor(code: string, detail: string, status: number) {
    super(detail);
    this.name = 'AuthClientError';
    this.code = code;
    this.detail = detail;
    this.status = status;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function readUser(value: unknown): AuthUser | undefined {
  if (!isRecord(value) || typeof value.id !== 'string' ||
      typeof value.username !== 'string' || typeof value.email !== 'string' ||
      typeof value.display_name !== 'string' || !isNumber(value.created_at)) return;
  return {
    id: value.id, username: value.username, email: value.email,
    display_name: value.display_name, created_at: value.created_at,
  };
}

function readMe(value: unknown): AuthMe | undefined {
  if (!isRecord(value) || !isNumber(value.expires_at)) return;
  const user = readUser(value.user);
  if (user) return {user, expires_at: value.expires_at};
}

function readSession(value: unknown): AuthSession | undefined {
  if (!isRecord(value) || typeof value.access_token !== 'string' ||
      !value.access_token || value.token_type !== 'bearer') return;
  const session = readMe(value);
  if (session) return {...session, access_token: value.access_token, token_type: 'bearer'};
}

function readLogout(value: unknown): {logged_out: true} | undefined {
  if (isRecord(value) && value.logged_out === true) return {logged_out: true};
}

function httpError(status: number, value: unknown): AuthClientError {
  const fallbackCodes: Record<number, string> = {
    400: 'VALIDATION_ERROR', 422: 'VALIDATION_ERROR', 401: 'AUTH_REQUIRED',
    403: 'FORBIDDEN', 409: 'USER_ALREADY_EXISTS',
  };
  const code = isRecord(value) && typeof value.code === 'string' && value.code
    ? value.code : fallbackCodes[status] ?? 'HTTP_ERROR';
  const detail = isRecord(value) && typeof value.detail === 'string' && value.detail
    ? value.detail : 'The authentication request failed.';
  return new AuthClientError(code, detail, status);
}

/** Cookie-based client. No token persistence, bootstrap requests or automatic retries. */
export function createAuthClient({fetchImpl, getCsrfToken, baseUrl = '/api/v1'}: AuthClientOptions): AuthClient {
  // Keep the bootstrap CSRF header on this origin, including when a base is configured.
  if (!/^\/(?!\/)[^\s?#\\]*$/.test(baseUrl)) {
    throw new TypeError('Auth baseUrl must be a root-relative path without a query or fragment.');
  }
  const base = baseUrl.replace(/\/+$/, '');

  async function request<T>(
    path: string, method: 'GET' | 'POST', read: (value: unknown) => T | undefined,
    body?: unknown,
  ): Promise<T> {
    const headers: Record<string, string> = {Accept: 'application/json'};
    if (method === 'POST') {
      let csrf: string;
      try {
        csrf = getCsrfToken();
      } catch {
        throw new AuthClientError('CSRF_UNAVAILABLE', 'The local session is not ready.', 0);
      }
      if (typeof csrf !== 'string' || !csrf.trim()) {
        throw new AuthClientError('CSRF_REQUIRED', 'A local session CSRF token is required.', 0);
      }
      headers['X-NeuroStudio'] = csrf;
      headers['Content-Type'] = 'application/json';
    }

    let response: Response;
    try {
      response = await fetchImpl(`${base}/auth/${path}`, {
        method, headers, credentials: 'same-origin', cache: 'no-store', redirect: 'error',
        ...(body === undefined ? {} : {body: JSON.stringify(body)}),
      });
    } catch {
      // Do not retain a fetch error/cause that could contain credentials or request data.
      throw new AuthClientError('NETWORK_ERROR', 'Unable to connect to the authentication service.', 0);
    }

    let value: unknown;
    try {
      value = await response.json();
    } catch {
      if (!response.ok) throw httpError(response.status, undefined);
      throw new AuthClientError('INVALID_RESPONSE', 'The authentication service returned an invalid response.', response.status);
    }
    if (!response.ok) throw httpError(response.status, value);
    const result = read(value);
    if (result === undefined) {
      throw new AuthClientError('INVALID_RESPONSE', 'The authentication service returned an invalid response.', response.status);
    }
    return result;
  }

  return {
    register: input => request('register', 'POST', readSession, input),
    login: input => request('login', 'POST', readSession, input),
    me: () => request('me', 'GET', readMe),
    logout: () => request('logout', 'POST', readLogout),
  };
}
