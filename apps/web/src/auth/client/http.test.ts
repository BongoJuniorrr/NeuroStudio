import {AuthClientError, createAuthClient} from './http.js';
import type {AuthSession, AuthUser} from './types.js';

// Computed imports keep the browser project independent of @types/node.
// Node 22 supplies these test-only modules when the compiled file is executed.
const testModule: string = 'node:test';
const assertModule: string = 'node:assert/strict';
const {test} = await import(testModule) as {
  test(name: string, callback: () => void | Promise<void>): void;
};
const {default: assert} = await import(assertModule) as {
  default: {
    equal(actual: unknown, expected: unknown): void;
    deepEqual(actual: unknown, expected: unknown): void;
    throws(callback: () => unknown, expected: typeof TypeError): void;
    rejects(callback: () => Promise<unknown>, check: (error: unknown) => boolean): Promise<void>;
  };
};

const user: AuthUser = {
  id: 'user-test', username: 'demo', email: 'demo@example.test',
  display_name: 'Demo', created_at: 100,
};
const session: AuthSession = {
  user, access_token: 'fake-account-token', token_type: 'bearer', expires_at: 200,
};
const credentials = {identifier: 'demo@example.test', password: 'test-only-password'};
type Call = {input: RequestInfo | URL; init?: RequestInit};

function setup(response: () => Response = () => Response.json(session)) {
  const calls: Call[] = [];
  let csrfReads = 0;
  const fetchImpl: typeof fetch = async (input, init) => {
    calls.push({input, init});
    return response();
  };
  const client = createAuthClient({
    fetchImpl,
    getCsrfToken: () => {csrfReads++; return `local-csrf-${csrfReads}`;},
  });
  return {client, calls, fetchImpl, csrfReads: () => csrfReads};
}

function errorIs(code: string, status: number, detail?: string) {
  return (error: unknown): boolean => {
    if (!(error instanceof AuthClientError)) return false;
    assert.equal(error.name, 'AuthClientError');
    assert.equal(error.code, code);
    assert.equal(error.status, status);
    assert.equal(error.message, error.detail);
    if (detail !== undefined) assert.equal(error.detail, detail);
    return true;
  };
}

test('register sends the exact input and local CSRF, with same-origin cookies', async () => {
  const {client, calls} = setup(() => Response.json(session, {status: 201}));
  const input = {username: 'demo', email: user.email, password: '  keep-spaces  ', display_name: 'Tên thử'};
  assert.deepEqual(await client.register(input), session);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].input, '/api/v1/auth/register');
  assert.deepEqual(calls[0].init, {
    method: 'POST', headers: {
      Accept: 'application/json', 'X-NeuroStudio': 'local-csrf-1', 'Content-Type': 'application/json',
    }, credentials: 'same-origin', cache: 'no-store', redirect: 'error', body: JSON.stringify(input),
  });
});

test('login preserves identifier/password and does not use the account token as CSRF', async () => {
  const {client, calls} = setup();
  await client.login(credentials);
  await client.login({...credentials, identifier: user.username});
  assert.equal(calls[0].input, '/api/v1/auth/login');
  assert.equal(calls[0].init?.body, JSON.stringify(credentials));
  assert.equal(new Headers(calls[1].init?.headers).get('X-NeuroStudio'), 'local-csrf-2');
  assert.equal(new Headers(calls[1].init?.headers).has('Authorization'), false);
});

test('me uses GET with cookies, without reading CSRF or sending a body', async () => {
  const {client, calls, csrfReads} = setup(() => Response.json({user, expires_at: 200}));
  assert.deepEqual(await client.me(), {user, expires_at: 200});
  assert.equal(csrfReads(), 0);
  assert.equal(calls[0].input, '/api/v1/auth/me');
  assert.equal(calls[0].init?.method, 'GET');
  assert.equal(calls[0].init?.body, undefined);
  assert.equal(calls[0].init?.credentials, 'same-origin');
  assert.deepEqual(calls[0].init?.headers, {Accept: 'application/json'});
});

test('logout sends one POST without a synthetic body', async () => {
  const {client, calls} = setup(() => Response.json({logged_out: true}));
  assert.deepEqual(await client.logout(), {logged_out: true});
  assert.equal(calls.length, 1);
  assert.equal(calls[0].input, '/api/v1/auth/logout');
  assert.equal(calls[0].init?.method, 'POST');
  assert.equal(calls[0].init?.body, undefined);
  assert.equal(new Headers(calls[0].init?.headers).get('X-NeuroStudio'), 'local-csrf-1');
});

test('a root-relative custom base normalizes trailing slashes', async () => {
  const {fetchImpl, calls} = setup();
  const client = createAuthClient({fetchImpl, getCsrfToken: () => 'local', baseUrl: '/preview/api///'});
  await client.login(credentials);
  assert.equal(calls[0].input, '/preview/api/auth/login');
});

test('a root base is supported', async () => {
  const {fetchImpl, calls} = setup();
  await createAuthClient({fetchImpl, getCsrfToken: () => 'local', baseUrl: '/'}).login(credentials);
  assert.equal(calls[0].input, '/auth/login');
});

test('external or ambiguous bases are rejected before any request', () => {
  const {fetchImpl, calls} = setup();
  for (const baseUrl of ['https://example.test/api', '//example.test', 'api/v1', '/api?x=1', '/api#x', '/a\\b', '/api v1']) {
    assert.throws(() => createAuthClient({fetchImpl, getCsrfToken: () => 'local', baseUrl}), TypeError);
  }
  assert.equal(calls.length, 0);
});

for (const [status, code] of [
  [422, 'VALIDATION_ERROR'], [409, 'USER_ALREADY_EXISTS'], [401, 'INVALID_CREDENTIALS'],
  [401, 'TOKEN_EXPIRED'], [401, 'TOKEN_INVALID'], [401, 'AUTH_REQUIRED'], [403, 'CSRF_REJECTED'],
] as const) {
  test(`HTTP ${status} ${code} is preserved with no bootstrap request or retry`, async () => {
    const {client, calls} = setup(() => Response.json({code, detail: 'Server explanation.'}, {status}));
    await assert.rejects(() => client.login(credentials), errorIs(code, status, 'Server explanation.'));
    assert.equal(calls.length, 1);
    assert.equal(calls[0].input, '/api/v1/auth/login');
  });
}

test('an error response without the contract uses safe status-based fallbacks', async () => {
  const {client} = setup(() => Response.json({detail: [{input: 'must-not-be-echoed'}]}, {status: 422}));
  await assert.rejects(() => client.login(credentials), errorIs('VALIDATION_ERROR', 422, 'The authentication request failed.'));
});

test('a non-JSON server error keeps its HTTP status', async () => {
  const {client} = setup(() => new Response('<h1>Failure</h1>', {status: 503}));
  await assert.rejects(() => client.me(), errorIs('HTTP_ERROR', 503, 'The authentication request failed.'));
});

test('network errors are normalized without retaining the request or original cause', async () => {
  let calls = 0;
  const client = createAuthClient({
    fetchImpl: async () => {calls++; throw new Error('private-request-data');},
    getCsrfToken: () => 'local',
  });
  await assert.rejects(() => client.login(credentials), error => {
    if (!errorIs('NETWORK_ERROR', 0)(error)) return false;
    assert.equal(String(error).includes('private-request-data'), false);
    assert.equal('cause' in (error as Error), false);
    return true;
  });
  assert.equal(calls, 1);
});

test('malformed JSON on a successful response is INVALID_RESPONSE', async () => {
  const {client} = setup(() => new Response('{invalid', {status: 200}));
  await assert.rejects(() => client.me(), errorIs('INVALID_RESPONSE', 200));
});

test('invalid successful session payloads are rejected instead of cast to AuthSession', async () => {
  const payloads: unknown[] = [
    null, [], {}, {...session, user: null}, {...session, user: {...user, created_at: '100'}},
    {...session, access_token: ''}, {...session, token_type: 'other'}, {...session, expires_at: null},
  ];
  for (const payload of payloads) {
    const {client} = setup(() => Response.json(payload));
    await assert.rejects(() => client.login(credentials), errorIs('INVALID_RESPONSE', 200));
  }
});

test('me validates the public user and expiry', async () => {
  for (const payload of [{user}, {user: {...user, email: 1}, expires_at: 200}]) {
    const {client} = setup(() => Response.json(payload));
    await assert.rejects(() => client.me(), errorIs('INVALID_RESPONSE', 200));
  }
});

test('logout requires logged_out true', async () => {
  for (const payload of [{logged_out: false}, {logged_out: 'true'}, {}]) {
    const {client} = setup(() => Response.json(payload));
    await assert.rejects(() => client.logout(), errorIs('INVALID_RESPONSE', 200));
  }
});

test('unexpected private user fields are not exposed in returned sessions', async () => {
  const {client} = setup(() => Response.json({...session, user: {...user, password_hash: 'fake-private-hash'}}));
  assert.deepEqual(await client.login(credentials), session);
});

test('missing CSRF fails before sending credentials', async () => {
  const {fetchImpl, calls} = setup();
  const client = createAuthClient({fetchImpl, getCsrfToken: () => '   '});
  await assert.rejects(() => client.login(credentials), errorIs('CSRF_REQUIRED', 0));
  assert.equal(calls.length, 0);
});

test('a failed bootstrap token provider is sanitized and does not make a request', async () => {
  const {fetchImpl, calls} = setup();
  const client = createAuthClient({fetchImpl, getCsrfToken: () => {throw new Error('private-bootstrap-data');}});
  await assert.rejects(() => client.logout(), errorIs('CSRF_UNAVAILABLE', 0, 'The local session is not ready.'));
  assert.equal(calls.length, 0);
});
