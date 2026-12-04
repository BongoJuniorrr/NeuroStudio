/** Public Auth API contract shared with the UI; never includes password_hash. */
export type AuthUser = {
  id: string;
  username: string;
  email: string;
  display_name: string;
  created_at: number;
};

export type AuthSession = {
  user: AuthUser;
  access_token: string;
  token_type: 'bearer';
  expires_at: number;
};

export type AuthMe = {user: AuthUser; expires_at: number};
export type RegisterInput = {
  username: string;
  email: string;
  password: string;
  display_name?: string;
};
export type LoginInput = {identifier: string; password: string};

export interface AuthClient {
  register(input: RegisterInput): Promise<AuthSession>;
  login(input: LoginInput): Promise<AuthSession>;
  me(): Promise<AuthMe>;
  logout(): Promise<{logged_out: true}>;
}

export type AuthClientOptions = {
  fetchImpl: typeof fetch;
  /** Current local bootstrap CSRF token, not an account access_token. */
  getCsrfToken: () => string;
  /** Root-relative API path, default /api/v1. External URLs are rejected. */
  baseUrl?: string;
};
