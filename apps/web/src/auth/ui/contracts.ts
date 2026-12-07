export type AuthMode = 'login' | 'register';

export interface LoginPayload {
  identifier: string;
  password: string;
  rememberMe?: boolean;
}

export interface RegisterPayload {
  email: string;
  username: string;
  password: string;
  confirmPassword: string;
}

export interface AuthUser {
  id: string;
  email: string;
  username: string;
}

export interface AuthSession {
  user: AuthUser;
  accessToken?: string;
}

export interface AuthUiError {
  code?: string;
  message: string;
  field?: 'identifier' | 'email' | 'username' | 'password' | 'confirmPassword' | 'form';
}

export interface AuthClientAdapter {
  login(payload: LoginPayload): Promise<AuthSession>;
  register(payload: RegisterPayload): Promise<AuthSession>;
}

export interface AuthPanelProps {
  initialMode?: AuthMode;
  client: AuthClientAdapter;
  onSuccess?: (session: AuthSession) => void;
  onModeChange?: (mode: AuthMode) => void;
}