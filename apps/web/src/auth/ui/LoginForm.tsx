import React, { useState } from 'react';
import { AuthClientAdapter, AuthSession, AuthUiError } from './contracts';
import { AUTH_COPY } from './copy';

export interface LoginFormProps {
  client: AuthClientAdapter;
  onSuccess?: (session: AuthSession) => void;
}

export const LoginForm: React.FC<LoginFormProps> = ({ client, onSuccess }) => {
  const [identifier, setIdentifier] = useState('');
  const [password, setPassword] = useState('');
  const [rememberMe, setRememberMe] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<AuthUiError | null>(null);

  async function handleSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError(null);

    if (!identifier.trim()) {
      setError({ field: 'identifier', message: AUTH_COPY.login.requiredIdentifier });
      return;
    }
    if (!password) {
      setError({ field: 'password', message: AUTH_COPY.login.requiredPassword });
      return;
    }

    setSubmitting(true);
    try {
      const session = await client.login({
        identifier: identifier.trim(),
        password,
        rememberMe,
      });
      onSuccess?.(session);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Unable to sign in.';
      setError({ field: 'form', message });
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <form className="auth-form" onSubmit={handleSubmit} noValidate>
      <div className="auth-header">
        <h2 className="auth-title">{AUTH_COPY.login.title}</h2>
        <p className="auth-subtitle">{AUTH_COPY.login.subtitle}</p>
      </div>

      {error?.field === 'form' && (
        <div className="auth-banner-error" role="alert">
          {error.message}
        </div>
      )}

      <div className="auth-field">
        <label className="auth-label" htmlFor="auth-login-identifier">
          {AUTH_COPY.login.identifierLabel}
        </label>
        <input
          id="auth-login-identifier"
          className="auth-input"
          type="text"
          autoComplete="username"
          placeholder={AUTH_COPY.login.identifierPlaceholder}
          value={identifier}
          onChange={(e) => setIdentifier(e.target.value)}
          disabled={submitting}
        />
        {error?.field === 'identifier' && (
          <span className="auth-field-error">{error.message}</span>
        )}
      </div>

      <div className="auth-field">
        <label className="auth-label" htmlFor="auth-login-password">
          {AUTH_COPY.login.passwordLabel}
        </label>
        <input
          id="auth-login-password"
          className="auth-input"
          type="password"
          autoComplete="current-password"
          placeholder={AUTH_COPY.login.passwordPlaceholder}
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          disabled={submitting}
        />
        {error?.field === 'password' && (
          <span className="auth-field-error">{error.message}</span>
        )}
      </div>

      <label className="auth-checkbox-row">
        <input
          type="checkbox"
          checked={rememberMe}
          onChange={(e) => setRememberMe(e.target.checked)}
          disabled={submitting}
        />
        <span>{AUTH_COPY.login.rememberMeLabel}</span>
      </label>

      <button className="auth-submit" type="submit" disabled={submitting}>
        {submitting ? AUTH_COPY.login.submittingLabel : AUTH_COPY.login.submitLabel}
      </button>
    </form>
  );
};