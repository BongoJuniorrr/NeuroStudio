import React, { useState } from 'react';
import { AuthClientAdapter, AuthSession, AuthUiError } from './contracts';
import { AUTH_COPY } from './copy';

export interface RegisterFormProps {
  client: AuthClientAdapter;
  onSuccess?: (session: AuthSession) => void;
}

const USERNAME_PATTERN = /^[a-zA-Z0-9_-]{3,24}$/;

export const RegisterForm: React.FC<RegisterFormProps> = ({ client, onSuccess }) => {
  const [email, setEmail] = useState('');
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<AuthUiError | null>(null);

  async function handleSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError(null);

    const trimmedEmail = email.trim();
    const trimmedUsername = username.trim();

    if (!trimmedEmail) {
      setError({ field: 'email', message: AUTH_COPY.register.requiredEmail });
      return;
    }
    if (!trimmedEmail.includes('@')) {
      setError({ field: 'email', message: AUTH_COPY.register.invalidEmail });
      return;
    }
    if (!trimmedUsername) {
      setError({ field: 'username', message: AUTH_COPY.register.requiredUsername });
      return;
    }
    if (!USERNAME_PATTERN.test(trimmedUsername)) {
      setError({ field: 'username', message: AUTH_COPY.register.invalidUsername });
      return;
    }
    if (!password) {
      setError({ field: 'password', message: AUTH_COPY.register.requiredPassword });
      return;
    }
    if (password.length < 8) {
      setError({ field: 'password', message: AUTH_COPY.register.shortPassword });
      return;
    }
    if (password !== confirmPassword) {
      setError({ field: 'confirmPassword', message: AUTH_COPY.register.mismatchPassword });
      return;
    }

    setSubmitting(true);
    try {
      const session = await client.register({
        email: trimmedEmail,
        username: trimmedUsername,
        password,
        confirmPassword,
      });
      onSuccess?.(session);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Unable to create account.';
      setError({ field: 'form', message });
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <form className="auth-form" onSubmit={handleSubmit} noValidate>
      <div className="auth-header">
        <h2 className="auth-title">{AUTH_COPY.register.title}</h2>
        <p className="auth-subtitle">{AUTH_COPY.register.subtitle}</p>
      </div>

      {error?.field === 'form' && (
        <div className="auth-banner-error" role="alert">
          {error.message}
        </div>
      )}

      <div className="auth-field">
        <label className="auth-label" htmlFor="auth-register-email">
          {AUTH_COPY.register.emailLabel}
        </label>
        <input
          id="auth-register-email"
          className="auth-input"
          type="email"
          autoComplete="email"
          placeholder={AUTH_COPY.register.emailPlaceholder}
          value={email}
          onChange={(e) => setEmail(e.target.value)}
          disabled={submitting}
        />
        {error?.field === 'email' && (
          <span className="auth-field-error">{error.message}</span>
        )}
      </div>

      <div className="auth-field">
        <label className="auth-label" htmlFor="auth-register-username">
          {AUTH_COPY.register.usernameLabel}
        </label>
        <input
          id="auth-register-username"
          className="auth-input"
          type="text"
          autoComplete="username"
          placeholder={AUTH_COPY.register.usernamePlaceholder}
          value={username}
          onChange={(e) => setUsername(e.target.value)}
          disabled={submitting}
        />
        {error?.field === 'username' && (
          <span className="auth-field-error">{error.message}</span>
        )}
      </div>

      <div className="auth-field">
        <label className="auth-label" htmlFor="auth-register-password">
          {AUTH_COPY.register.passwordLabel}
        </label>
        <input
          id="auth-register-password"
          className="auth-input"
          type="password"
          autoComplete="new-password"
          placeholder={AUTH_COPY.register.passwordPlaceholder}
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          disabled={submitting}
        />
        {error?.field === 'password' && (
          <span className="auth-field-error">{error.message}</span>
        )}
      </div>

      <div className="auth-field">
        <label className="auth-label" htmlFor="auth-register-confirm">
          {AUTH_COPY.register.confirmPasswordLabel}
        </label>
        <input
          id="auth-register-confirm"
          className="auth-input"
          type="password"
          autoComplete="new-password"
          placeholder={AUTH_COPY.register.confirmPasswordPlaceholder}
          value={confirmPassword}
          onChange={(e) => setConfirmPassword(e.target.value)}
          disabled={submitting}
        />
        {error?.field === 'confirmPassword' && (
          <span className="auth-field-error">{error.message}</span>
        )}
      </div>

      <button className="auth-submit" type="submit" disabled={submitting}>
        {submitting ? AUTH_COPY.register.submittingLabel : AUTH_COPY.register.submitLabel}
      </button>
    </form>
  );
};