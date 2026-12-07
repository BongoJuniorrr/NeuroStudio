import React, { useState } from 'react';
import './auth.css';
import { AuthMode, AuthPanelProps } from './contracts';
import { AUTH_COPY } from './copy';
import { LoginForm } from './LoginForm';
import { RegisterForm } from './RegisterForm';

export const AuthPanel: React.FC<AuthPanelProps> = ({
  initialMode = 'login',
  client,
  onSuccess,
  onModeChange,
}) => {
  const [mode, setMode] = useState<AuthMode>(initialMode);

  function selectMode(nextMode: AuthMode) {
    setMode(nextMode);
    onModeChange?.(nextMode);
  }

  return (
    <section className="auth-panel" aria-label="Authentication">
      <div className="auth-tabs" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={mode === 'login'}
          className={`auth-tab ${mode === 'login' ? 'auth-tab--active' : ''}`}
          onClick={() => selectMode('login')}
        >
          {AUTH_COPY.tabs.login}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={mode === 'register'}
          className={`auth-tab ${mode === 'register' ? 'auth-tab--active' : ''}`}
          onClick={() => selectMode('register')}
        >
          {AUTH_COPY.tabs.register}
        </button>
      </div>

      {mode === 'login' ? (
        <LoginForm client={client} onSuccess={onSuccess} />
      ) : (
        <RegisterForm client={client} onSuccess={onSuccess} />
      )}
    </section>
  );
};