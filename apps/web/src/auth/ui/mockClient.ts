import { AuthClientAdapter, AuthSession, LoginPayload, RegisterPayload } from './contracts';

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export function createMockAuthClient(): AuthClientAdapter {
  return {
    async login(payload: LoginPayload): Promise<AuthSession> {
      await delay(300);
      const id = payload.identifier.trim();
      return {
        accessToken: 'mock-access-token',
        user: {
          id: 'usr_mock_1',
          email: id.includes('@') ? id : `${id}@example.com`,
          username: id.includes('@') ? id.split('@')[0] : id,
        },
      };
    },

    async register(payload: RegisterPayload): Promise<AuthSession> {
      await delay(300);
      return {
        accessToken: 'mock-access-token',
        user: {
          id: 'usr_mock_2',
          email: payload.email.trim(),
          username: payload.username.trim(),
        },
      };
    },
  };
}