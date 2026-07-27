import { useMemo, useState } from 'react'
import type { ReactNode } from 'react'
import { stockApi } from '../api/stockApi'
import { AuthContext, type AuthContextValue } from './auth-context'

export function AuthProvider({ children }: { children: ReactNode }) {
  const [token, setToken] = useState(() => localStorage.getItem('token'))
  const [email, setEmail] = useState(() => localStorage.getItem('email'))

  const storeSession = (nextToken: string, nextEmail: string) => {
    localStorage.setItem('token', nextToken)
    localStorage.setItem('email', nextEmail)
    setToken(nextToken)
    setEmail(nextEmail)
  }

  const value = useMemo<AuthContextValue>(
    () => ({
      email,
      token,
      isAuthenticated: Boolean(token),
      login: async (userEmail, password) => {
        const session = await stockApi.login(userEmail, password)
        storeSession(session.token, session.email)
      },
      register: async (userEmail, password) => {
        const session = await stockApi.register(userEmail, password)
        storeSession(session.token, session.email)
      },
      logout: () => {
        localStorage.removeItem('token')
        localStorage.removeItem('email')
        setToken(null)
        setEmail(null)
      },
    }),
    [email, token],
  )

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}
