import { useState } from 'react'
import { supabase } from '../lib/supabase'
import { Button } from '../ds/Button'

const INPUT_STYLE = {
  width: '100%',
  padding: '10px 13px',
  borderRadius: 'var(--radius-md)',
  border: '1px solid var(--border-strong)',
  background: 'var(--surface-inset)',
  color: 'var(--text-strong)',
  fontFamily: 'var(--font-ui)',
  fontSize: 14,
  outline: 'none',
  boxSizing: 'border-box',
  transition: 'border-color var(--dur-fast)',
}

export default function AuthView() {
  const [mode, setMode] = useState('signin')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(false)
  const [signedUp, setSignedUp] = useState(false)

  const handleSubmit = async (e) => {
    e.preventDefault()
    setError(null)
    setLoading(true)
    try {
      if (mode === 'signin') {
        const { error } = await supabase.auth.signInWithPassword({ email, password })
        if (error) throw error
      } else {
        const { error } = await supabase.auth.signUp({ email, password })
        if (error) throw error
        setSignedUp(true)
      }
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div style={{
      minHeight: '100vh',
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'center',
      background: 'var(--bg-app)',
    }}>
      <div style={{ width: 360, display: 'flex', flexDirection: 'column', gap: 24 }}>

        {/* Logo */}
        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 10 }}>
          <img src="/logomark.svg" width={40} height={40} alt="" />
          <div style={{ textAlign: 'center' }}>
            <div style={{ fontFamily: 'var(--font-display)', fontWeight: 700, fontSize: 22, letterSpacing: 'var(--tracking-tight)', color: 'var(--text-strong)' }}>VCMR</div>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10, letterSpacing: '0.15em', color: 'var(--text-muted)', marginTop: 3 }}>VIDEO MOMENT RETRIEVAL</div>
          </div>
        </div>

        {/* Card */}
        <div style={{
          background: 'var(--bg-raised)',
          border: '1px solid var(--border-subtle)',
          borderRadius: 'var(--radius-xl)',
          padding: '28px 28px 24px',
          display: 'flex',
          flexDirection: 'column',
          gap: 18,
        }}>
          <div style={{ fontFamily: 'var(--font-display)', fontWeight: 600, fontSize: 16, color: 'var(--text-strong)' }}>
            {mode === 'signin' ? 'Sign in to your account' : 'Create an account'}
          </div>

          {signedUp ? (
            <div style={{ fontFamily: 'var(--font-ui)', fontSize: 14, color: 'var(--text-secondary)', lineHeight: 1.6 }}>
              Check your email to confirm your account, then{' '}
              <button onClick={() => { setSignedUp(false); setMode('signin') }} style={{ background: 'none', border: 'none', color: 'var(--coral-on-light)', cursor: 'pointer', fontFamily: 'inherit', fontSize: 'inherit', padding: 0 }}>
                sign in
              </button>.
            </div>
          ) : (
            <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <input
                type="email"
                placeholder="Email address"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                required
                autoComplete="email"
                style={INPUT_STYLE}
              />
              <input
                type="password"
                placeholder="Password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                required
                autoComplete={mode === 'signin' ? 'current-password' : 'new-password'}
                style={INPUT_STYLE}
              />
              {error && (
                <div style={{ fontFamily: 'var(--font-mono)', fontSize: 12, color: 'var(--danger, #e05252)', padding: '8px 10px', background: 'rgba(224,82,82,0.08)', borderRadius: 'var(--radius-sm)', border: '1px solid rgba(224,82,82,0.2)' }}>
                  {error}
                </div>
              )}
              <Button type="submit" variant="primary" fullWidth disabled={loading}>
                {loading ? 'Please wait…' : mode === 'signin' ? 'Sign in' : 'Create account'}
              </Button>
            </form>
          )}
        </div>

        {/* Toggle */}
        {!signedUp && (
          <div style={{ textAlign: 'center', fontFamily: 'var(--font-ui)', fontSize: 13, color: 'var(--text-muted)' }}>
            {mode === 'signin' ? "Don't have an account? " : 'Already have an account? '}
            <button
              onClick={() => { setMode(mode === 'signin' ? 'signup' : 'signin'); setError(null) }}
              style={{ background: 'none', border: 'none', color: 'var(--coral-on-light)', cursor: 'pointer', fontFamily: 'inherit', fontSize: 'inherit', fontWeight: 500, padding: 0 }}
            >
              {mode === 'signin' ? 'Sign up' : 'Sign in'}
            </button>
          </div>
        )}
      </div>
    </div>
  )
}
