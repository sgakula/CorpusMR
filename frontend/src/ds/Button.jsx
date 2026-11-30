import { useState } from 'react'

const BASE = {
  display: 'inline-flex', alignItems: 'center', justifyContent: 'center',
  gap: 7, border: 'none', borderRadius: 'var(--radius-md)', fontFamily: 'var(--font-ui)',
  fontWeight: 500, cursor: 'pointer', transition: 'background var(--dur-fast) var(--ease-out), opacity var(--dur-fast)',
  whiteSpace: 'nowrap',
}

const SIZES = {
  sm: { fontSize: 13, padding: '6px 12px', height: 30 },
  md: { fontSize: 14, padding: '8px 16px', height: 36 },
  lg: { fontSize: 15, padding: '10px 20px', height: 42 },
}

const VARIANTS = {
  primary: {
    base: { background: 'var(--accent)', color: 'var(--text-on-accent)' },
    hover: { background: 'var(--coral-400)' },
  },
  secondary: {
    base: { background: 'var(--surface-inset)', color: 'var(--text-strong)', border: '1px solid var(--border-default)' },
    hover: { background: 'var(--fill-subtle)' },
  },
  ghost: {
    base: { background: 'transparent', color: 'var(--text-secondary)' },
    hover: { background: 'var(--fill-subtle)' },
  },
  solid: {
    base: { background: 'var(--fill-subtle)', color: 'var(--text-secondary)', border: '1px solid var(--border-default)' },
    hover: { background: 'var(--border-default)' },
  },
}

export function Button({ variant = 'secondary', size = 'md', fullWidth, iconLeft, iconRight, children, style, ...rest }) {
  const [hover, setHover] = useState(false)
  const v = VARIANTS[variant] || VARIANTS.secondary
  const s = SIZES[size] || SIZES.md
  return (
    <button
      style={{ ...BASE, ...s, ...v.base, ...(hover ? v.hover : null), ...(fullWidth ? { width: '100%' } : null), ...style }}
      onMouseEnter={() => setHover(true)}
      onMouseLeave={() => setHover(false)}
      {...rest}
    >
      {iconLeft && <span style={{ display: 'inline-flex', flex: 'none' }}>{iconLeft}</span>}
      {children}
      {iconRight && <span style={{ display: 'inline-flex', flex: 'none' }}>{iconRight}</span>}
    </button>
  )
}

export function IconButton({ variant = 'ghost', size = 'md', label, children, style, ...rest }) {
  const [hover, setHover] = useState(false)
  const v = VARIANTS[variant] || VARIANTS.ghost
  const dim = size === 'sm' ? 28 : size === 'lg' ? 40 : 34
  return (
    <button
      title={label}
      aria-label={label}
      style={{
        ...BASE, width: dim, height: dim, padding: 0, borderRadius: 'var(--radius-md)',
        ...v.base, ...(hover ? v.hover : null), ...style,
      }}
      onMouseEnter={() => setHover(true)}
      onMouseLeave={() => setHover(false)}
      {...rest}
    >
      {children}
    </button>
  )
}
