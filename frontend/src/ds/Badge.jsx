const TONES = {
  accent:  { bg: 'var(--coral-tint)',      color: 'var(--coral-on-light)', border: 'rgba(255,81,65,.25)' },
  high:    { bg: 'var(--match-high-tint)', color: 'var(--match-high)',     border: 'rgba(24,147,90,.25)' },
  mid:     { bg: 'var(--match-mid-tint)',  color: 'var(--match-mid)',      border: 'rgba(185,116,0,.25)' },
  low:     { bg: 'var(--match-low-tint)',  color: 'var(--match-low)',      border: 'rgba(216,68,46,.20)' },
  neutral: { bg: 'var(--fill-subtle)',     color: 'var(--text-muted)',     border: 'var(--border-subtle)' },
  danger:  { bg: 'var(--danger-tint)',     color: 'var(--danger)',         border: 'rgba(210,53,59,.25)' },
}

export function Badge({ tone = 'neutral', dot, children, style, ...rest }) {
  const t = TONES[tone] || TONES.neutral
  return (
    <span style={{
      display: 'inline-flex', alignItems: 'center', gap: 5,
      fontFamily: 'var(--font-mono)', fontSize: 11, fontWeight: 500,
      padding: '3px 8px', borderRadius: 'var(--radius-pill)',
      background: t.bg, color: t.color, border: `1px solid ${t.border}`,
      whiteSpace: 'nowrap', ...style,
    }} {...rest}>
      {dot && <span style={{ width: 5, height: 5, borderRadius: '50%', background: 'currentColor', flex: 'none' }} />}
      {children}
    </span>
  )
}

export function Tag({ children, onClick, iconLeft, style, ...rest }) {
  return (
    <button
      onClick={onClick}
      style={{
        display: 'inline-flex', alignItems: 'center', gap: 5,
        fontFamily: 'var(--font-ui)', fontSize: 13, fontWeight: 500,
        padding: '5px 12px', borderRadius: 'var(--radius-pill)',
        background: 'var(--surface-card)', color: 'var(--text-secondary)',
        border: '1px solid var(--border-default)', cursor: 'pointer',
        transition: 'border-color var(--dur-fast), background var(--dur-fast)',
        ...style,
      }}
      onMouseEnter={(e) => { e.currentTarget.style.borderColor = 'var(--border-strong)'; e.currentTarget.style.background = 'var(--surface-card-hover)' }}
      onMouseLeave={(e) => { e.currentTarget.style.borderColor = 'var(--border-default)'; e.currentTarget.style.background = 'var(--surface-card)' }}
      {...rest}
    >
      {iconLeft && <span style={{ display: 'inline-flex' }}>{iconLeft}</span>}
      {children}
    </button>
  )
}
