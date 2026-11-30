import { useState } from 'react'
import { TimestampChip, ConfidenceMeter } from './Misc'
import * as I from './Icons'

function fmt(s) {
  const m = Math.floor(s / 60), x = Math.floor(s % 60)
  return `${m}:${x.toString().padStart(2, '0')}`
}

export function MomentCard({ rank, videoId, start, end, duration, confidence, caption, selected, onClick }) {
  const [hover, setHover] = useState(false)
  const pct = Math.round(confidence * 100)
  const tone = confidence >= 0.7 ? 'var(--match-high)' : confidence >= 0.4 ? 'var(--match-mid)' : 'var(--match-low)'

  return (
    <button
      onClick={onClick}
      onMouseEnter={() => setHover(true)}
      onMouseLeave={() => setHover(false)}
      style={{
        display: 'flex', flexDirection: 'column', gap: 10, width: '100%', textAlign: 'left',
        background: selected ? 'var(--surface-card-hover)' : hover ? 'var(--surface-card-hover)' : 'var(--surface-card)',
        border: `1px solid ${selected ? 'var(--coral-500)' : hover ? 'var(--border-strong)' : 'var(--border-default)'}`,
        borderRadius: 'var(--radius-lg)', padding: '12px 14px', cursor: 'pointer',
        transition: 'background var(--dur-fast), border-color var(--dur-fast)',
        boxShadow: selected ? '0 0 0 1px rgba(255,81,65,.25)' : hover ? 'var(--shadow-sm)' : 'none',
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        <span style={{
          fontFamily: 'var(--font-mono)', fontSize: 11, fontWeight: 600,
          color: selected ? 'var(--coral-on-light)' : 'var(--text-muted)',
          width: 22, flex: 'none',
        }}>#{rank}</span>
        <div style={{ flex: 1, minWidth: 0 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, justifyContent: 'space-between' }}>
            <span style={{
              fontFamily: 'var(--font-mono)', fontSize: 13, fontWeight: 500,
              color: 'var(--text-strong)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
            }}>{videoId}</span>
            <span style={{
              fontFamily: 'var(--font-mono)', fontSize: 11.5, fontWeight: 600,
              color: tone, flex: 'none',
            }}>{pct}%</span>
          </div>
          <TimestampChip start={start} end={end} size="sm" style={{ marginTop: 4 }} />
        </div>
        {selected && (
          <span style={{ flex: 'none', color: 'var(--coral-500)' }}><I.Play size={14} /></span>
        )}
      </div>

      <div style={{ height: 3, borderRadius: 999, background: 'var(--fill-subtle)', overflow: 'hidden' }}>
        <div style={{ width: `${pct}%`, height: '100%', borderRadius: 999, background: tone }} />
      </div>

      {caption && (
        <p style={{
          fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.5, margin: 0,
          display: '-webkit-box', WebkitLineClamp: 2, WebkitBoxOrient: 'vertical', overflow: 'hidden',
        }}>{caption}</p>
      )}
    </button>
  )
}
