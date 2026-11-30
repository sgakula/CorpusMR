import { useEffect, useRef, useState } from 'react'

function fmt(s) {
  const m = Math.floor(s / 60), x = Math.floor(s % 60)
  return `${m}:${x.toString().padStart(2, '0')}`
}

export function TimestampChip({ start, end, size = 'md', variant, showDuration }) {
  const dur = end - start
  return (
    <span style={{
      display: 'inline-flex', alignItems: 'center', gap: 5,
      fontFamily: 'var(--font-mono)', fontSize: size === 'sm' ? 11 : 13,
      color: variant === 'accent' ? 'var(--coral-on-light)' : 'var(--text-secondary)',
      background: variant === 'accent' ? 'var(--coral-tint)' : 'var(--surface-inset)',
      border: `1px solid ${variant === 'accent' ? 'rgba(255,81,65,.25)' : 'var(--border-subtle)'}`,
      padding: '2px 8px', borderRadius: 'var(--radius-2xl)',
    }}>
      {fmt(start)} – {fmt(end)}
      {showDuration && <span style={{ opacity: 0.6 }}>{dur}s</span>}
    </span>
  )
}

export function ConfidenceMeter({ value }) {
  const pct = Math.round(value * 100)
  const color = value >= 0.7 ? 'var(--match-high)' : value >= 0.4 ? 'var(--match-mid)' : 'var(--match-low)'
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 9 }}>
      <div style={{ flex: 1, height: 5, borderRadius: 999, background: 'var(--fill-subtle)', overflow: 'hidden' }}>
        <div style={{ width: `${pct}%`, height: '100%', borderRadius: 999, background: color, transition: 'width var(--dur-slow)' }} />
      </div>
      <span style={{ fontFamily: 'var(--font-mono)', fontSize: 13, fontWeight: 500, color: 'var(--text-strong)', flex: 'none', minWidth: 34 }}>{pct}%</span>
    </div>
  )
}

export function ScanBar({ style }) {
  return (
    <div style={{ position: 'relative', height: 3, borderRadius: 999, background: 'var(--fill-subtle)', overflow: 'hidden', ...style }}>
      <div style={{
        position: 'absolute', top: 0, height: '100%', width: '40%', borderRadius: 999,
        background: 'var(--coral-500)', animation: 'scan-slide 1.4s ease-in-out infinite',
      }} />
      <style>{`@keyframes scan-slide{0%{left:-40%}100%{left:140%}}`}</style>
    </div>
  )
}

// src (optional): a video URL; a frame a few seconds in is shown once the tile scrolls into view.
export function VideoFrame({ timecode, showPlay, aspect = '16 / 9', src }) {
  const ref = useRef(null)
  const [visible, setVisible] = useState(false)
  useEffect(() => {
    if (!src || !ref.current || typeof IntersectionObserver === 'undefined') return
    const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) { setVisible(true); io.disconnect() } }, { rootMargin: '200px' })
    io.observe(ref.current)
    return () => io.disconnect()
  }, [src])
  return (
    <div ref={ref} style={{
      position: 'relative', aspectRatio: aspect, background: 'var(--ink-750)',
      overflow: 'hidden', display: 'flex', alignItems: 'center', justifyContent: 'center',
    }}>
      <div style={{
        position: 'absolute', inset: 0,
        background: 'repeating-linear-gradient(0deg, rgba(255,255,255,0.014) 0 1px, transparent 1px 3px), linear-gradient(155deg, var(--ink-750), var(--ink-900))',
      }} />
      {src && visible && (
        <video src={`${src}#t=3`} preload="metadata" muted playsInline
          style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'cover' }} />
      )}
      {showPlay && (
        <div style={{
          position: 'relative', width: 40, height: 40, borderRadius: '50%',
          background: 'rgba(11,13,17,.6)', backdropFilter: 'blur(6px)',
          border: '1px solid rgba(255,255,255,.18)', display: 'flex', alignItems: 'center', justifyContent: 'center',
          color: 'var(--ink-050)',
        }}>
          <svg width={16} height={16} viewBox="0 0 24 24" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"/></svg>
        </div>
      )}
      {timecode && (
        <span style={{
          position: 'absolute', right: 6, bottom: 6,
          fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--ink-050)',
          background: 'rgba(11,13,17,.72)', padding: '2px 6px', borderRadius: 4,
        }}>{timecode}</span>
      )}
    </div>
  )
}

export function Tabs({ value, onChange, tabs }) {
  return (
    <div style={{ display: 'flex', gap: 2, background: 'var(--surface-inset)', borderRadius: 'var(--radius-md)', padding: 3, border: '1px solid var(--border-subtle)' }}>
      {tabs.map((t) => (
        <button key={t.value} onClick={() => onChange(t.value)} style={{
          display: 'inline-flex', alignItems: 'center', gap: 6, padding: '5px 12px',
          borderRadius: 'calc(var(--radius-md) - 2px)', border: 'none',
          background: value === t.value ? 'var(--surface-card)' : 'transparent',
          color: value === t.value ? 'var(--text-strong)' : 'var(--text-muted)',
          fontFamily: 'var(--font-ui)', fontSize: 13, fontWeight: value === t.value ? 500 : 400,
          cursor: 'pointer', transition: 'background var(--dur-fast), color var(--dur-fast)',
          boxShadow: value === t.value ? 'var(--shadow-xs)' : 'none',
        }}>
          {t.label}
          {t.count != null && (
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: value === t.value ? 'var(--text-muted)' : 'var(--text-muted)', opacity: 0.7 }}>{t.count}</span>
          )}
        </button>
      ))}
    </div>
  )
}
