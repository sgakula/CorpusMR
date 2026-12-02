import { useState } from 'react'
import { Button } from '../ds/Button'
import * as I from '../ds/Icons'

function NavItem({ icon, label, active, badge, onClick }) {
  const [hover, setHover] = useState(false)
  return (
    <button
      onClick={onClick}
      onMouseEnter={() => setHover(true)}
      onMouseLeave={() => setHover(false)}
      style={{
        display: 'flex', alignItems: 'center', gap: 11, padding: '9px 12px',
        border: 'none', borderRadius: 'var(--radius-md)', cursor: 'pointer',
        fontFamily: 'var(--font-ui)', fontSize: 14,
        background: active ? 'var(--coral-tint)' : hover ? 'var(--surface-card-hover)' : 'transparent',
        color: active ? 'var(--coral-on-light)' : 'var(--text-secondary)',
        transition: 'background var(--dur-fast), color var(--dur-fast)',
        width: '100%', textAlign: 'left',
      }}
    >
      <span style={{ display: 'inline-flex', color: active ? 'var(--coral-on-light)' : 'var(--text-muted)' }}>{icon}</span>
      <span style={{ flex: 1, fontWeight: active ? 600 : 500 }}>{label}</span>
      {badge != null && <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--text-muted)' }}>{badge}</span>}
    </button>
  )
}

export default function Sidebar({ route, onRoute, recents, activeThreadId, onNew, onPick, corpusCount, canEdit }) {
  return (
    <aside style={{
      width: 'var(--sidebar-width)', flex: 'none', height: '100vh', position: 'sticky', top: 0,
      borderRight: '1px solid var(--border-subtle)', background: 'var(--bg-raised)',
      display: 'flex', flexDirection: 'column', gap: 14, padding: '16px 0',
    }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, padding: '0 16px 2px' }}>
        <img src="/logomark.svg" width={28} height={28} alt="" style={{ display: 'block', flex: 'none' }} />
        <div style={{ fontFamily: 'var(--font-display)', fontWeight: 700, fontSize: 18, letterSpacing: 'var(--tracking-tight)', color: 'var(--text-strong)', lineHeight: 1, display: 'flex', flexDirection: 'column', gap: 2 }}>
          VCMR
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 8, fontWeight: 500, letterSpacing: '0.15em', color: 'var(--text-muted)' }}>VIDEO MOMENT RETRIEVAL</span>
        </div>
      </div>

      <div style={{ padding: '0 12px' }}>
        <Button variant="primary" fullWidth iconLeft={<I.Plus size={16} />} onClick={onNew}>New search</Button>
      </div>

      <nav style={{ display: 'flex', flexDirection: 'column', gap: 2, padding: '4px 12px 0' }}>
        <NavItem icon={<I.Search size={18} />} label="Search" active={route === 'search'} onClick={() => onRoute('search')} />
        {canEdit && <NavItem icon={<I.Upload size={18} />} label="Upload" active={route === 'upload'} onClick={() => onRoute('upload')} />}
        <NavItem icon={<I.Database size={18} />} label="Corpus" active={route === 'corpus'} badge={corpusCount || ''} onClick={() => onRoute('corpus')} />
      </nav>

      <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10, letterSpacing: '0.12em', textTransform: 'uppercase', color: 'var(--text-muted)', padding: '8px 24px 2px' }}>Recent</div>
      <div style={{ flex: 1, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 1, padding: '0 12px' }}>
        {recents.length === 0 && <p style={{ fontSize: 12.5, color: 'var(--text-muted)', padding: '6px 12px', margin: 0, lineHeight: 1.5 }}>Your searches appear here.</p>}
        {recents.map((r) => {
          const active = route === 'search' && r.id === activeThreadId
          return (
            <button key={r.id} onClick={() => onPick(r.id)} style={{
              display: 'flex', alignItems: 'center', gap: 9, padding: '8px 12px',
              border: 'none', borderRadius: 'var(--radius-sm)', cursor: 'pointer',
              fontFamily: 'var(--font-ui)', fontSize: 13, width: '100%',
              background: active ? 'var(--surface-card-hover)' : 'transparent',
              color: active ? 'var(--text-strong)' : 'var(--text-secondary)',
              transition: 'background var(--dur-fast)',
            }}>
              <I.Clock size={13} style={{ color: 'var(--text-muted)', flex: 'none' }} />
              <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', textAlign: 'left' }}>{r.query}</span>
            </button>
          )
        })}
      </div>

      <div style={{ borderTop: '1px solid var(--border-subtle)', marginTop: 'auto', padding: '10px 14px 4px', display: 'flex', flexDirection: 'column', gap: 6 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 7, fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--text-muted)' }}>
          <span style={{ color: 'var(--match-high)' }}>●</span>
          <span>{corpusCount ?? '—'} videos in corpus</span>
        </div>
      </div>
    </aside>
  )
}
