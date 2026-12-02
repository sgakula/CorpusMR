import { useState, useEffect, useRef } from 'react'
import { Button } from '../ds/Button'
import { IconButton } from '../ds/Button'
import { Badge } from '../ds/Badge'
import { Tabs, VideoFrame } from '../ds/Misc'
import * as I from '../ds/Icons'

function fmtDur(s) {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = Math.floor(s % 60)
  if (h) return `${h}:${m.toString().padStart(2, '0')}:${x.toString().padStart(2, '0')}`
  return `${m}:${x.toString().padStart(2, '0')}`
}

function VideoModal({ v, onClose }) {
  const videoRef = useRef(null)

  useEffect(() => {
    const onKey = (e) => { if (e.key === 'Escape') onClose() }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div
      onClick={onClose}
      style={{
        position: 'fixed', inset: 0, zIndex: 9999,
        background: 'rgba(0,0,0,0.82)', backdropFilter: 'blur(6px)',
        display: 'flex', alignItems: 'center', justifyContent: 'center', padding: 24,
      }}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        style={{
          width: '100%', maxWidth: 900,
          background: 'var(--bg-raised)', border: '1px solid var(--border-subtle)',
          borderRadius: 'var(--radius-xl)', overflow: 'hidden',
          boxShadow: '0 32px 80px rgba(0,0,0,0.5)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '14px 18px', borderBottom: '1px solid var(--border-subtle)' }}>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 13, fontWeight: 500, color: 'var(--text-strong)' }}>{v.video_id}</span>
          <button onClick={onClose} style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'var(--text-muted)', padding: 4, borderRadius: 4, display: 'flex' }}>
            <I.X size={18} />
          </button>
        </div>
        <video
          ref={videoRef}
          src={`/api/videos/${v.video_id}`}
          controls
          autoPlay
          style={{ width: '100%', display: 'block', background: '#000', maxHeight: '70vh' }}
        />
      </div>
    </div>
  )
}

function VideoCard({ v, onRoute, onDelete, authToken, onPlay, canEdit }) {
  const [hover, setHover] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const indexed = v.status === 'indexed' || v.indexed_moments > 0

  const handleDelete = async (e) => {
    e.stopPropagation()
    if (!confirm(`Delete "${v.video_id}" and all its data? This cannot be undone.`)) return
    setDeleting(true)
    try {
      const headers = authToken ? { Authorization: `Bearer ${authToken}` } : {}
      const res = await fetch(`/api/corpus/videos/${encodeURIComponent(v.video_id)}`, { method: 'DELETE', headers })
      if (res.ok) onDelete(v.video_id)
      else alert('Failed to delete video')
    } catch { alert('Failed to delete video') }
    finally { setDeleting(false) }
  }

  return (
    <div
      onClick={() => onPlay(v)}
      onMouseEnter={() => setHover(true)}
      onMouseLeave={() => setHover(false)}
      style={{
        background: 'var(--surface-card)', border: `1px solid ${hover ? 'var(--border-strong)' : 'var(--border-default)'}`,
        borderRadius: 'var(--radius-lg)', overflow: 'hidden', cursor: 'pointer',
        transition: 'border-color var(--dur-fast), box-shadow var(--dur-fast), transform var(--dur-fast)',
        opacity: deleting ? 0.5 : 1,
        ...(hover ? { boxShadow: 'var(--shadow-md)', transform: 'translateY(-2px)' } : null),
      }}
    >
      <div style={{ position: 'relative' }}>
        <VideoFrame timecode={fmtDur(v.duration_sec || 0)} showPlay={hover} aspect="16 / 9" src={`/api/videos/${encodeURIComponent(v.video_id)}`} />
        <span style={{ position: 'absolute', right: 8, top: 8 }}>
          <Badge tone={indexed ? 'high' : 'mid'} dot>{indexed ? 'Indexed' : 'Processing'}</Badge>
        </span>
        {canEdit && hover && v.owned !== false && (
          <button
            onClick={handleDelete}
            disabled={deleting}
            style={{
              position: 'absolute', left: 8, top: 8,
              background: 'rgba(210,53,59,0.9)', border: 'none', borderRadius: 6,
              padding: '5px 7px', cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 4,
              color: '#fff', fontSize: 11, fontFamily: 'var(--font-mono)',
            }}
            title="Delete video and all data"
          >
            <I.Trash size={13} />{deleting ? 'Deleting…' : 'Delete'}
          </button>
        )}
      </div>
      <div style={{ padding: '11px 13px 13px' }}>
        <div style={{ fontFamily: 'var(--font-display)', fontSize: 14, fontWeight: 600, color: 'var(--text-strong)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{v.video_id}</div>
        <div style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--text-muted)', margin: '3px 0 9px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{v.video_id}</div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 7, fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--text-secondary)' }}>
          {indexed
            ? <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}><I.Scissors size={12} />{v.indexed_moments ?? '—'} moments</span>
            : <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}><I.Clock size={12} />indexing…</span>}
          {v.duration_sec > 0 && (
            <>
              <span style={{ color: 'var(--text-muted)' }}>·</span>
              <span>{fmtDur(v.duration_sec)}</span>
            </>
          )}
        </div>
      </div>
    </div>
  )
}

function Stat({ value, label, tone }) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
      <span style={{ fontFamily: 'var(--font-mono)', fontSize: 22, fontWeight: 500, lineHeight: 1, color: tone === 'mid' ? 'var(--match-mid)' : 'var(--text-strong)' }}>{value}</span>
      <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>{label}</span>
    </div>
  )
}

// Data (videos, stats, loading, error) is owned by App.jsx so it survives tab switches
export default function CorpusView({ onRoute, videos, setVideos, stats, loading, error, onRefresh, authToken, canEdit }) {
  const [filter, setFilter] = useState('all')
  const [previewVideo, setPreviewVideo] = useState(null)

  const indexed = videos.filter((v) => v.status === 'indexed' || v.indexed_moments > 0)
  const processing = videos.filter((v) => v.status === 'processing' || (v.indexed_moments === 0 && v.status !== 'indexed'))
  const shown = filter === 'indexed' ? indexed : filter === 'processing' ? processing : videos

  const totalMoments = videos.reduce((a, v) => a + (v.indexed_moments || 0), 0)
  const totalSec = videos.reduce((a, v) => a + (v.duration_sec || 0), 0)
  const footageLabel = totalSec < 60
    ? `${Math.round(totalSec)}s`
    : totalSec < 3600
      ? `${Math.floor(totalSec / 60)}m`
      : `${Math.floor(totalSec / 3600)}h ${Math.floor((totalSec % 3600) / 60)}m`

  return (
    <div style={{ maxWidth: 1120, margin: '0 auto', padding: '32px 28px 56px' }}>
      <style>{`@keyframes spin{to{transform:rotate(360deg)}}`}</style>
      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 16, marginBottom: 22 }}>
        <div>
          <h2 style={{ fontFamily: 'var(--font-display)', fontSize: 'var(--text-2xl)', fontWeight: 700, letterSpacing: 'var(--tracking-tight)', color: 'var(--text-strong)', margin: '0 0 6px' }}>Corpus</h2>
          <p style={{ fontSize: 'var(--text-base)', color: 'var(--text-secondary)', lineHeight: 1.55, maxWidth: 560, margin: 0 }}>Every video VCMR has ingested. Indexed clips are fully searchable.</p>
        </div>
        <div style={{ display: 'flex', gap: 8 }}>
          <IconButton label="Refresh" variant="ghost" size="sm" onClick={onRefresh} disabled={loading}>
            <I.RefreshCw size={15} style={{ animation: loading ? 'spin 0.8s linear infinite' : 'none' }} />
          </IconButton>
          {canEdit && <Button variant="primary" iconLeft={<I.Plus size={16} />} onClick={() => onRoute('upload')}>Add videos</Button>}
        </div>
      </div>

      {/* Stats */}
      <div style={{ display: 'flex', gap: 28, padding: '16px 22px', background: 'var(--surface-card)', border: '1px solid var(--border-subtle)', borderRadius: 'var(--radius-lg)', marginBottom: 20 }}>
        <Stat value={loading ? '—' : totalMoments.toLocaleString()} label="indexed moments" />
        <Stat value={loading ? '—' : footageLabel} label="footage" />
        {stats && <Stat value={stats.processing_count ?? processing.length} label="processing" tone={processing.length ? 'mid' : null} />}
      </div>

      {/* Toolbar */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, marginBottom: 18 }}>
        <Tabs value={filter} onChange={setFilter} tabs={[
          { value: 'all', label: 'All', count: videos.length },
          { value: 'indexed', label: 'Indexed', count: indexed.length },
          { value: 'processing', label: 'Processing', count: processing.length },
        ]} />
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <IconButton label="Filter" variant="solid" size="sm"><I.Sliders size={15} /></IconButton>
        </div>
      </div>

      {loading && (
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, padding: '40px 0', color: 'var(--text-muted)', justifyContent: 'center', fontFamily: 'var(--font-mono)', fontSize: 13 }}>
          <div style={{ width: 16, height: 16, borderRadius: '50%', border: '2px solid var(--border-strong)', borderTopColor: 'var(--coral-500)', animation: 'spin 0.8s linear infinite' }} />
          Loading corpus…
        </div>
      )}

      {error && (
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, padding: '16px 20px', background: 'var(--danger-tint)', border: '1px solid rgba(210,53,59,.25)', borderRadius: 'var(--radius-lg)', color: 'var(--danger)', fontSize: 13 }}>
          <I.Alert size={16} /> Failed to load corpus: {error}
        </div>
      )}

      {!loading && !error && shown.length === 0 && (
        <div style={{ padding: '60px 0', textAlign: 'center', color: 'var(--text-muted)' }}>
          <I.Film size={40} style={{ opacity: 0.3, marginBottom: 16 }} />
          <p style={{ fontFamily: 'var(--font-display)', fontSize: 16, margin: '0 0 8px' }}>No videos yet</p>
          {canEdit && <p style={{ fontSize: 13, margin: 0 }}>Upload some footage to get started.</p>}
        </div>
      )}

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(240px, 1fr))', gap: 16 }}>
        {shown.map((v) => <VideoCard key={v.video_id} v={v} onRoute={onRoute} onDelete={(id) => setVideos(videos.filter(x => x.video_id !== id))} authToken={authToken} onPlay={setPreviewVideo} canEdit={canEdit} />)}
      </div>

      {previewVideo && <VideoModal v={previewVideo} onClose={() => setPreviewVideo(null)} />}
    </div>
  )
}
