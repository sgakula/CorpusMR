import { useRef, useEffect, useState, useCallback } from 'react'
import { IconButton } from '../ds/Button'
import { Badge } from '../ds/Badge'
import { TimestampChip, ConfidenceMeter } from '../ds/Misc'
import * as I from '../ds/Icons'

function fmt(s) {
  const m = Math.floor(s / 60), x = Math.floor(s % 60)
  return `${m}:${x.toString().padStart(2, '0')}`
}

export default function PlayerPanel({ moment }) {
  const videoRef = useRef(null)
  const [playing, setPlaying] = useState(false)
  const [clipMode, setClipMode] = useState(true)
  const [currentTime, setCurrentTime] = useState(0)
  const scrubberRef = useRef(null)
  const dragging = useRef(false)

  // Seek to moment start when moment changes, reset to clip mode
  useEffect(() => {
    if (!moment || !videoRef.current) return
    const video = videoRef.current
    setClipMode(true)

    const seekAndPlay = () => {
      video.currentTime = moment.start
      video.play().then(() => setPlaying(true)).catch(() => setPlaying(false))
    }

    if (video.readyState < 1) {
      video.addEventListener('loadedmetadata', seekAndPlay, { once: true })
      return () => video.removeEventListener('loadedmetadata', seekAndPlay)
    } else {
      seekAndPlay()
    }
  }, [moment?.id])

  // Enforce clip boundary: pause and rewind when we reach moment.end
  useEffect(() => {
    if (!clipMode || !moment || !videoRef.current) return
    const video = videoRef.current

    const checkBoundary = () => {
      if (video.currentTime >= moment.end) {
        video.pause()
        video.currentTime = moment.start
        setPlaying(false)
      }
    }

    video.addEventListener('timeupdate', checkBoundary)
    return () => video.removeEventListener('timeupdate', checkBoundary)
  }, [clipMode, moment])

  const togglePlay = () => {
    if (!videoRef.current) return
    if (playing) {
      videoRef.current.pause()
      setPlaying(false)
    } else {
      videoRef.current.play().then(() => setPlaying(true)).catch(() => {})
    }
  }

  const watchFull = () => {
    if (!videoRef.current) return
    setClipMode(false)
    videoRef.current.currentTime = 0
    videoRef.current.play().then(() => setPlaying(true)).catch(() => {})
  }

  const replayClip = () => {
    if (!videoRef.current) return
    setClipMode(true)
    videoRef.current.currentTime = moment.start
    videoRef.current.play().then(() => setPlaying(true)).catch(() => {})
  }

  // Sync currentTime display
  useEffect(() => {
    const video = videoRef.current
    if (!video) return
    const onTime = () => setCurrentTime(video.currentTime)
    video.addEventListener('timeupdate', onTime)
    return () => video.removeEventListener('timeupdate', onTime)
  }, [])

  const seekToFraction = useCallback((clientX) => {
    const bar = scrubberRef.current
    const video = videoRef.current
    if (!bar || !video) return
    const { left, width } = bar.getBoundingClientRect()
    const fraction = Math.max(0, Math.min(1, (clientX - left) / width))
    const d = moment?.duration || (moment?.end + 10) || 1
    video.currentTime = fraction * d
    setCurrentTime(fraction * d)
  }, [moment])

  const onPointerDown = (e) => {
    e.currentTarget.setPointerCapture(e.pointerId)
    dragging.current = true
    seekToFraction(e.clientX)
  }
  const onPointerMove = (e) => {
    if (!dragging.current) return
    seekToFraction(e.clientX)
  }
  const onPointerUp = () => { dragging.current = false }

  if (!moment) return null

  const d = moment.duration || (moment.end + 10)
  const segLeft = (moment.start / d) * 100
  const segWidth = Math.max(((moment.end - moment.start) / d) * 100, 2)

  return (
    <aside style={{
      background: 'var(--surface-card)', border: '1px solid var(--border-default)',
      borderRadius: 'var(--radius-xl)', padding: 16, boxShadow: 'var(--shadow-md)',
      display: 'flex', flexDirection: 'column', gap: 14,
    }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
          <I.Film size={15} style={{ color: 'var(--text-muted)', flex: 'none' }} />
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 13, fontWeight: 500, color: 'var(--text-strong)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{moment.videoId}</span>
        </div>
        <Badge tone="accent" dot>now playing</Badge>
      </div>

      {/* video */}
      <div style={{ position: 'relative', aspectRatio: '16 / 9', borderRadius: 'var(--radius-md)', overflow: 'hidden', border: '1px solid var(--border-default)', background: 'var(--ink-900)' }}>
        <video
          ref={videoRef}
          style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'cover' }}
          src={`/api/videos/${moment.videoId}`}
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
        />
        <button
          onClick={togglePlay}
          aria-label={playing ? 'Pause' : 'Play'}
          style={{
            position: 'absolute', top: '50%', left: '50%', transform: 'translate(-50%,-50%)',
            width: 52, height: 52, borderRadius: '50%', border: '1px solid rgba(255,255,255,.18)',
            background: 'rgba(11,13,17,.5)', backdropFilter: 'blur(6px)', color: 'var(--ink-050)',
            display: 'flex', alignItems: 'center', justifyContent: 'center', cursor: 'pointer',
            transition: 'opacity var(--dur-fast)',
          }}
        >
          {playing ? <I.Pause size={20} /> : <I.Play size={20} />}
        </button>
        <span style={{
          position: 'absolute', right: 10, bottom: 10, fontFamily: 'var(--font-mono)', fontSize: 11,
          color: 'var(--ink-050)', background: 'rgba(11,13,17,.72)', padding: '3px 7px', borderRadius: 4,
        }}>{fmt(moment.start)} – {fmt(moment.end)} / {fmt(d)}</span>
        <Badge tone="accent" style={{ position: 'absolute', left: 12, top: 12 }}>
          <I.Scissors size={11} />&nbsp;grounded
        </Badge>
      </div>

      {/* transport */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        <IconButton label={playing ? 'Pause' : 'Play'} variant="solid" size="sm" onClick={togglePlay} style={{ background: 'var(--accent)', color: '#fff' }}>
          {playing ? <I.Pause size={15} /> : <I.Play size={15} />}
        </IconButton>
        {/* scrubber */}
        <div
          ref={scrubberRef}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          style={{ position: 'relative', flex: 1, height: 6, borderRadius: 999, background: 'var(--fill-subtle)', cursor: 'pointer', touchAction: 'none' }}
        >
          {/* clip segment highlight */}
          <div style={{ position: 'absolute', top: 0, left: `${segLeft}%`, width: `${segWidth}%`, height: '100%', borderRadius: 999, background: 'var(--coral-500)', opacity: 0.35 }} />
          {/* played portion */}
          <div style={{ position: 'absolute', top: 0, left: 0, width: `${(currentTime / d) * 100}%`, height: '100%', borderRadius: 999, background: 'var(--coral-500)' }} />
          {/* playhead thumb */}
          <div style={{
            position: 'absolute', top: '50%', left: `${(currentTime / d) * 100}%`,
            transform: 'translate(-50%, -50%)',
            width: 13, height: 13, borderRadius: '50%',
            background: 'var(--coral-500)', border: '2px solid var(--surface-card)',
            boxShadow: 'var(--glow-accent)', pointerEvents: 'none',
          }} />
        </div>
        <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--text-muted)', flex: 'none' }}>{fmt(currentTime)} / {fmt(d)}</span>
      </div>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--text-muted)', marginTop: -8 }}>
        <span>0:00</span>
        <TimestampChip start={moment.start} end={moment.end} size="sm" variant="accent" />
        <span>{fmt(d)}</span>
      </div>

      {/* clip / full-video toggle */}
      <div style={{ display: 'flex', gap: 8 }}>
        <button
          onClick={replayClip}
          style={{
            flex: 1, fontFamily: 'var(--font-mono)', fontSize: 11, padding: '7px 0',
            borderRadius: 'var(--radius-sm)', cursor: 'pointer',
            border: `1px solid ${clipMode ? 'var(--coral-500)' : 'var(--border-default)'}`,
            background: clipMode ? 'var(--coral-tint)' : 'var(--surface-inset)',
            color: clipMode ? 'var(--coral-on-light)' : 'var(--text-secondary)',
            fontWeight: clipMode ? 600 : 400,
          }}
        >
          {fmt(moment.start)} – {fmt(moment.end)} clip
        </button>
        <button
          onClick={watchFull}
          style={{
            flex: 1, fontFamily: 'var(--font-mono)', fontSize: 11, padding: '7px 0',
            borderRadius: 'var(--radius-sm)', cursor: 'pointer',
            border: `1px solid ${!clipMode ? 'var(--coral-500)' : 'var(--border-default)'}`,
            background: !clipMode ? 'var(--coral-tint)' : 'var(--surface-inset)',
            color: !clipMode ? 'var(--coral-on-light)' : 'var(--text-secondary)',
            fontWeight: !clipMode ? 600 : 400,
          }}
        >
          full video
        </button>
      </div>

      {/* caption */}
      {moment.caption && (
        <div style={{ background: 'var(--surface-inset)', border: '1px solid var(--border-subtle)', borderRadius: 'var(--radius-md)', padding: 12 }}>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10, letterSpacing: '0.1em', textTransform: 'uppercase', color: 'var(--text-muted)' }}>Matched caption</span>
          <p style={{ margin: '6px 0 0', fontSize: 13.5, color: 'var(--text-body)', lineHeight: 1.5 }}>{moment.caption}</p>
        </div>
      )}

      {/* confidence breakdown */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10, letterSpacing: '0.06em', textTransform: 'uppercase', color: 'var(--text-muted)' }}>Confidence</span>
          <ConfidenceMeter value={moment.confidence} />
        </div>
      </div>
    </aside>
  )
}
