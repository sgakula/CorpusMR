import { useRef, useEffect, useState } from 'react'
import { Badge } from '../ds/Badge'
import { Tag } from '../ds/Badge'
import { MomentCard } from '../ds/MomentCard'
import { ScanBar } from '../ds/Misc'
import PlayerPanel from './PlayerPanel'
import * as I from '../ds/Icons'

const EXAMPLE_QUERIES = [
  'pick up the dustbin',
  'red mug on the shelf',
  'writing on the whiteboard',
  'someone opens a refrigerator',
]

// Walkthrough examples for the hosted ActivityNet Captions demo (VITE_DEMO_EXAMPLES=activitynet): queries whose
// top two videos are close, each with an answer a user might give. Clicking one runs the query and pre-fills the
// follow-up card with the answer, so a first-time visitor sees the whole interaction in two clicks.
const DEMO_EXAMPLES = import.meta.env.VITE_DEMO_EXAMPLES === 'activitynet' ? [
  // Checked on the 1,000-video index: the first two need the answer, the last is found without one.
  { query: 'A marching band goes down the road in parade style.', answer: 'a group of people cross a crosswalk', relation: 'after' },
  { query: 'The dogs are playing with a frisbee.', answer: 'there are three dogs in the yard', relation: 'before' },
  { query: 'A group is riding on horse back by a fenced in area.', answer: 'we see goats on the other side of the fence', relation: 'after' },
] : []

function fmt(s) {
  const m = Math.floor(s / 60), x = Math.floor(s % 60)
  return `${m}:${x.toString().padStart(2, '0')}`
}

function strengthOf(c) {
  if (c >= 0.85) return { label: 'strong match', tone: 'high' }
  if (c >= 0.6) return { label: 'solid match', tone: 'high' }
  if (c >= 0.4) return { label: 'partial match', tone: 'mid' }
  return { label: 'loose match', tone: 'low' }
}

function uniqueVideos(rs) { return new Set(rs.map((r) => r.videoId)).size }

function AssistantBubble({ badge, children }) {
  return (
    <div style={{ display: 'flex', alignItems: 'flex-start', gap: 12, marginBottom: 22 }}>
      <span style={{ flex: 'none', width: 34, height: 34, borderRadius: 'var(--radius-md)', overflow: 'hidden', boxShadow: 'var(--shadow-xs)' }}>
        <img src="/logomark.svg" width={34} height={34} alt="" style={{ display: 'block' }} />
      </span>
      <div style={{ flex: 1, minWidth: 0, background: 'var(--surface-card)', border: '1px solid var(--border-default)', borderRadius: 'var(--radius-lg)', padding: '13px 16px', boxShadow: 'var(--shadow-xs)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 7 }}>
          <span style={{ fontFamily: 'var(--font-display)', fontWeight: 700, fontSize: 13.5, color: 'var(--text-strong)', letterSpacing: 'var(--tracking-snug)' }}>VCMR</span>
          {badge}
        </div>
        {children}
      </div>
    </div>
  )
}

function Related({ q, onSubmit, heading = 'Related' }) {
  const items = EXAMPLE_QUERIES.filter((e) => e !== q).slice(0, 3)
  if (!items.length) return null
  return (
    <div style={{ marginTop: 18, paddingTop: 16, borderTop: '1px dashed var(--border-default)' }}>
      <span style={{ display: 'flex', alignItems: 'center', gap: 6, fontFamily: 'var(--font-mono)', fontSize: 11, letterSpacing: '0.08em', textTransform: 'uppercase', color: 'var(--text-muted)', marginBottom: 10 }}>{heading}</span>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
        {items.map((r) => <Tag key={r} onClick={() => onSubmit(r)} iconLeft={<I.Search size={13} />}>{r}</Tag>)}
      </div>
    </div>
  )
}

// Follow-up question shown when the best matches are too close to call. The answer describes what
// happened just before (or after) the moment; the backend matches it against neighbouring events.
function ClarifyCard({ turn, onRefine, maxChars }) {
  const [answer, setAnswer] = useState(turn.demo?.answer || '')
  const [relation, setRelation] = useState(turn.demo?.relation || 'before')
  const [open, setOpen] = useState(!!turn.demo)
  const c = turn.clarify
  if (!c || turn.context) return null
  // The system asks on its own only when its top two videos are close (c.suggested); otherwise the same
  // question is one click away, so a user can always add what happened just before or after.
  if (c.suggested === false && !open) {
    return (
      <button type="button" onClick={() => setOpen(true)}
        style={{ marginTop: 12, display: 'inline-flex', alignItems: 'center', gap: 6, padding: '6px 12px', borderRadius: 'var(--radius-md)', border: '1px dashed var(--border-accent)', background: 'transparent', color: 'var(--text-strong)', cursor: 'pointer', fontSize: 13, fontFamily: 'var(--font-ui)' }}>
        <I.Search size={13} style={{ color: 'var(--coral-on-light)' }} /> Not this one? Narrow it down
      </button>
    )
  }
  const send = () => { const a = answer.trim(); if (a) onRefine(turn, a, relation) }
  const relHints = (c.hints || []).filter((h) => h[relation])
  const opt = (r, label) => (
    <button key={r} type="button" onClick={() => setRelation(r)} aria-pressed={relation === r}
      style={{
        padding: '5px 11px', borderRadius: 'var(--radius-full, 999px)', cursor: 'pointer', fontSize: 12.5,
        fontFamily: 'var(--font-ui)', border: `1px solid ${relation === r ? 'var(--border-accent)' : 'var(--border-default)'}`,
        background: relation === r ? 'var(--fill-subtle)' : 'transparent', color: 'var(--text-strong)',
      }}>{label}</button>
  )
  return (
    <div style={{ marginTop: 12, padding: '12px 14px', borderRadius: 'var(--radius-md)', border: '1px dashed var(--border-accent)', background: 'var(--surface-card)' }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
        <I.Search size={14} style={{ color: 'var(--coral-on-light)' }} />
        <span style={{ fontFamily: 'var(--font-display)', fontWeight: 600, fontSize: 14, color: 'var(--text-strong)' }}>Help me narrow it down</span>
      </div>
      <p style={{ margin: '0 0 4px', fontSize: 14, color: 'var(--text-body)', lineHeight: 1.5 }}>{c.question}</p>
      <p style={{ margin: '0 0 10px', fontSize: 12, color: 'var(--text-muted)' }}>{c.suggested === false ? 'For reference' : "Why I'm asking"}: {c.reason}</p>
      <div style={{ display: 'flex', gap: 6, marginBottom: 8 }}>
        {opt('before', 'Just before')}{opt('after', 'Just after')}
      </div>
      {relHints.length > 0 && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 5, marginBottom: 9 }}>
          <span style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
            Or pick a neighbouring moment ({relation === 'before' ? 'just before' : 'just after'}):
          </span>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            {relHints.map((h) => (
              <button key={h.video_id} type="button" onClick={() => onRefine(turn, h[relation], relation)}
                title={`${h.video_id} (${fmt(h.start_sec)}–${fmt(h.end_sec)})`}
                style={{
                  textAlign: 'left', padding: '5px 9px', borderRadius: 'var(--radius-md)', cursor: 'pointer',
                  fontSize: 12, fontFamily: 'var(--font-ui)', border: '1px solid var(--border-default)',
                  background: 'var(--fill-subtle)', color: 'var(--text-body)', maxWidth: '100%',
                }}>
                <strong style={{ color: 'var(--text-strong)', fontFamily: 'var(--font-mono)', fontSize: 11 }}>{h.video_id}</strong>: {h[relation]}
              </button>
            ))}
          </div>
        </div>
      )}
      <div style={{ display: 'flex', gap: 8 }}>
        <input value={answer} maxLength={maxChars} onChange={(e) => setAnswer(e.target.value)}
          onKeyDown={(e) => { if (e.key === 'Enter') { e.preventDefault(); send() } }}
          placeholder={relation === 'before' ? 'e.g. "he puts on his helmet"' : 'e.g. "she waves at the camera"'}
          aria-label={`What happened just ${relation} the moment`}
          style={{ flex: 1, minWidth: 0, padding: '8px 10px', borderRadius: 'var(--radius-md)', border: '1px solid var(--border-default)', background: 'transparent', color: 'var(--text-strong)', fontSize: 14, fontFamily: 'var(--font-ui)' }} />
        <button type="button" onClick={send} disabled={!answer.trim()}
          style={{ padding: '8px 14px', borderRadius: 'var(--radius-md)', border: 'none', cursor: answer.trim() ? 'pointer' : 'not-allowed', background: answer.trim() ? 'var(--accent)' : 'var(--fill-subtle)', color: answer.trim() ? 'var(--text-on-accent)' : 'var(--text-muted)', fontSize: 13.5, fontWeight: 600 }}>
          Narrow down
        </button>
      </div>
    </div>
  )
}

const STAGES = {
  intent: 'Understanding the query',
  retrieve: 'Retrieving candidate events',
  rerank: 'Reranking candidates',
  rewrite: 'Rewriting a weak query',
  context: 'Matching your answer against neighbouring events',
  ground: 'Setting moment boundaries',
}

// The stages the server reports for this search, as they start (GET /query/progress/{id}).
function SearchProgress({ turn }) {
  const [stages, setStages] = useState([])
  const [sec, setSec] = useState(0)
  const [gpu, setGpu] = useState(null)
  useEffect(() => {
    const t0 = Date.now()
    const id = setInterval(() => {
      setSec(Math.round((Date.now() - t0) / 1000))
      fetch(`/api/query/progress/${turn.progressId}`)
        .then((r) => (r.ok ? r.json() : null))
        .then((d) => { if (d) setStages(d.stages) })
        .catch(() => {})
    }, 1000)
    const loadConfig = () => fetch('/api/config').then((r) => (r.ok ? r.json() : null)).then((d) => setGpu(d?.gpu || null)).catch(() => {})
    const first = setTimeout(loadConfig, 4000)
    const cfg = setInterval(loadConfig, 10000)
    return () => { clearInterval(id); clearTimeout(first); clearInterval(cfg) }
  }, [turn.progressId])
  // Retrieval can run more than once (with the answer, or after a rewrite); show each stage once, in order.
  const current = stages[stages.length - 1]
  const shown = [...new Set(stages)]
  return (
    <div role="status" style={{ fontFamily: 'var(--font-mono)', fontSize: 12.5, color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 5 }}>
      {shown.length === 0 && <span>Searching…</span>}
      {shown.map((s) => (
        <span key={s} style={{ color: s === current ? 'var(--text-strong)' : 'var(--text-muted)' }}>{s === current ? '● ' : '✓ '}{STAGES[s] || s}{s === current ? '…' : ''}</span>
      ))}
      <span style={{ color: 'var(--text-muted)' }}>{sec} s</span>
      {gpu === 'starting' && <span style={{ color: 'var(--text-muted)' }}>The GPU server is waking up; this search runs on the CPU meanwhile.</span>}
    </div>
  )
}

function Turn({ turn, onFeature, onSubmit, onRefine, canEdit, maxChars }) {
  const featured = turn.results && turn.results.find((r) => r.id === turn.featuredId)
  const top = turn.results && turn.results[0]
  const n = turn.results ? turn.results.length : 0
  const v = turn.results ? uniqueVideos(turn.results) : 0
  const strength = top ? strengthOf(top.confidence) : null

  return (
    <section style={{ paddingBottom: 28, marginBottom: 4, borderBottom: '1px solid var(--border-subtle)' }}>
      <h2 style={{ fontFamily: 'var(--font-display)', fontSize: 'var(--text-2xl)', fontWeight: 600, letterSpacing: 'var(--tracking-snug)', color: 'var(--text-strong)', margin: '8px 0 16px', lineHeight: 1.15 }}>{turn.query}</h2>
      {turn.context && (
        <p style={{ margin: '-8px 0 14px', fontFamily: 'var(--font-mono)', fontSize: 12.5, color: 'var(--text-secondary)' }}>
          Just {turn.relation}: "{turn.context}"
        </p>
      )}

      {turn.phase === 'searching' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14, padding: '20px 0 8px' }}>
          <ScanBar style={{ width: 260 }} />
          <SearchProgress turn={turn} />
        </div>
      )}

      {turn.phase === 'null' && turn.error && (
        <AssistantBubble badge={<Badge tone="mid" dot>not searched</Badge>}>
          <p style={{ fontSize: 'var(--text-base)', color: 'var(--text-body)', lineHeight: 1.62, margin: 0 }}>{turn.error}</p>
        </AssistantBubble>
      )}

      {turn.phase === 'null' && !turn.error && (
        <div>
          <AssistantBubble badge={<Badge tone="mid" dot>no match</Badge>}>
            <p style={{ fontSize: 'var(--text-base)', color: 'var(--text-body)', lineHeight: 1.62, margin: 0 }}>
              I couldn't find <em>"{turn.query}"</em> in this corpus — nothing cleared the confidence threshold. Try rephrasing{canEdit ? ' or upload footage that contains it' : ''}.
            </p>
            <ClarifyCard turn={turn} onRefine={onRefine} maxChars={maxChars} />
          </AssistantBubble>
          <Related q={turn.query} onSubmit={onSubmit} heading="Try instead" />
        </div>
      )}

      {turn.phase === 'done' && (
        <div>
          <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0,1fr)', gap: 18, alignItems: 'start', marginBottom: 8 }} className="vcmr-split">
            <style>{`
              @media(min-width:1180px){
                .vcmr-split{grid-template-columns:minmax(0,1fr) 420px!important;column-gap:24px;row-gap:16px;
                  grid-template-areas:"bubble player" "list player" "related player"!important}
                .vcmr-bubble-area{grid-area:bubble}
                .vcmr-player-area{grid-area:player;position:sticky;top:24px}
                .vcmr-list-area{grid-area:list}
                .vcmr-related-area{grid-area:related}
              }
            `}</style>
            <div className="vcmr-bubble-area">
              <AssistantBubble badge={<Badge tone={strength.tone} dot>{Math.round(top.confidence * 100)}% · {strength.label}</Badge>}>
                <p style={{ fontSize: 'var(--text-base)', color: 'var(--text-body)', lineHeight: 1.62, margin: 0 }}>
                  Found <strong style={{ color: 'var(--text-strong)', fontWeight: 600 }}>{n} moment{n !== 1 ? 's' : ''}</strong> across {v} video{v !== 1 ? 's' : ''}. The clearest is in <strong style={{ color: 'var(--text-strong)', fontWeight: 600 }}>{top.videoId}</strong> at{' '}
                  <strong style={{ color: 'var(--text-strong)', fontWeight: 600, fontFamily: 'var(--font-mono)' }}>{fmt(top.start)}</strong> — {top.caption}
                </p>
                <p style={{ fontSize: 13, color: 'var(--text-muted)', lineHeight: 1.5, margin: '8px 0 0' }}>Pick any result below to play it.</p>
                <ClarifyCard turn={turn} onRefine={onRefine} maxChars={maxChars} />
              </AssistantBubble>
            </div>

            <div className="vcmr-player-area" style={{ display: 'flex', flexDirection: 'column', gap: 9 }}>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontFamily: 'var(--font-mono)', fontSize: 10.5, letterSpacing: '0.1em', textTransform: 'uppercase', color: 'var(--coral-on-light)', fontWeight: 500 }}>
                <I.Play size={11} /> {featured?.id === top?.id ? 'Top result' : 'Now playing'}
              </span>
              <PlayerPanel moment={featured || top} />
            </div>

            <div className="vcmr-list-area">
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 12 }}>
                <span style={{ fontFamily: 'var(--font-display)', fontSize: 'var(--text-base)', fontWeight: 600, color: 'var(--text-strong)' }}>{n} moment{n !== 1 ? 's' : ''} found</span>
                <Badge tone="neutral"><I.Gauge size={11} />&nbsp;ranked by confidence</Badge>
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                {turn.results.map((r, i) => (
                  <MomentCard key={r.id} rank={i + 1} videoId={r.videoId}
                    start={r.start} end={r.end} duration={r.duration}
                    confidence={r.confidence} caption={r.caption}
                    selected={featured && featured.id === r.id}
                    onClick={() => onFeature(turn.id, r.id)} />
                ))}
              </div>
            </div>

            <div className="vcmr-related-area">
              <Related q={turn.query} onSubmit={onSubmit} heading="Keep exploring" />
            </div>
          </div>
        </div>
      )}
    </section>
  )
}

function Composer({ onSubmit, placeholder = 'Describe a moment to find…', big = false, autoFocus = false, maxChars }) {
  const [val, setVal] = useState('')
  const [focus, setFocus] = useState(false)
  const ref = useRef(null)
  useEffect(() => { if (autoFocus && ref.current) ref.current.focus() }, [autoFocus])

  const submit = () => {
    const v = val.trim()
    if (!v) return
    onSubmit(v)
    setVal('')
  }
  const onKey = (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submit() } }

  return (
    <div style={{
      display: 'flex', alignItems: 'center', gap: 10, width: '100%',
      background: 'var(--surface-card)', border: `1.5px solid ${focus ? 'var(--border-accent)' : 'var(--border-default)'}`,
      borderRadius: 'var(--radius-2xl)', padding: big ? '10px 10px 10px 20px' : '7px 8px 7px 16px',
      boxShadow: focus ? 'var(--glow-focus)' : 'var(--shadow-sm)',
      transition: 'border-color var(--dur-base) var(--ease-out), box-shadow var(--dur-base) var(--ease-out)',
    }}>
      <I.Search size={big ? 20 : 18} style={{ color: focus ? 'var(--coral-on-light)' : 'var(--text-muted)', flex: 'none' }} />
      <input
        ref={ref}
        maxLength={maxChars}
        style={{ flex: 1, minWidth: 0, background: 'transparent', border: 'none', outline: 'none', fontFamily: 'var(--font-ui)', color: 'var(--text-strong)', lineHeight: 1.4, fontSize: big ? 17 : 15 }}
        value={val}
        placeholder={placeholder}
        onChange={(e) => setVal(e.target.value)}
        onKeyDown={onKey}
        onFocus={() => setFocus(true)}
        onBlur={() => setFocus(false)}
      />
      <button
        style={{
          flex: 'none', display: 'inline-flex', alignItems: 'center', justifyContent: 'center',
          width: big ? 40 : 34, height: big ? 40 : 34, borderRadius: '50%', border: 'none', cursor: val.trim() ? 'pointer' : 'not-allowed',
          background: val.trim() ? 'var(--accent)' : 'var(--fill-subtle)',
          color: val.trim() ? 'var(--text-on-accent)' : 'var(--text-muted)',
          transition: 'background var(--dur-fast)',
        }}
        onClick={submit}
        disabled={!val.trim()}
        aria-label="Search"
      >
        <I.ArrowUp size={big ? 19 : 17} />
      </button>
    </div>
  )
}

export default function ThreadView({ thread, onSubmit, onFeature, onRefine, corpusCount, canEdit, maxChars, searchSeconds, gpu }) {
  const scrollRef = useRef(null)
  useEffect(() => {
    if (thread.length && scrollRef.current) scrollRef.current.scrollTop = scrollRef.current.scrollHeight
  }, [thread])

  if (thread.length === 0) {
    return (
      <div style={{ maxWidth: 660, margin: '0 auto', minHeight: '100vh', display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', textAlign: 'center', padding: '40px 24px' }}>
        <img src="/logomark.svg" width={56} height={56} alt="" style={{ marginBottom: 22 }} />
        <span className="eyebrow" style={{ marginBottom: 12 }}>Natural-language video search</span>
        <h1 style={{ fontFamily: 'var(--font-display)', fontSize: 'var(--text-4xl)', fontWeight: 700, letterSpacing: 'var(--tracking-tight)', lineHeight: 1.04, color: 'var(--text-strong)', margin: '0 0 14px' }}>Find the exact moment.</h1>
        <p style={{ fontSize: 'var(--text-md)', color: 'var(--text-secondary)', lineHeight: 1.55, maxWidth: 480, margin: '0 0 30px' }}>Describe what happens. CorpusMR searches every video in the collection{corpusCount ? ` (${corpusCount} videos indexed)` : ''} and returns the clip and timestamp where it occurs. If the best matches are close, it asks what happened just before or after.</p>
        <div style={{ width: '100%', maxWidth: 580 }}>
          <Composer big autoFocus maxChars={maxChars} onSubmit={onSubmit} placeholder='e.g. "pick up the dustbin"' />
          {searchSeconds > 0 && (
            <p style={{ fontSize: 13, color: 'var(--text-muted)', lineHeight: 1.5, margin: '12px 0 0' }}>
              {gpu
                ? `This public demo searches on an NVIDIA T4 GPU that sleeps when nobody uses it. The first searches after a quiet period run on a 2-vCPU CPU server, about ${searchSeconds} s each, while the GPU wakes up. The latencies reported in the paper were measured on a T4.`
                : `This public demo runs on a 2-vCPU CPU server, so a search takes about ${searchSeconds} s. The latencies reported in the paper were measured on an NVIDIA T4 GPU.`}
            </p>
          )}
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, justifyContent: 'center', alignItems: 'center', marginTop: 20 }}>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.1em' }}>Try</span>
          {(DEMO_EXAMPLES.length ? [] : EXAMPLE_QUERIES).map((q) => <Tag key={q} onClick={() => onSubmit(q)}>"{q}"</Tag>)}
        </div>
        {DEMO_EXAMPLES.length > 0 && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8, marginTop: 18, width: '100%', maxWidth: 580, textAlign: 'left' }}>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.1em' }}>Try the follow-up question</span>
            {DEMO_EXAMPLES.map((ex) => (
              <button key={ex.query} type="button" onClick={() => onSubmit(ex.query, { demo: ex })}
                style={{ textAlign: 'left', padding: '8px 12px', borderRadius: 'var(--radius-md)', border: '1px solid var(--border-default)', background: 'var(--surface-card)', cursor: 'pointer', fontFamily: 'var(--font-ui)' }}>
                <span style={{ display: 'block', fontSize: 14, color: 'var(--text-strong)' }}>"{ex.query}"</span>
                <span style={{ display: 'block', fontSize: 12, color: 'var(--text-muted)' }}>then answer: just {ex.relation}, "{ex.answer}"</span>
              </button>
            ))}
          </div>
        )}
      </div>
    )
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100vh' }}>
      <div style={{ flex: 1, overflowY: 'auto' }} ref={scrollRef}>
        <div style={{ maxWidth: 1100, margin: '0 auto', padding: '32px 28px 24px', display: 'flex', flexDirection: 'column', gap: 8 }}>
          {thread.map((t) => <Turn key={t.id} turn={t} onFeature={onFeature} onSubmit={onSubmit} onRefine={onRefine} canEdit={canEdit} maxChars={maxChars} />)}
        </div>
      </div>
      <div style={{ flex: 'none', borderTop: '1px solid var(--border-subtle)', background: 'var(--bg-app)', padding: '14px 24px 18px' }}>
        <div style={{ maxWidth: 1100, margin: '0 auto' }}>
          <Composer maxChars={maxChars} onSubmit={onSubmit} placeholder="Ask a follow-up… e.g. 'now the red mug'" />
          <p style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--text-muted)', textAlign: 'center', margin: '8px 0 0' }}>Results grounded to a timestamp · ranked by confidence</p>
        </div>
      </div>
    </div>
  )
}
