import { useState, useCallback, useEffect, useRef } from 'react'
import Sidebar from './views/Sidebar'
import ThreadView from './views/ThreadView'
import UploadView from './views/UploadView'
import CorpusView from './views/CorpusView'

let seq = 1

function randomUUID() {
  if (typeof crypto !== 'undefined' && crypto.randomUUID) return crypto.randomUUID()
  return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, (c) => {
    const r = Math.random() * 16 | 0
    return (c === 'x' ? r : (r & 0x3 | 0x8)).toString(16)
  })
}

function getGuestId() {
  let id = localStorage.getItem('vcmr_guest_id')
  if (!id) {
    id = randomUUID()
    localStorage.setItem('vcmr_guest_id', id)
  }
  return id
}

function apiResultToMoment(r, idx) {
  return {
    id: r.event_id || `m${idx}`,
    videoId: r.video_id,
    start: r.start_sec,
    end: r.end_sec,
    duration: r.duration_sec || (r.end_sec + 10),
    confidence: r.confidence,
    caption: r.caption,
  }
}

export default function App() {
  const guestId = useRef(getGuestId())

  const [route, setRoute] = useState('search')
  const [thread, setThread] = useState([])
  const [corpusCount, setCorpusCount] = useState(null)
  // Server mode (GET /config). null until known; upload and delete controls appear only once it is known to be writable.
  const [config, setConfig] = useState(null)
  const canEdit = config !== null && (!config.readonly || !!config.uploads)

  useEffect(() => {
    fetch('/api/config')
      .then((r) => (r.ok ? r.json() : { readonly: false }))  // older servers have no /config
      .then(setConfig)
      .catch(() => setConfig({ readonly: true }))
  }, [])

  // Upload state lifted here so it survives tab switches
  const [uploadFiles, setUploadFiles] = useState([])
  const [uploadStates, setUploadStates] = useState({})
  const uploadAbortControllers = useRef({})

  // Corpus state lifted here so it survives tab switches
  const [corpusVideos, setCorpusVideos] = useState([])
  const [corpusStats, setCorpusStats] = useState(null)
  const [corpusLoading, setCorpusLoading] = useState(false)
  const [corpusError, setCorpusError] = useState(null)
  const corpusFetched = useRef(false)

  const authHeaders = useCallback(() => ({
    Authorization: `Bearer ${guestId.current}`,
  }), [])

  const fetchCorpus = useCallback(() => {
    setCorpusLoading(true)
    setCorpusError(null)
    const headers = authHeaders()
    Promise.all([
      fetch('/api/corpus/videos', { headers }).then((r) => r.ok ? r.json() : Promise.reject(r.status)),
      fetch('/api/corpus/stats', { headers }).then((r) => r.ok ? r.json() : Promise.reject(r.status)),
    ]).then(([vids, s]) => {
      const videos = Array.isArray(vids) ? vids : vids.videos || []
      setCorpusVideos(videos)
      setCorpusStats(s)
      setCorpusCount(videos.length)
    }).catch((e) => setCorpusError(String(e))).finally(() => setCorpusLoading(false))
  }, [authHeaders])

  // Fetch corpus count for sidebar badge on mount
  useEffect(() => {
    fetch('/api/corpus/videos', { headers: authHeaders() })
      .then((r) => r.ok ? r.json() : null)
      .then((d) => {
        if (d) {
          const videos = Array.isArray(d) ? d : d.videos || []
          setCorpusCount(videos.length)
        }
      })
      .catch(() => {})
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  // Lazy-load corpus data the first time user visits the corpus tab
  useEffect(() => {
    if (route === 'corpus' && !corpusFetched.current) {
      corpusFetched.current = true
      fetchCorpus()
    }
  }, [route, fetchCorpus])

  // opts.context: the user's answer to "what happened just before/after?"; opts.relation: 'before' | 'after'
  const submit = useCallback(async (q, opts = {}) => {
    setRoute('search')
    const id = 't' + (seq++)
    const context = (opts.context || '').trim() || null
    const relation = context ? (opts.relation || 'before') : null
    const progressId = randomUUID()
    setThread((prev) => [...prev, { id, query: q, context, relation, demo: opts.demo || null, phase: 'searching', progressId, results: [], featuredId: null }])
    try {
      const body = { query: q, top_k: 10, progress_id: progressId }
      if (context) { body.context = context; body.context_relation = relation }
      const res = await fetch('/api/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...authHeaders() },
        body: JSON.stringify(body),
      })
      if (!res.ok) {
        throw new Error(res.status === 429 ? 'Too many searches from your network in the last minute. Please wait a moment and try again.'
          : res.status === 422 && config?.max_query_chars ? `Searches and answers are limited to ${config.max_query_chars} characters.`
          : `The search failed (server error ${res.status}). Please try again.`)
      }
      const data = await res.json()
      const moments = (data.results || [])
        .filter((r) => !r.is_null)
        .map(apiResultToMoment)
      const isNull = data.is_null || moments.length === 0
      setThread((prev) => prev.map((t) => t.id === id
        ? { ...t, phase: isNull ? 'null' : 'done', results: moments, featuredId: isNull ? null : moments[0]?.id,
            clarify: data.clarify || null, stageMs: data.stage_ms || null }
        : t))
    } catch (err) {
      setThread((prev) => prev.map((t) => t.id === id
        ? { ...t, phase: 'null', results: [], error: err instanceof TypeError ? 'The server could not be reached. Please try again.' : err.message }
        : t))
    }
  }, [authHeaders, config])

  const feature = useCallback((turnId, momentId) => {
    setThread((prev) => prev.map((t) => t.id === turnId ? { ...t, featuredId: momentId } : t))
  }, [])

  const newSearch = () => { setRoute('search'); setThread([]) }

  const recents = thread
    .filter((t) => t.phase !== 'searching')
    .map((t) => ({ id: t.id, query: t.query }))
    .reverse()

  const activeThreadId = thread.length ? thread[thread.length - 1].id : null

  return (
    <div style={{ display: 'flex', minHeight: '100vh', background: 'var(--bg-app)' }}>
      <Sidebar
        route={route}
        onRoute={setRoute}
        recents={recents}
        activeThreadId={activeThreadId}
        onNew={newSearch}
        onPick={() => setRoute('search')}
        corpusCount={corpusCount}
        canEdit={canEdit}
      />
      <main style={{ flex: 1, minWidth: 0 }}>
        {route === 'search' && (
          <ThreadView thread={thread} onSubmit={submit} onFeature={feature} corpusCount={corpusCount} canEdit={canEdit} maxChars={config?.max_query_chars || undefined} searchSeconds={config?.search_seconds} gpu={config?.gpu}
            onRefine={(turn, context, relation) => submit(turn.query, { context, relation })} />
        )}
        {canEdit && <div style={{ display: route === 'upload' ? 'block' : 'none', height: '100vh', overflowY: 'auto' }}>
          <UploadView
            files={uploadFiles}
            setFiles={setUploadFiles}
            uploads={uploadStates}
            setUploads={setUploadStates}
            abortControllers={uploadAbortControllers}
            onUploadComplete={() => fetchCorpus()}
            limits={config?.uploads}
            authToken={guestId.current}
          />
        </div>}
        <div style={{ display: route === 'corpus' ? 'block' : 'none', height: '100vh', overflowY: 'auto' }}>
          <CorpusView
            onRoute={setRoute}
            videos={corpusVideos}
            setVideos={setCorpusVideos}
            stats={corpusStats}
            loading={corpusLoading}
            error={corpusError}
            onRefresh={fetchCorpus}
            canEdit={canEdit}
            authToken={guestId.current}
          />
        </div>
      </main>
    </div>
  )
}
