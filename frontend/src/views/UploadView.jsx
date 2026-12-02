import { useState, useRef, useCallback } from 'react'
import { Button } from '../ds/Button'
import { IconButton } from '../ds/Button'
import { Badge } from '../ds/Badge'
import * as I from '../ds/Icons'

const ACCEPTED = ['video/mp4', 'video/quicktime', 'video/x-msvideo', 'video/webm', 'video/x-matroska']
const STEPS = ['Scene detect', 'Transcribe', 'Caption', 'Embed', 'Index']

function formatBytes(bytes) {
  if (bytes === 0) return '0 B'
  const k = 1024, sizes = ['B', 'KB', 'MB', 'GB']
  const i = Math.floor(Math.log(bytes) / Math.log(k))
  return `${(bytes / Math.pow(k, i)).toFixed(1)} ${sizes[i]}`
}

const STATUS_META = {
  initiating: { tone: 'neutral', label: 'Preparing…' },
  uploading:  { tone: 'mid', label: 'Uploading' },
  ingesting:  { tone: 'accent', label: 'Ingesting' },
  completed:  { tone: 'high', label: 'Indexed' },
  failed:     { tone: 'danger', label: 'Failed' },
  cancelled:  { tone: 'neutral', label: 'Cancelled' },
}

// files, uploads, abortControllers are lifted to App.jsx so state survives tab switches
let uploadModePromise = null
// "s3" (presigned multipart to S3) or "local" (self-hosted server stores the file); asked once.
function getUploadMode(authHeader) {
  if (!uploadModePromise) {
    uploadModePromise = fetch('/api/upload/mode', { headers: authHeader })
      .then((r) => (r.ok ? r.json() : { mode: 's3' }))
      .then((d) => d.mode || 's3')
      .catch(() => 's3')
  }
  return uploadModePromise
}

// XHR (not fetch) so we get upload progress events.
function uploadLocal(file, authHeader, ctrl, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', '/api/upload/local')
    Object.entries(authHeader).forEach(([k, v]) => xhr.setRequestHeader(k, v))
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(Math.round((e.loaded / e.total) * 100)) }
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try { resolve(JSON.parse(xhr.responseText).video_id) } catch (e) { reject(e) }
      } else {
        let detail = `Upload failed: ${xhr.status}`
        try { detail = JSON.parse(xhr.responseText).detail || detail } catch { /* not JSON */ }
        if (xhr.status === 429 && detail.startsWith('Upload failed')) detail = 'Too many uploads from your network; please try again later'
        reject(new Error(detail))
      }
    }
    xhr.onerror = () => reject(new Error('Upload failed: network error'))
    xhr.onabort = () => reject(new Error('Upload cancelled'))
    ctrl.signal.addEventListener('abort', () => xhr.abort())
    const form = new FormData()
    form.append('file', file)
    xhr.send(form)
  })
}

export default function UploadView({ files, setFiles, uploads, setUploads, abortControllers, onUploadComplete, authToken, limits }) {
  const [isDragging, setIsDragging] = useState(false)
  const fileInputRef = useRef(null)
  const folderInputRef = useRef(null)

  const setUpload = useCallback((filename, update) =>
    setUploads((prev) => ({ ...prev, [filename]: { ...prev[filename], ...update } })),
  [setUploads])

  const addFiles = useCallback((newFiles) => {
    const valid = Array.from(newFiles).filter(
      (f) => ACCEPTED.includes(f.type) || f.name.match(/\.(mp4|mov|avi|webm|mkv)$/i)
    )
    if (valid.length) setFiles((prev) => [...prev, ...valid])
  }, [setFiles])

  const uploadFile = useCallback(async (file) => {
    const ctrl = new AbortController()
    abortControllers.current[file.name] = ctrl
    setUpload(file.name, { status: 'initiating', progress: 0, videoId: null, error: null })
    const authHeader = authToken ? { Authorization: `Bearer ${authToken}` } : {}
    try {
      let video_id
      if ((await getUploadMode(authHeader)) === 'local') {
        // Self-hosted (Docker) mode: the API stores the file itself, no S3 needed.
        setUpload(file.name, { status: 'uploading' })
        video_id = await uploadLocal(file, authHeader, ctrl, (p) => setUpload(file.name, { progress: p }))
        setUpload(file.name, { videoId: video_id })
      } else {
        const initRes = await fetch('/api/upload/initiate', {
          method: 'POST', headers: { 'Content-Type': 'application/json', ...authHeader },
          body: JSON.stringify({ filename: file.name, content_type: file.type || 'video/mp4', file_size: file.size }),
          signal: ctrl.signal,
        })
        if (!initRes.ok) throw new Error(`Init failed: ${initRes.status}`)
        const init = await initRes.json()
        const { upload_id, s3_key, part_count, chunk_size } = init
        video_id = init.video_id
        setUpload(file.name, { status: 'uploading', videoId: video_id })
        const parts = []
        for (let partNum = 1; partNum <= part_count; partNum++) {
          if (ctrl.signal.aborted) throw new Error('Upload cancelled')
          const presignRes = await fetch('/api/upload/presign-part', {
            method: 'POST', headers: { 'Content-Type': 'application/json', ...authHeader },
            body: JSON.stringify({ upload_id, s3_key, part_number: partNum }), signal: ctrl.signal,
          })
          if (!presignRes.ok) throw new Error(`Presign failed for part ${partNum}`)
          const { url } = await presignRes.json()
          const start = (partNum - 1) * chunk_size
          const chunk = file.slice(start, Math.min(start + chunk_size, file.size))
          const uploadRes = await fetch(url, { method: 'PUT', body: chunk, signal: ctrl.signal })
          if (!uploadRes.ok) throw new Error(`Part ${partNum} upload failed`)
          parts.push({ ETag: uploadRes.headers.get('ETag'), PartNumber: partNum })
          setUpload(file.name, { progress: Math.round((partNum / part_count) * 100) })
        }
        const completeRes = await fetch('/api/upload/complete', {
          method: 'POST', headers: { 'Content-Type': 'application/json', ...authHeader },
          body: JSON.stringify({ upload_id, s3_key, video_id, parts }), signal: ctrl.signal,
        })
        if (!completeRes.ok) throw new Error('Complete upload failed')
      }
      setUpload(file.name, { status: 'ingesting', progress: 100 })
      for (let i = 0; i < 600; i++) {
        await new Promise((r) => setTimeout(r, 2000))
        try {
          const res = await fetch(`/api/upload/status/${video_id}`, { headers: authHeader })
          if (!res.ok) continue
          const data = await res.json()
          setUpload(file.name, { ingestMessage: data.message })
          if (data.status === 'completed') { setUpload(file.name, { status: 'completed' }); onUploadComplete?.(video_id); return }
          if (data.status === 'failed') { setUpload(file.name, { status: 'failed', error: data.message }); return }
        } catch { /* keep polling */ }
      }
      setUpload(file.name, { status: 'failed', error: 'Ingestion timed out' })
    } catch (err) {
      setUpload(file.name, err.name === 'AbortError' || err.message === 'Upload cancelled'
        ? { status: 'cancelled', error: 'Upload cancelled' }
        : { status: 'failed', error: err.message })
    } finally {
      delete abortControllers.current[file.name]
    }
  }, [setUpload, abortControllers, onUploadComplete, authToken])

  const uploadAll = useCallback(() => {
    files.forEach((f) => {
      if (!uploads[f.name] || uploads[f.name].status === 'failed') uploadFile(f)
    })
  }, [files, uploads, uploadFile])

  const hasToUpload = files.some((f) => !uploads[f.name] || uploads[f.name].status === 'failed')

  return (
    <div style={{ maxWidth: 720, margin: '0 auto', padding: '32px 28px 56px' }}>
      <div style={{ marginBottom: 22 }}>
        <h2 style={{ fontFamily: 'var(--font-display)', fontSize: 'var(--text-2xl)', fontWeight: 700, letterSpacing: 'var(--tracking-tight)', color: 'var(--text-strong)', margin: '0 0 6px' }}>Upload</h2>
        <p style={{ fontSize: 'var(--text-base)', color: 'var(--text-secondary)', lineHeight: 1.55, maxWidth: 560, margin: 0 }}>Add footage to the corpus. VCMR ingests each file automatically and makes its moments searchable when it finishes.</p>
        {limits && <p style={{ fontSize: 13, color: 'var(--text-muted)', lineHeight: 1.5, maxWidth: 560, margin: '8px 0 0' }}>Public demo: up to {limits.max_videos} videos. Your videos are sent to the Gemini API for captioning and stored on the demo server. Only this browser can find them, and you can delete them in the Corpus tab. Please do not upload sensitive footage.</p>}
      </div>

      <div
        style={{
          border: `1.5px dashed ${isDragging ? 'var(--coral-500)' : 'var(--border-strong)'}`,
          borderRadius: 'var(--radius-xl)', padding: '34px 24px', textAlign: 'center',
          background: isDragging ? 'var(--coral-tint)' : 'var(--surface-card)',
          display: 'flex', flexDirection: 'column', alignItems: 'center', cursor: 'pointer',
          transition: 'border-color var(--dur-base), background var(--dur-base)',
        }}
        onDragOver={(e) => { e.preventDefault(); setIsDragging(true) }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => { e.preventDefault(); setIsDragging(false); addFiles(e.dataTransfer.files) }}
        onClick={() => fileInputRef.current?.click()}
      >
        <input ref={fileInputRef} type="file" accept="video/*,.mp4,.mov,.avi,.webm,.mkv" multiple onChange={(e) => { addFiles(e.target.files); e.target.value = '' }} hidden />
        <input ref={folderInputRef} type="file" webkitdirectory="" multiple onChange={(e) => { addFiles(e.target.files); e.target.value = '' }} hidden />
        <div style={{ width: 52, height: 52, borderRadius: '50%', background: 'var(--surface-inset)', border: '1px solid var(--border-default)', display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--coral-on-light)', marginBottom: 13 }}>
          <I.UploadCloud size={26} />
        </div>
        <p style={{ fontSize: 'var(--text-md)', fontWeight: 500, color: 'var(--text-strong)', margin: '0 0 5px' }}>
          Drop videos here, or <span style={{ color: 'var(--coral-on-light)', fontWeight: 600 }}>browse files</span>
        </p>
        <p style={{ fontFamily: 'var(--font-mono)', fontSize: 12, color: 'var(--text-muted)', margin: '0 0 12px', letterSpacing: '0.02em' }}>MP4 · MOV · AVI · WebM · MKV — {limits ? `up to ${limits.max_mb} MB and ${limits.max_minutes} minutes` : 'any size'}</p>
        <button
          onClick={(e) => { e.stopPropagation(); folderInputRef.current?.click() }}
          style={{
            fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--text-secondary)',
            background: 'var(--surface-inset)', border: '1px solid var(--border-default)',
            borderRadius: 'var(--radius-sm)', padding: '5px 12px', cursor: 'pointer',
            letterSpacing: '0.04em',
          }}
        >
          or select a folder
        </button>
      </div>

      {/* pipeline steps */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 4, flexWrap: 'wrap', padding: '14px 2px 0', justifyContent: 'center' }}>
        {STEPS.map((s, i) => (
          <span key={s} style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--text-secondary)' }}>
              <span style={{ display: 'inline-flex', alignItems: 'center', justifyContent: 'center', width: 16, height: 16, borderRadius: '50%', background: 'var(--fill-subtle)', color: 'var(--text-muted)', fontSize: 9.5 }}>{i + 1}</span>
              {s}
            </span>
            {i < STEPS.length - 1 && <I.ChevronRight size={13} style={{ color: 'var(--text-muted)', margin: '0 2px' }} />}
          </span>
        ))}
      </div>

      {files.length > 0 && (
        <>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, margin: '34px 0 14px' }}>
            <h3 style={{ fontFamily: 'var(--font-display)', fontSize: 'var(--text-md)', fontWeight: 600, color: 'var(--text-strong)', margin: 0 }}>Ingestion queue</h3>
            <Badge tone="neutral">{files.length}</Badge>
            {hasToUpload && (
              <Button variant="primary" size="sm" style={{ marginLeft: 'auto' }} iconLeft={<I.Upload size={15} />} onClick={uploadAll}>Upload &amp; Ingest All</Button>
            )}
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            {files.map((file, idx) => {
              const state = uploads[file.name]
              const sm = STATUS_META[state?.status] || STATUS_META.uploading
              const done = state?.status === 'completed'
              return (
                <div key={`${file.name}-${idx}`} style={{ display: 'flex', alignItems: 'center', gap: 12, background: 'var(--surface-card)', border: '1px solid var(--border-default)', borderRadius: 'var(--radius-lg)', padding: 12 }}>
                  <div style={{ width: 38, height: 38, borderRadius: 'var(--radius-md)', background: 'var(--surface-inset)', border: '1px solid var(--border-subtle)', display: 'flex', alignItems: 'center', justifyContent: 'center', flex: 'none' }}>
                    {done ? <I.CircleCheck size={17} style={{ color: 'var(--match-high)' }} /> : <I.Film size={17} style={{ color: 'var(--text-muted)' }} />}
                  </div>
                  <div style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', gap: 6 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                      <span style={{ fontFamily: 'var(--font-mono)', fontSize: 13, color: 'var(--text-strong)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{file.name}</span>
                      <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--text-muted)', flex: 'none' }}>{formatBytes(file.size)}</span>
                      {state && <Badge tone={sm.tone} dot style={{ marginLeft: 'auto' }}>{sm.label}</Badge>}
                    </div>
                    {state && !done && (
                      <div style={{ height: 5, borderRadius: 999, background: 'var(--fill-subtle)', overflow: 'hidden' }}>
                        <div style={{ width: `${state.progress || 0}%`, height: '100%', borderRadius: 999, background: state.status === 'uploading' ? 'var(--match-mid)' : 'var(--coral-500)', transition: 'width var(--dur-slow)' }} />
                      </div>
                    )}
                    {state && (
                      <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--text-muted)' }}>
                        {state.status === 'initiating' && 'Preparing…'}
                        {state.status === 'uploading' && `Uploading ${state.progress}%`}
                        {state.status === 'ingesting' && (state.ingestMessage || 'Processing…')}
                        {state.status === 'completed' && 'Indexed · ready to search'}
                        {state.status === 'failed' && `Failed: ${state.error}`}
                        {state.status === 'cancelled' && 'Cancelled'}
                      </span>
                    )}
                  </div>
                  <IconButton label={done ? 'Remove' : state ? 'Cancel' : 'Remove'} variant="ghost" size="sm"
                    onClick={() => {
                      abortControllers.current[file.name]?.abort()
                      setFiles((p) => p.filter((_, i) => i !== idx))
                    }}>
                    {done ? <I.Trash size={15} /> : <I.X size={15} />}
                  </IconButton>
                </div>
              )
            })}
          </div>
        </>
      )}
    </div>
  )
}
