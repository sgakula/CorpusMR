import { useState, useRef, useCallback } from 'react'
import './VideoUpload.css'

const ACCEPTED_TYPES = ['video/mp4', 'video/quicktime', 'video/x-msvideo', 'video/webm', 'video/x-matroska']

function formatBytes(bytes) {
  if (bytes === 0) return '0 B'
  const k = 1024
  const sizes = ['B', 'KB', 'MB', 'GB']
  const i = Math.floor(Math.log(bytes) / Math.log(k))
  return `${(bytes / Math.pow(k, i)).toFixed(1)} ${sizes[i]}`
}

function VideoUpload({ onUploadComplete }) {
  const [dragOver, setDragOver] = useState(false)
  const [files, setFiles] = useState([])
  const [uploads, setUploads] = useState({})
  const fileInputRef = useRef(null)
  const abortControllers = useRef({})

  const addFiles = useCallback((newFiles) => {
    const valid = Array.from(newFiles).filter(
      (f) => ACCEPTED_TYPES.includes(f.type) || f.name.match(/\.(mp4|mov|avi|webm|mkv)$/i)
    )
    if (valid.length === 0) return
    setFiles((prev) => [...prev, ...valid])
  }, [])

  const handleDrop = useCallback((e) => {
    e.preventDefault()
    setDragOver(false)
    addFiles(e.dataTransfer.files)
  }, [addFiles])

  const handleDragOver = useCallback((e) => {
    e.preventDefault()
    setDragOver(true)
  }, [])

  const handleDragLeave = useCallback(() => setDragOver(false), [])

  const handleFileSelect = useCallback((e) => {
    addFiles(e.target.files)
    e.target.value = ''
  }, [addFiles])

  const removeFile = useCallback((idx) => {
    setFiles((prev) => prev.filter((_, i) => i !== idx))
  }, [])

  const updateUploadState = (filename, update) => {
    setUploads((prev) => ({
      ...prev,
      [filename]: { ...prev[filename], ...update },
    }))
  }

  const uploadFile = async (file) => {
    const controller = new AbortController()
    abortControllers.current[file.name] = controller

    updateUploadState(file.name, {
      status: 'initiating',
      progress: 0,
      videoId: null,
      error: null,
    })

    try {
      // 1. Initiate multipart upload
      const initRes = await fetch('/api/upload/initiate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          filename: file.name,
          content_type: file.type || 'video/mp4',
          file_size: file.size,
        }),
        signal: controller.signal,
      })

      if (!initRes.ok) throw new Error(`Init failed: ${initRes.status}`)
      const { upload_id, video_id, s3_key, part_count, chunk_size } = await initRes.json()

      updateUploadState(file.name, { status: 'uploading', videoId: video_id })

      // 2. Upload each part via presigned URL
      const parts = []

      for (let partNum = 1; partNum <= part_count; partNum++) {
        if (controller.signal.aborted) throw new Error('Upload cancelled')

        // Get presigned URL for this part
        const presignRes = await fetch('/api/upload/presign-part', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            upload_id,
            s3_key,
            part_number: partNum,
          }),
          signal: controller.signal,
        })

        if (!presignRes.ok) throw new Error(`Presign failed for part ${partNum}`)
        const { url } = await presignRes.json()

        // Slice the chunk from the file
        const start = (partNum - 1) * chunk_size
        const end = Math.min(start + chunk_size, file.size)
        const chunk = file.slice(start, end)

        // Upload directly to S3
        const uploadRes = await fetch(url, {
          method: 'PUT',
          body: chunk,
          signal: controller.signal,
        })

        if (!uploadRes.ok) throw new Error(`Part ${partNum} upload failed`)

        const etag = uploadRes.headers.get('ETag')
        parts.push({ ETag: etag, PartNumber: partNum })

        const progress = Math.round((partNum / part_count) * 100)
        updateUploadState(file.name, { progress })
      }

      // 3. Complete multipart upload
      const completeRes = await fetch('/api/upload/complete', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ upload_id, s3_key, video_id, parts }),
        signal: controller.signal,
      })

      if (!completeRes.ok) throw new Error('Complete upload failed')

      // Upload complete — ingestion starts automatically on the backend
      updateUploadState(file.name, { status: 'ingesting', progress: 100 })

      // Poll ingestion status until done
      await pollIngestionStatus(file.name, video_id)

    } catch (err) {
      if (err.name === 'AbortError' || err.message === 'Upload cancelled') {
        updateUploadState(file.name, { status: 'cancelled', error: 'Upload cancelled' })
      } else {
        updateUploadState(file.name, { status: 'failed', error: err.message })
      }
    } finally {
      delete abortControllers.current[file.name]
    }
  }

  const pollIngestionStatus = async (filename, videoId) => {
    const maxAttempts = 600 // 10 minutes at 1s intervals
    for (let i = 0; i < maxAttempts; i++) {
      await new Promise((r) => setTimeout(r, 2000))

      try {
        const res = await fetch(`/api/upload/status/${videoId}`)
        if (!res.ok) continue
        const data = await res.json()

        updateUploadState(filename, { ingestMessage: data.message })

        if (data.status === 'completed') {
          updateUploadState(filename, { status: 'completed' })
          onUploadComplete?.(videoId)
          return
        }
        if (data.status === 'failed') {
          updateUploadState(filename, { status: 'failed', error: data.message })
          return
        }
      } catch {
        // keep polling
      }
    }
    updateUploadState(filename, { status: 'failed', error: 'Ingestion timed out' })
  }

  const cancelUpload = (filename) => {
    abortControllers.current[filename]?.abort()
  }

  const uploadAll = () => {
    files.forEach((file) => {
      if (!uploads[file.name] || uploads[file.name].status === 'failed') {
        uploadFile(file)
      }
    })
  }

  const hasFilesToUpload = files.some(
    (f) => !uploads[f.name] || uploads[f.name].status === 'failed'
  )

  return (
    <div className="upload-section">
      <div
        className={`drop-zone ${dragOver ? 'drag-over' : ''}`}
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onClick={() => fileInputRef.current?.click()}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="video/*,.mp4,.mov,.avi,.webm,.mkv"
          multiple
          onChange={handleFileSelect}
          hidden
        />
        <div className="drop-zone-content">
          <div className="drop-icon">&#128249;</div>
          <p className="drop-title">Drop videos here or click to browse</p>
          <p className="drop-hint">MP4, MOV, AVI, WebM, MKV &mdash; any size</p>
        </div>
      </div>

      {files.length > 0 && (
        <div className="upload-list">
          <div className="upload-list-header">
            <h4>{files.length} video{files.length !== 1 ? 's' : ''} selected</h4>
            {hasFilesToUpload && (
              <button className="upload-all-btn" onClick={uploadAll}>
                Upload &amp; Ingest All
              </button>
            )}
          </div>

          {files.map((file, idx) => {
            const state = uploads[file.name]
            return (
              <div key={`${file.name}-${idx}`} className="upload-item">
                <div className="upload-item-info">
                  <span className="upload-filename">{file.name}</span>
                  <span className="upload-filesize">{formatBytes(file.size)}</span>
                </div>

                {state && (
                  <div className="upload-progress-section">
                    <div className="progress-bar-track">
                      <div
                        className={`progress-bar-fill status-${state.status}`}
                        style={{ width: `${state.progress || 0}%` }}
                      />
                    </div>

                    <div className="upload-status-row">
                      <span className={`status-label status-${state.status}`}>
                        {state.status === 'initiating' && 'Preparing...'}
                        {state.status === 'uploading' && `Uploading ${state.progress}%`}
                        {state.status === 'uploaded' && 'Upload complete'}
                        {state.status === 'ingesting' && (state.ingestMessage || 'Processing...')}
                        {state.status === 'completed' && 'Ready to search'}
                        {state.status === 'failed' && `Failed: ${state.error}`}
                        {state.status === 'cancelled' && 'Cancelled'}
                      </span>

                      {(state.status === 'uploading' || state.status === 'initiating') && (
                        <button
                          className="cancel-btn"
                          onClick={() => cancelUpload(file.name)}
                        >
                          Cancel
                        </button>
                      )}
                    </div>
                  </div>
                )}

                {!state && (
                  <button className="remove-btn" onClick={() => removeFile(idx)}>
                    &#10005;
                  </button>
                )}
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

export default VideoUpload
