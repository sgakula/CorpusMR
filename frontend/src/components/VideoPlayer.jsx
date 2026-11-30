import { useRef, useEffect } from 'react'
import './VideoPlayer.css'

function formatTime(seconds) {
  const m = Math.floor(seconds / 60)
  const s = Math.floor(seconds % 60)
  return `${m}:${s.toString().padStart(2, '0')}`
}

function VideoPlayer({ result }) {
  const videoRef = useRef(null)

  useEffect(() => {
    if (videoRef.current && result) {
      videoRef.current.currentTime = result.start_sec
      videoRef.current.play().catch(() => {})
    }
  }, [result])

  const videoSrc = `/api/videos/${result.video_id}`

  return (
    <div className="video-player">
      <div className="player-header">
        <h3>{result.video_id}</h3>
        <span className="player-timestamp">
          {formatTime(result.start_sec)} - {formatTime(result.end_sec)}
        </span>
      </div>

      <div className="player-wrapper">
        <video
          ref={videoRef}
          className="player-video"
          controls
          src={videoSrc}
        >
          Your browser does not support the video tag.
        </video>
      </div>

      {result.caption && (
        <div className="player-caption">
          <span className="caption-label">Matched caption:</span>
          <p>{result.caption}</p>
        </div>
      )}

      <div className="player-meta">
        <div className="meta-item">
          <span className="meta-label">Confidence</span>
          <span className="meta-value">{(result.confidence * 100).toFixed(1)}%</span>
        </div>
        <div className="meta-item">
          <span className="meta-label">Duration</span>
          <span className="meta-value">{(result.end_sec - result.start_sec).toFixed(1)}s</span>
        </div>
      </div>
    </div>
  )
}

export default VideoPlayer
