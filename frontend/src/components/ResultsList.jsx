import './ResultsList.css'

function formatTime(seconds) {
  const m = Math.floor(seconds / 60)
  const s = Math.floor(seconds % 60)
  return `${m}:${s.toString().padStart(2, '0')}`
}

function ResultsList({ results, query, selectedId, onResultClick }) {
  if (results.is_null) {
    return (
      <div className="no-match">
        <div className="no-match-icon">&#10060;</div>
        <h3>No matching moment found</h3>
        <p>The query "{query}" doesn't match any moment in the video corpus.</p>
      </div>
    )
  }

  const moments = results.results.filter((r) => !r.is_null)

  return (
    <div className="results-list">
      <div className="results-header">
        <h3>{moments.length} result{moments.length !== 1 ? 's' : ''}</h3>
        <span className="results-query">for "{query}"</span>
      </div>

      <div className="results-items">
        {moments.map((result, idx) => (
          <button
            key={`${result.video_id}-${result.start_sec}-${idx}`}
            className={`result-card ${selectedId === result.event_id ? 'selected' : ''}`}
            onClick={() => onResultClick(result)}
          >
            <div className="result-rank">#{idx + 1}</div>

            <div className="result-body">
              <div className="result-video-id">{result.video_id || 'Unknown video'}</div>

              <div className="result-timestamp">
                <span className="timestamp-badge">
                  {formatTime(result.start_sec)} - {formatTime(result.end_sec)}
                </span>
                <span className="confidence-badge" data-level={
                  result.confidence > 0.7 ? 'high' :
                  result.confidence > 0.4 ? 'medium' : 'low'
                }>
                  {(result.confidence * 100).toFixed(0)}% match
                </span>
              </div>

              {result.caption && (
                <p className="result-caption">{result.caption}</p>
              )}
            </div>
          </button>
        ))}
      </div>
    </div>
  )
}

export default ResultsList
