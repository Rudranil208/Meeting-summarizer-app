import { useState } from 'react'

const API_URL = 'http://127.0.0.1:8000/summarize'
const ACCEPTED_TYPES = '.mp3,.wav,.m4a,.ogg,audio/mpeg,audio/wav,audio/mp4,audio/ogg'

export default function App() {
  const [file, setFile] = useState(null)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [isLoading, setIsLoading] = useState(false)

  function selectFile(event) {
    setFile(event.target.files?.[0] ?? null)
    setResult(null)
    setError('')
  }

  async function handleSubmit(event) {
    event.preventDefault()
    if (!file) {
      setError('Choose an MP3, WAV, M4A, or OGG audio file first.')
      return
    }

    setIsLoading(true)
    setError('')
    setResult(null)
    const formData = new FormData()
    formData.append('file', file)

    try {
      const response = await fetch(API_URL, { method: 'POST', body: formData })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'The audio could not be processed.')
      setResult(data)
    } catch (requestError) {
      setError(requestError.message || 'Could not connect to the backend.')
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <main className="page">
      <section className="card" aria-labelledby="page-title">
        <p className="eyebrow">Runs entirely on your computer</p>
        <h1 id="page-title">Meeting Audio Summarizer</h1>
        <p className="intro">Upload a short recording to transcribe it with Whisper and summarize it with BART.</p>

        <form onSubmit={handleSubmit}>
          <label className="file-picker">
            <span>Select audio</span>
            <input type="file" accept={ACCEPTED_TYPES} onChange={selectFile} disabled={isLoading} />
          </label>
          <p className="filename">{file ? file.name : 'No file selected'}</p>
          <button type="submit" disabled={isLoading}>
            {isLoading ? 'Transcribing and summarizing…' : 'Summarize'}
          </button>
        </form>

        {error && <p className="error" role="alert">{error}</p>}
        {result && (
          <section className="results" aria-live="polite">
            <article>
              <h2>Summary</h2>
              <p>{result.summary}</p>
            </article>
            <article>
              <h2>Action items</h2>
              <InsightList items={result.insights?.action_items} emptyText="No explicit action items were found." />
            </article>
            <article>
              <h2>Decisions</h2>
              <InsightList items={result.insights?.decisions} emptyText="No explicit decisions were found." />
            </article>
            <article>
              <h2>Risks and blockers</h2>
              <InsightList items={result.insights?.risks_and_blockers} emptyText="No explicit risks or blockers were found." />
            </article>
            <article>
              <h2>Transcript</h2>
              <p>{result.transcript}</p>
            </article>
          </section>
        )}
      </section>
    </main>
  )
}

function InsightList({ items, emptyText }) {
  if (!items?.length) return <p className="empty-insight">{emptyText}</p>
  return <ul>{items.map((item) => <li key={item}>{item}</li>)}</ul>
}
