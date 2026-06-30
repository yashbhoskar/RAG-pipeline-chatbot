import { useState, useEffect } from 'react'
import { createSession } from './api'
import Upload from './components/Upload'
import Chat from './components/Chat'
import './App.css'

export default function App() {
  const [tab, setTab] = useState('upload')
  const [session, setSession] = useState(null)
  const [docs, setDocs] = useState([])
  const [streaming, setStreaming] = useState(true)
  const [initError, setInitError] = useState('')

  useEffect(() => {
    createSession('ui-user')
      .then(setSession)
      .catch(e => setInitError(e.message))
  }, [])

  if (initError) {
    return (
      <div className="center-screen">
        <div className="error-box">
          <strong>Cannot reach API</strong>
          <p>{initError}</p>
          <p style={{ fontSize: 12, marginTop: 8, color: '#6b7280' }}>
            Make sure DocuGPT is running on <code>localhost:8000</code>
          </p>
        </div>
      </div>
    )
  }

  if (!session) {
    return (
      <div className="center-screen">
        <div className="spinner" />
        <span style={{ marginTop: 12, color: '#6b7280' }}>Connecting…</span>
      </div>
    )
  }

  return (
    <div className="shell">
      {/* Header */}
      <header className="header">
        <div className="header-left">
          <span className="logo">⚡ DocuGPT</span>
          <span className="session-pill" title={session.session_id}>
            Session {session.session_id.slice(0, 8)}
          </span>
        </div>
        <div className="header-right">
          <span className="status-dot" />
          <span style={{ fontSize: 12, color: '#6b7280' }}>API connected</span>
        </div>
      </header>

      {/* Tabs */}
      <nav className="tabs">
        {['upload', 'chat'].map(t => (
          <button
            key={t}
            className={`tab-btn ${tab === t ? 'active' : ''}`}
            onClick={() => setTab(t)}
          >
            {t === 'upload' ? `📂 Documents${docs.length ? ` (${docs.length})` : ''}` : '💬 Chat'}
          </button>
        ))}
        {docs.filter(d => d.status === 'ready').length > 0 && tab === 'upload' && (
          <button
            className="tab-btn cta"
            onClick={() => setTab('chat')}
            style={{ marginLeft: 'auto' }}
          >
            Start chatting →
          </button>
        )}
      </nav>

      {/* Body */}
      <main className="body">
        {tab === 'upload' && (
          <Upload sessionId={session.session_id} docs={docs} setDocs={setDocs} />
        )}
        {tab === 'chat' && (
          <Chat
            sessionId={session.session_id}
            docs={docs}
            streaming={streaming}
            setStreaming={setStreaming}
          />
        )}
      </main>
    </div>
  )
}
