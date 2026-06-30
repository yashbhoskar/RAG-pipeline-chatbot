import { useState, useRef, useEffect } from 'react'
import { chatStream, chatSync, getEval } from '../api'

function Citation({ c, index }) {
  const [open, setOpen] = useState(false)
  return (
    <button
      onClick={() => setOpen(o => !o)}
      style={{
        display: 'inline-block', fontSize: 11, padding: '1px 6px',
        background: '#eef2ff', border: '1px solid #c7d2fe', borderRadius: 10,
        color: '#4f46e5', cursor: 'pointer', marginRight: 4, marginTop: 4,
      }}
    >
      [{index + 1}] p.{c.page_num}
      {open && (
        <span style={{
          display: 'block', marginTop: 4, padding: 6, background: '#f5f3ff',
          borderRadius: 6, color: '#374151', fontSize: 11, textAlign: 'left',
          maxWidth: 280, whiteSpace: 'normal', fontWeight: 400,
        }}>
          {c.excerpt}
        </span>
      )}
    </button>
  )
}

function EvalBadge({ turnId }) {
  const [metrics, setMetrics] = useState(null)
  const [loading, setLoading] = useState(false)

  const load = async () => {
    setLoading(true)
    const m = await getEval(turnId)
    setMetrics(m)
    setLoading(false)
  }

  if (metrics) {
    const items = [
      ['Faith', metrics.faithfulness],
      ['Rel', metrics.answer_relevancy],
      ['P@k', metrics.precision_at_k],
    ].filter(([, v]) => v != null)

    return (
      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 6 }}>
        {items.map(([label, val]) => (
          <span key={label} style={{
            fontSize: 10, padding: '1px 6px', borderRadius: 10,
            background: '#f0fdf4', border: '1px solid #bbf7d0', color: '#166534',
          }}>
            {label}: {(val * 100).toFixed(0)}%
          </span>
        ))}
      </div>
    )
  }

  return (
    <button onClick={load} disabled={loading} style={{
      fontSize: 10, marginTop: 6, padding: '1px 6px', borderRadius: 10,
      background: 'none', border: '1px solid #e5e7eb', color: '#9ca3af',
      cursor: 'pointer',
    }}>
      {loading ? 'loading…' : '📊 eval'}
    </button>
  )
}

function Message({ msg }) {
  const isUser = msg.role === 'user'
  return (
    <div style={{
      display: 'flex', justifyContent: isUser ? 'flex-end' : 'flex-start',
      marginBottom: 12, gap: 8, alignItems: 'flex-start',
    }}>
      {!isUser && (
        <div style={{
          width: 28, height: 28, borderRadius: '50%', background: '#6366f1',
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          fontSize: 13, flexShrink: 0, color: '#fff',
        }}>G</div>
      )}
      <div style={{ maxWidth: '72%' }}>
        <div style={{
          padding: '10px 14px', borderRadius: isUser ? '14px 14px 4px 14px' : '14px 14px 14px 4px',
          background: isUser ? '#6366f1' : '#fff',
          color: isUser ? '#fff' : '#1a1a1a',
          border: isUser ? 'none' : '1px solid #e5e7eb',
          lineHeight: 1.5, whiteSpace: 'pre-wrap', wordBreak: 'break-word',
        }}>
          {msg.content}
          {msg.streaming && <span style={{ opacity: 0.5 }}>▌</span>}
        </div>
        {!isUser && msg.citations?.length > 0 && (
          <div style={{ marginTop: 4 }}>
            {msg.citations.map((c, i) => <Citation key={i} c={c} index={i} />)}
          </div>
        )}
        {!isUser && msg.turn_id && <EvalBadge turnId={msg.turn_id} />}
      </div>
      {isUser && (
        <div style={{
          width: 28, height: 28, borderRadius: '50%', background: '#e5e7eb',
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          fontSize: 13, flexShrink: 0,
        }}>U</div>
      )}
    </div>
  )
}

export default function Chat({ sessionId, docs, streaming, setStreaming }) {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const bottomRef = useRef()

  const readyDocs = docs.filter(d => d.status === 'ready')

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const send = async () => {
    if (!input.trim() || busy) return
    const question = input.trim()
    setInput('')
    setError('')
    setBusy(true)

    setMessages(prev => [...prev, { role: 'user', content: question }])

    if (streaming) {
      const placeholder = { role: 'assistant', content: '', streaming: true }
      setMessages(prev => [...prev, placeholder])

      try {
        const meta = await chatStream(sessionId, question, (token) => {
          setMessages(prev => {
            const last = [...prev]
            last[last.length - 1] = { ...last[last.length - 1], content: last[last.length - 1].content + token }
            return last
          })
        })
        setMessages(prev => {
          const last = [...prev]
          last[last.length - 1] = {
            ...last[last.length - 1],
            streaming: false,
            citations: meta?.citations || [],
            turn_id: meta?.turn_id,
          }
          return last
        })
      } catch (e) {
        setMessages(prev => prev.slice(0, -1))
        setError(e.message)
      }
    } else {
      try {
        const res = await chatSync(sessionId, question)
        setMessages(prev => [...prev, {
          role: 'assistant',
          content: res.answer,
          citations: res.citations || [],
          turn_id: res.turn_id,
        }])
      } catch (e) {
        setError(e.message)
      }
    }
    setBusy(false)
  }

  const onKey = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send() }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%' }}>
      {/* Status bar */}
      <div style={{
        padding: '6px 16px', background: '#f9fafb', borderBottom: '1px solid #e5e7eb',
        display: 'flex', alignItems: 'center', gap: 12, fontSize: 12, color: '#6b7280',
      }}>
        <span>
          {readyDocs.length === 0
            ? '⚠ Upload and index a document first'
            : `✓ ${readyDocs.length} doc${readyDocs.length > 1 ? 's' : ''} ready`}
        </span>
        <label style={{ display: 'flex', alignItems: 'center', gap: 4, marginLeft: 'auto', cursor: 'pointer' }}>
          <input
            type="checkbox" checked={streaming}
            onChange={e => setStreaming(e.target.checked)}
            style={{ accentColor: '#6366f1' }}
          />
          Stream
        </label>
      </div>

      {/* Messages */}
      <div style={{ flex: 1, overflowY: 'auto', padding: '16px 20px' }}>
        {messages.length === 0 && (
          <div style={{ textAlign: 'center', color: '#9ca3af', marginTop: 40 }}>
            <div style={{ fontSize: 32, marginBottom: 8 }}>💬</div>
            <div>Ask anything about your uploaded documents</div>
          </div>
        )}
        {messages.map((m, i) => <Message key={i} msg={m} />)}
        {error && (
          <div style={{
            margin: '8px 0', padding: '8px 12px', background: '#fef2f2',
            border: '1px solid #fecaca', borderRadius: 6, color: '#dc2626', fontSize: 13,
          }}>
            {error}
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      {/* Input */}
      <div style={{ padding: 16, borderTop: '1px solid #e5e7eb', background: '#fff' }}>
        <div style={{ display: 'flex', gap: 8 }}>
          <textarea
            value={input}
            onChange={e => setInput(e.target.value)}
            onKeyDown={onKey}
            placeholder="Ask about your document… (Enter to send)"
            disabled={busy || readyDocs.length === 0}
            rows={2}
            style={{
              flex: 1, resize: 'none', padding: '10px 12px',
              border: '1px solid #e5e7eb', borderRadius: 8,
              fontSize: 14, outline: 'none', lineHeight: 1.4,
              background: readyDocs.length === 0 ? '#f9fafb' : '#fff',
            }}
          />
          <button
            onClick={send}
            disabled={busy || !input.trim() || readyDocs.length === 0}
            style={{
              padding: '0 20px', background: '#6366f1', color: '#fff',
              border: 'none', borderRadius: 8, cursor: 'pointer',
              fontSize: 14, fontWeight: 500, opacity: (busy || !input.trim()) ? 0.5 : 1,
              transition: 'opacity 0.15s',
            }}
          >
            {busy ? '…' : '↑'}
          </button>
        </div>
        <div style={{ fontSize: 11, color: '#9ca3af', marginTop: 6 }}>
          Shift+Enter for new line · answers grounded in uploaded documents only
        </div>
      </div>
    </div>
  )
}
