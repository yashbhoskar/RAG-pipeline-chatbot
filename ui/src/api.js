const BASE = ''  // proxied via vite to localhost:8000

export async function createSession(userId = 'ui-user') {
  const r = await fetch(`${BASE}/sessions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ doc_ids: [], user_id: userId }),
  })
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

export async function uploadDocument(sessionId, file) {
  const fd = new FormData()
  fd.append('session_id', sessionId)
  fd.append('user_id', 'ui-user')
  fd.append('file', file)
  const r = await fetch(`${BASE}/documents`, { method: 'POST', body: fd })
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

export async function getDocStatus(docId) {
  const r = await fetch(`${BASE}/documents/${docId}/status`)
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

export async function getHistory(sessionId) {
  const r = await fetch(`${BASE}/sessions/${sessionId}/history`)
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

export async function getEval(turnId) {
  const r = await fetch(`${BASE}/eval/${turnId}`)
  if (!r.ok) return null
  return r.json()
}

// Non-streaming chat
export async function chatSync(sessionId, question) {
  const r = await fetch(`${BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sessionId, question, stream: false }),
  })
  if (!r.ok) {
    const err = await r.json().catch(() => ({ detail: r.statusText }))
    throw new Error(err.detail || r.statusText)
  }
  return r.json()
}

// Streaming chat — calls onToken(str) for each token, returns final {turn_id, citations}
export async function chatStream(sessionId, question, onToken) {
  const r = await fetch(`${BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sessionId, question, stream: true }),
  })
  if (!r.ok) {
    const err = await r.json().catch(() => ({ detail: r.statusText }))
    throw new Error(err.detail || r.statusText)
  }

  const reader = r.body.getReader()
  const decoder = new TextDecoder()
  let buf = ''
  let meta = null

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buf += decoder.decode(value, { stream: true })
    const lines = buf.split('\n')
    buf = lines.pop()
    for (const line of lines) {
      if (!line.startsWith('data: ')) continue
      const raw = line.slice(6)
      if (raw === '[DONE]') break
      try {
        const ev = JSON.parse(raw)
        if (ev.token) onToken(ev.token)
        if (ev.done) meta = ev
      } catch { /* ignore */ }
    }
  }
  return meta
}
