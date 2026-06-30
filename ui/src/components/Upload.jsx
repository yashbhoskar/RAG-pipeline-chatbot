import { useState, useRef } from 'react'
import { uploadDocument, getDocStatus } from '../api'

const STATUS_COLOR = { processing: '#f59e0b', ready: '#10b981', failed: '#ef4444' }
const STATUS_LABEL = { processing: '⏳ Indexing…', ready: '✓ Ready', failed: '✗ Failed' }

function DocRow({ doc }) {
  return (
    <div style={{
      display: 'flex', alignItems: 'center', gap: 10,
      padding: '8px 12px', background: '#fff', borderRadius: 6,
      border: '1px solid #e5e7eb', marginBottom: 6,
    }}>
      <span style={{ fontSize: 18 }}>📄</span>
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ fontWeight: 500, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
          {doc.filename}
        </div>
        <div style={{ fontSize: 11, color: '#6b7280', marginTop: 2 }}>
          {doc.doc_id.slice(0, 8)}…
          {doc.page_count ? ` · ${doc.page_count} pages` : ''}
        </div>
      </div>
      <span style={{
        fontSize: 11, fontWeight: 600, color: STATUS_COLOR[doc.status] || '#6b7280',
        background: `${STATUS_COLOR[doc.status]}18` || '#f3f4f6',
        padding: '2px 8px', borderRadius: 12,
      }}>
        {STATUS_LABEL[doc.status] || doc.status}
      </span>
    </div>
  )
}

export default function Upload({ sessionId, docs, setDocs }) {
  const [dragging, setDragging] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState('')
  const inputRef = useRef()

  const pollStatus = (doc) => {
    const interval = setInterval(async () => {
      try {
        const updated = await getDocStatus(doc.doc_id)
        setDocs(prev => prev.map(d => d.doc_id === doc.doc_id ? { ...d, ...updated } : d))
        if (updated.status !== 'processing') clearInterval(interval)
      } catch { clearInterval(interval) }
    }, 3000)
  }

  const handleFiles = async (files) => {
    const pdfs = Array.from(files).filter(f => f.name.endsWith('.pdf'))
    if (!pdfs.length) { setError('Only PDF files are accepted.'); return }
    setError('')
    setUploading(true)
    for (const file of pdfs) {
      try {
        const res = await uploadDocument(sessionId, file)
        const doc = { ...res, filename: file.name, page_count: null }
        setDocs(prev => [...prev, doc])
        pollStatus(doc)
      } catch (e) {
        setError(e.message)
      }
    }
    setUploading(false)
  }

  const onDrop = (e) => {
    e.preventDefault(); setDragging(false)
    handleFiles(e.dataTransfer.files)
  }

  return (
    <div style={{ padding: 24, display: 'flex', flexDirection: 'column', gap: 16, height: '100%', overflowY: 'auto' }}>
      {/* Drop zone */}
      <div
        onClick={() => inputRef.current.click()}
        onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        style={{
          border: `2px dashed ${dragging ? '#6366f1' : '#d1d5db'}`,
          borderRadius: 10, padding: '36px 24px', textAlign: 'center',
          cursor: 'pointer', background: dragging ? '#eef2ff' : '#fff',
          transition: 'all 0.15s',
        }}
      >
        <div style={{ fontSize: 32, marginBottom: 8 }}>📂</div>
        <div style={{ fontWeight: 500, color: '#374151' }}>
          {uploading ? 'Uploading…' : 'Drop PDF files here or click to browse'}
        </div>
        <div style={{ fontSize: 12, color: '#9ca3af', marginTop: 4 }}>PDF only · native + scanned</div>
        <input
          ref={inputRef} type="file" accept=".pdf" multiple hidden
          onChange={e => handleFiles(e.target.files)}
        />
      </div>

      {error && (
        <div style={{ padding: '8px 12px', background: '#fef2f2', border: '1px solid #fecaca', borderRadius: 6, color: '#dc2626', fontSize: 13 }}>
          {error}
        </div>
      )}

      {/* Document list */}
      {docs.length > 0 && (
        <div>
          <div style={{ fontWeight: 600, fontSize: 12, color: '#6b7280', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: 8 }}>
            Documents ({docs.length})
          </div>
          {docs.map(doc => <DocRow key={doc.doc_id} doc={doc} />)}
        </div>
      )}

      {docs.length === 0 && !uploading && (
        <div style={{ textAlign: 'center', color: '#9ca3af', fontSize: 13, marginTop: 12 }}>
          No documents yet. Upload a PDF to start.
        </div>
      )}
    </div>
  )
}
