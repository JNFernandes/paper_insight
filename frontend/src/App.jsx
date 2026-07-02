import { useState, useRef, useEffect, useCallback } from 'react'

// ── Markdown renderer ─────────────────────────────────────────────────────────

function escHtml(s) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
}

function CodeBlock({ lang, code }) {
  const [copied, setCopied] = useState(false)
  const ref = useRef()

  useEffect(() => {
    if (window.hljs && ref.current) window.hljs.highlightElement(ref.current)
  }, [code])

  function copy() {
    navigator.clipboard.writeText(code).then(() => {
      setCopied(true); setTimeout(() => setCopied(false), 1500)
    })
  }

  function download() {
    const ext  = lang === 'bash' ? 'sh' : lang === 'python' ? 'py' : 'txt'
    const blob = new Blob([code], { type: 'text/plain' })
    const url  = URL.createObjectURL(blob)
    const a    = document.createElement('a')
    a.href = url; a.download = `code.${ext}`; a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="code-block-wrap">
      <div className="code-block-header">
        <span className="code-lang">{lang || 'code'}</span>
        <div style={{ display: 'flex', gap: 6 }}>
          <button className="code-copy-btn" onClick={download}>↓</button>
          <button className="code-copy-btn" onClick={copy}>{copied ? '✓' : 'Copy'}</button>
        </div>
      </div>
      <pre><code ref={ref} className={`language-${lang || 'plaintext'}`}>{code}</code></pre>
    </div>
  )
}

function MarkdownBlock({ content }) {
  if (!content) return null
  const md = content.replace(/\r\n/g, '\n').replace(/\r/g, '\n')

  const segments = []
  let last = 0
  const re = /```(\w*)\n?([\s\S]*?)```/g
  let match
  while ((match = re.exec(md)) !== null) {
    if (match.index > last) segments.push({ type: 'text', content: md.slice(last, match.index) })
    segments.push({ type: 'code', lang: match[1] || 'plaintext', code: match[2].trim() })
    last = match.index + match[0].length
  }
  if (last < md.length) segments.push({ type: 'text', content: md.slice(last) })

  return (
    <div>
      {segments.map((seg, i) =>
        seg.type === 'code'
          ? <CodeBlock key={i} lang={seg.lang} code={seg.code} />
          : <div key={i} className="report-content"
              dangerouslySetInnerHTML={{ __html: renderText(seg.content) }}/>
      )}
    </div>
  )
}

function renderText(md) {
  if (!md) return ''
  return md
    .replace(/^### (.+)$/gm, '<h3>$1</h3>')
    .replace(/^## (.+)$/gm,  '<h2>$1</h2>')
    .replace(/^# (.+)$/gm,   '<h1>$1</h1>')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/^---$/gm, '<hr/>')
    .replace(/^- (.+)$/gm, '<li>$1</li>')
    .replace(/(<li>.*?<\/li>\n?)+/gs, s => `<ul>${s}</ul>`)
    .replace(/`([^`\n]+)`/g, '<code>$1</code>')
    .replace(/\n\n+/g, '</p><p>')
    .replace(/^(?!<[hpuol])(.+)/gm, '$1')
}

// ── Spinner ───────────────────────────────────────────────────────────────────

function Spinner({ size = 14 }) {
  return (
    <svg className="spinning" width={size} height={size} viewBox="0 0 24 24"
      fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
      <path d="M21 12a9 9 0 1 1-6.219-8.56"/>
    </svg>
  )
}

// ── Report card (appears as a chat message) ───────────────────────────────────

function ReportCard({ report, paperName, paperType }) {
  const [openSections, setOpenSections] = useState({ 0: true, 1: true, 2: true })

  // parse sections
  const sections = []
  const lines = report.split('\n')
  let current = { title: null, lines: [] }
  for (const line of lines) {
    if (line.startsWith('## ')) {
      if (current.lines.length) sections.push({ ...current })
      current = { title: line.replace('## ', ''), lines: [] }
    } else if (line !== '---') {
      current.lines.push(line)
    }
  }
  if (current.lines.length) sections.push({ ...current })

  function toggle(i) {
    setOpenSections(s => ({ ...s, [i]: !s[i] }))
  }

  function downloadMd() {
    const blob = new Blob([report], { type: 'text/markdown' })
    const url  = URL.createObjectURL(blob)
    const a    = document.createElement('a')
    a.href     = url
    a.download = `${paperName}.md`
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="report-card animate-slide">
      <div className="report-card-header">
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span style={{ fontSize: 14, fontWeight: 500 }}>{paperName}</span>
          {paperType && (
            <span className={`badge badge-${paperType}`}>{paperType}</span>
          )}
        </div>
        <button className="btn-ghost" onClick={downloadMd}>
          ↓ {paperName}.md
        </button>
      </div>

      {sections.map((s, i) => {
        const isOpen    = openSections[i] !== false
        const isRaw     = s.title?.toLowerCase().includes('replication')
        const content   = s.lines.join('\n').trim()
        if (!content) return null
        return (
          <div key={i} className="report-section">
            <div className="report-section-header" onClick={() => toggle(i)}>
              <span style={{ fontSize: 12, fontWeight: 500, color: '#374151' }}>
                {s.title || 'Section'}
              </span>
              <span style={{ fontSize: 11, color: '#9ca3a0' }}>{isOpen ? '↑' : '↓'}</span>
            </div>
            {isOpen && (
              <div className="report-section-body">
                {isRaw ? (
                  <pre style={{
                    fontFamily: "'JetBrains Mono', monospace",
                    fontSize: 11, lineHeight: 1.7, color: '#e2e8f0',
                    background: '#1a1d27', padding: 14, borderRadius: 8,
                    overflowX: 'auto', whiteSpace: 'pre-wrap', wordBreak: 'break-word',
                    margin: 0,
                  }}>{content}</pre>
                ) : (
                  <MarkdownBlock content={content} />
                )}
              </div>
            )}
          </div>
        )
      })}
    </div>
  )
}

// ── Progress bubble ───────────────────────────────────────────────────────────

function ProgressBubble({ events }) {
  return (
    <div className="chat-bubble assistant animate-fade">
      <div className="bubble-content">
        {events.map((e, i) => (
          <div key={i} style={{ display: 'flex', gap: 8, alignItems: 'flex-start',
            fontSize: 12, color: e.status === 'error' ? '#dc2626' :
              e.status === 'running' ? '#9ca3a0' : '#374151',
            marginBottom: 3 }}>
            <span style={{ flexShrink: 0, width: 14, textAlign: 'center' }}>
              {e.status === 'ok'      ? '✓' :
               e.status === 'error'   ? '✗' :
               e.status === 'running' ? <Spinner size={11}/> : '·'}
            </span>
            <span>{e.message}</span>
          </div>
        ))}
      </div>
    </div>
  )
}

// ── Chat input bar ────────────────────────────────────────────────────────────

function ChatInput({ onSend, onFile, loading }) {
  const [text,     setText]     = useState('')
  const [dragOver, setDragOver] = useState(false)
  const inputRef  = useRef()
  const fileRef   = useRef()

  function handleKey(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      submit()
    }
  }

  function submit() {
    const t = text.trim()
    if (!t || loading) return
    onSend(t)
    setText('')
  }

  function handleDrop(e) {
    e.preventDefault(); setDragOver(false)
    const f = e.dataTransfer.files[0]
    if (f?.name.endsWith('.pdf')) onFile(f)
  }

  function handleFile(e) {
    const f = e.target.files[0]
    if (f) { onFile(f); e.target.value = '' }
  }

  // detect if text contains a URL
  const hasUrl = /https?:\/\/\S+/.test(text)

  return (
    <div
      className={`chat-input-wrap ${dragOver ? 'drag-over' : ''}`}
      onDragOver={e => { e.preventDefault(); setDragOver(true) }}
      onDragLeave={() => setDragOver(false)}
      onDrop={handleDrop}
    >
      <input ref={fileRef} type="file" accept=".pdf" style={{ display: 'none' }}
        onChange={handleFile}/>

      <button
        onClick={() => fileRef.current?.click()}
        disabled={loading}
        style={{
          background: 'none', border: 'none', cursor: 'pointer',
          padding: '0 8px', color: '#9ca3a0', fontSize: 18, flexShrink: 0,
        }}
        title="Upload PDF"
      >
        📄
      </button>

      <textarea
        ref={inputRef}
        className="chat-textarea"
        value={text}
        onChange={e => setText(e.target.value)}
        onKeyDown={handleKey}
        placeholder="Paste a URL to analyse, or drop a PDF…"
        rows={1}
        disabled={loading}
      />

      <button
        className="btn-primary"
        onClick={submit}
        disabled={!text.trim() || loading}
        style={{ flexShrink: 0, height: 36, padding: '0 16px', fontSize: 12 }}
      >
        {loading ? <Spinner size={12} /> : hasUrl ? 'Analyse →' : 'Send →'}
      </button>
    </div>
  )
}

// ── URL detection ─────────────────────────────────────────────────────────────

function extractUrl(text) {
  const match = text.match(/https?:\/\/\S+/)
  return match ? match[0] : null
}

// ── Main App ──────────────────────────────────────────────────────────────────

export default function App() {
  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      type: 'text',
      content: 'Hello! Paste an arxiv URL or any academic paper link to analyse it, or drop a PDF. I\'ll generate a full structured report with summary, methodology, results, and a replication guide.',
    }
  ])
  const [loading,   setLoading]  = useState(false)
  const [events,    setEvents]   = useState([])
  const bottomRef = useRef()

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, events])

  function addEvent(message, status = 'ok') {
    setEvents(ev => {
      // replace last running event with this one
      const next = [...ev]
      if (next.length && next[next.length - 1].status === 'running') {
        next[next.length - 1] = { message, status }
      } else {
        next.push({ message, status })
      }
      return next
    })
  }

  async function analyse(type, payload) {
    // add user message
    const userMsg = type === 'pdf'
      ? { role: 'user', type: 'text', content: `📄 ${payload.name}` }
      : { role: 'user', type: 'text', content: payload.text }

    setMessages(m => [...m, userMsg])
    setLoading(true)
    setEvents([{ message: 'Starting analysis…', status: 'running' }])

    try {
      let response
      if (type === 'pdf') {
        const form = new FormData()
        form.append('file', payload.file)
        response = await fetch('/analyse/pdf', { method: 'POST', body: form })
      } else {
        response = await fetch('/analyse/url', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ url: payload.url }),
        })
      }

      if (!response.ok) throw new Error(`Server error ${response.status}`)

      const reader  = response.body.getReader()
      const decoder = new TextDecoder()
      let   buffer  = ''

      let finalResult = null

      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop()

        for (const line of lines) {
          if (!line.startsWith('data: ')) continue
          try {
            const data = JSON.parse(line.slice(6))
            finalResult = handleEvent(data, type, payload)
          } catch {}
        }
      }

    } catch (e) {
      setEvents(ev => [...ev, { message: `Error: ${e.message}`, status: 'error' }])
      setMessages(m => [...m, {
        role: 'assistant', type: 'text',
        content: `❌ Analysis failed: ${e.message}`
      }])
    } finally {
      setLoading(false)
    }
  }

  function handleEvent(data, type, payload) {
    const AGENT_LABELS = {
      summary: 'Summary', sota: 'State of art',
      methodology: 'Methodology', results: 'Results',
      replication: 'Replication guide',
    }

    switch (data.event) {
      case 'ingest_start':
      case 'fetch_start':
        setEvents([{ message: data.message, status: 'running' }])
        break
      case 'ingest':
      case 'fetch_done':
        setEvents(ev => [...ev.filter(e => e.status !== 'running'),
          { message: data.message, status: 'ok' }])
        break
      case 'fetch_fallback':
        setEvents(ev => [...ev, { message: data.message, status: 'ok' }])
        break
      case 'classify_start':
        setEvents(ev => [...ev, { message: data.message, status: 'running' }])
        break
      case 'classifier':
        setEvents(ev => [...ev.filter(e => e.status !== 'running'),
          { message: data.message, status: 'ok' }])
        break
      case 'agents_start':
        setEvents(ev => [...ev, { message: 'Running specialist agents…', status: 'running' }])
        break
      case 'agent_done':
        setEvents(ev => {
          const next = ev.filter(e => e.status !== 'running')
          next.push({ message: `${AGENT_LABELS[data.agent] || data.agent}: done`, status: 'ok' })
          return next
        })
        break
      case 'replication_start':
        setEvents(ev => [...ev, { message: 'Generating replication guide…', status: 'running' }])
        break
      case 'synthesis_start':
        setEvents(ev => [...ev.filter(e => e.status !== 'running'),
          { message: 'Writing report…', status: 'running' }])
        break
      case 'complete': {
        setEvents(ev => [...ev.filter(e => e.status !== 'running'),
          { message: 'Fetching report…', status: 'running' }])

        const paperName = type === 'pdf'
          ? payload.name.replace('.pdf', '')
          : (data.title || data.paper_id || 'paper')

        // fetch full report from disk — avoids SSE truncation
        fetch(`/report/${data.paper_id}`)
          .then(r => r.json())
          .then(d => {
            setMessages(m => [...m, {
              role:      'assistant',
              type:      'report',
              report:    d.report,
              paperName: paperName,
              paperType: data.paper_type,
            }])
            setEvents([])
          })
          .catch(err => {
            setEvents(ev => [...ev, { message: `Could not load report: ${err.message}`, status: 'error' }])
          })
        break
      }
      case 'error':
        setEvents(ev => [...ev, { message: `Error: ${data.error}`, status: 'error' }])
        break
    }
  }

  function handleSend(text) {
    const url = extractUrl(text)
    if (url) {
      analyse('url', { url, text })
    } else {
      // plain text — just echo for now
      setMessages(m => [...m,
        { role: 'user', type: 'text', content: text },
        { role: 'assistant', type: 'text',
          content: 'Please paste an arxiv URL or drop a PDF to analyse a paper.' }
      ])
    }
  }

  function handleFile(file) {
    analyse('pdf', { file, name: file.name })
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100vh' }}>

      {/* Top bar */}
      <div className="topbar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <div style={{
            width: 28, height: 28, borderRadius: 8, background: '#534AB7',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
          }}>
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none"
              stroke="#fff" strokeWidth="2" strokeLinecap="round">
              <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
              <polyline points="14 2 14 8 20 8"/>
            </svg>
          </div>
          <span style={{ fontSize: 15, fontWeight: 500 }}>
            Paper <span style={{ color: '#534AB7' }}>Insight</span>
          </span>
        </div>
        <span style={{ fontSize: 11, color: '#9ca3a0' }}>
          AI research paper analyser
        </span>
      </div>

      {/* Chat thread */}
      <div style={{ flex: 1, overflowY: 'auto', padding: '20px 0' }}>
        <div style={{ maxWidth: 780, margin: '0 auto', padding: '0 20px' }}>

          {messages.map((msg, i) => (
            <div key={i} className={`chat-row ${msg.role}`}>
              {msg.type === 'report' ? (
                <ReportCard
                  report={msg.report}
                  paperName={msg.paperName}
                  paperType={msg.paperType}
                />
              ) : (
                <div className={`chat-bubble ${msg.role}`}>
                  <div className="bubble-content"
                    dangerouslySetInnerHTML={{ __html: renderText(msg.content) }}/>
                </div>
              )}
            </div>
          ))}

          {/* progress while loading */}
          {loading && events.length > 0 && (
            <div className="chat-row assistant">
              <ProgressBubble events={events} />
            </div>
          )}

          <div ref={bottomRef}/>
        </div>
      </div>

      {/* Input bar */}
      <div style={{ borderTop: '0.5px solid #e5e3dc', background: '#fff', padding: '12px 0' }}>
        <div style={{ maxWidth: 780, margin: '0 auto', padding: '0 20px' }}>
          <ChatInput onSend={handleSend} onFile={handleFile} loading={loading}/>
          <p style={{ fontSize: 11, color: '#b4b2a9', margin: '6px 0 0', textAlign: 'center' }}>
            Paste any academic URL · Drop or click 📄 to upload a PDF · Each paper generates a downloadable .md report
          </p>
        </div>
      </div>

    </div>
  )
}