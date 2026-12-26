function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`
}

const STATES = {
  active: ['Active', 'The Capture Agent is reporting live traffic.'],
  inactive: ['Inactive', 'Live capture is not running. Start the Capture Agent on your Windows machine.'],
  unknown: ['Unknown', 'The backend did not return a capture status. Check that it is running and up to date.']
}

function Metric({ label, value, note }) {
  return (
    <div className="stat-card">
      <p>{label}</p>
      <h2>{value}</h2>
      {note && <span className="metric-note">{note}</span>}
    </div>
  )
}

export default function LiveMonitoring({ capture, updatedAt, children }) {
  const state = !capture ? 'unknown' : capture.active ? 'active' : 'inactive'
  const [title, message] = STATES[state]
  const session = capture?.session
  const count = (key) => (session ? session[key].toLocaleString() : '—')
  const scope = !session
    ? 'No session reported'
    : capture.active ? 'Current session' : 'Last session'

  return (
    <section className="dashboard-page">
      <div className="welcome-row">
        <div>
          <h2>Live Network Monitoring</h2>
          <p>Refreshes every 5 seconds. {updatedAt && `Last updated ${updatedAt.toLocaleTimeString()}.`}</p>
        </div>
      </div>

      <div className={`panel capture-status ${state}`} role="status">
        <span className="status-dot"></span>
        <div>
          <h3>Monitoring status: {title}</h3>
          <p>{message}</p>
          {capture?.last_seen && (
            <p>Last heartbeat: {new Date(capture.last_seen).toLocaleString()}</p>
          )}
        </div>
      </div>

      <div className="stats-grid three">
        <Metric label="PACKETS CAPTURED" value={count('packets_captured')} note={scope} />
        <Metric label="TRAFFIC VOLUME" value={session ? formatBytes(session.bytes_captured) : '—'} note={scope} />
        <Metric
          label="FLOWS PROCESSED"
          value={count('flows_processed')}
          note={session?.flows_failed ? `${scope}, ${session.flows_failed} failed` : scope}
        />
        <Metric label="BENIGN" value={count('benign')} note={scope} />
        <Metric label="ATTACKS DETECTED" value={count('attack_detected')} note={scope} />
        <Metric label="ANOMALIES" value={count('anomaly_review')} note={scope} />
      </div>

      <div className="panel alerts-panel">
        <div className="panel-heading">
          <div>
            <h3>Recent Detection Alerts</h3>
            <p>Stored non-benign detections, including manual submissions. Rows marked Live came from the capture session shown above.</p>
          </div>
        </div>
        {children}
      </div>
    </section>
  )
}
