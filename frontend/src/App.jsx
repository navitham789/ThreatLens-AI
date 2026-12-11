
import { useEffect, useState } from 'react'
import './App.css'

// Local development uses localhost.
// Deployment uses the VITE_API_URL environment variable.
const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'

function App() {
  const [page, setPage] = useState('Overview')
  const [stats, setStats] = useState(null)
  const [alerts, setAlerts] = useState([])
  const [health, setHealth] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [detectionResult, setDetectionResult] = useState(null)
  const [detectionError, setDetectionError] = useState('')
  const [detecting, setDetecting] = useState(false)
  const [trafficJson, setTrafficJson] = useState('')

  async function loadDashboard() {
    try {
      setError('')

      const [statsResponse, alertsResponse, healthResponse] =
        await Promise.all([
          fetch(`${API}/stats`),
          fetch(`${API}/alerts`),
          fetch(`${API}/health`)
        ])

      if (!statsResponse.ok || !alertsResponse.ok || !healthResponse.ok) {
        throw new Error('Backend API request failed.')
      }

      const statsData = await statsResponse.json()
      const alertsData = await alertsResponse.json()
      const healthData = await healthResponse.json()

      setStats(statsData)
      setAlerts(alertsData.alerts || [])
      setHealth(healthData)
    } catch (err) {
      setError('Unable to connect to ThreatLens AI backend.')
    } finally {
      setLoading(false)
    }
  }

  async function runDetection() {
    setDetecting(true)
    setDetectionError('')
    setDetectionResult(null)

    try {
      const features = JSON.parse(trafficJson)

      if (
        !features ||
        Array.isArray(features) ||
        typeof features !== 'object'
      ) {
        throw new Error('Enter a valid JSON object containing network features.')
      }

      const response = await fetch(`${API}/predict`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({ features })
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(
          typeof data.detail === 'string'
            ? data.detail
            : 'Prediction request failed.'
        )
      }

      setDetectionResult(data.detections[0])
      await loadDashboard()
    } catch (err) {
      setDetectionError(
        err instanceof SyntaxError
          ? 'Invalid JSON format. Please check your input.'
          : err.message
      )
    } finally {
      setDetecting(false)
    }
  }

  useEffect(() => {
    loadDashboard()

    const interval = setInterval(loadDashboard, 10000)
    return () => clearInterval(interval)
  }, [])

  const navigation = [
    { name: 'Overview', icon: '◫' },
    { name: 'Threat Alerts', icon: '⚠' },
    { name: 'AI Detection', icon: '⌁' },
    { name: 'Analytics', icon: '▥' }
  ]

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">T</div>
          <div>
            <h2>ThreatLens <span>AI</span></h2>
            <p>NETWORK SECURITY</p>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>

        <nav>
          {navigation.map((item) => (
            <button
              key={item.name}
              className={`nav-item ${page === item.name ? 'active' : ''}`}
              onClick={() => setPage(item.name)}
            >
              <span className="nav-icon">{item.icon}</span>
              {item.name}
              {item.name === 'Threat Alerts' && alerts.length > 0 && (
                <span className="nav-count">{alerts.length}</span>
              )}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="system-status">
            <span className="status-dot"></span>
            <div>
              <strong>System Status</strong>
              <p>{health?.healthy ? 'All systems operational' : 'Checking system...'}</p>
            </div>
          </div>
          <p className="tagline">See Every Threat.<br />Secure Every Connection.</p>
          <p className="version">THREATLENS AI · v1.0.0</p>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <p className="breadcrumb">THREATLENS AI / {page.toUpperCase()}</p>
            <h1>{page}</h1>
          </div>

          <div className="topbar-right">
            <span className="live-indicator">
              <span className="status-dot"></span>
              {health?.healthy ? 'SYSTEM ONLINE' : 'CONNECTING'}
            </span>
            <button className="refresh-button" onClick={loadDashboard}>
              ↻ Refresh
            </button>
          </div>
        </header>

        {error && <div className="error-banner">{error}</div>}

        {loading ? (
          <div className="loading">Loading ThreatLens AI dashboard...</div>
        ) : (
          <>
            {page === 'Overview' && (
              <section className="dashboard-page">
                <div className="welcome-row">
                  <div>
                    <h2>Security Overview</h2>
                    <p>Monitor network activity and identify potential threats.</p>
                  </div>
                  <span className="data-label">LIVE API DATA</span>
                </div>

                <div className="stats-grid">
                  <StatCard label="TOTAL RECORDS" value={stats?.total_records ?? 0} icon="▤" color="blue" />
                  <StatCard label="ATTACKS DETECTED" value={stats?.attack_detected ?? 0} icon="⚠" color="red" />
                  <StatCard label="ANOMALY REVIEWS" value={stats?.anomaly_review ?? 0} icon="⌁" color="orange" />
                  <StatCard label="BENIGN TRAFFIC" value={stats?.benign ?? 0} icon="✓" color="green" />
                </div>

                <div className="content-grid">
                  <div className="panel">
                    <div className="panel-heading">
                      <div>
                        <h3>Detection Summary</h3>
                        <p>Classification results from the ML engine</p>
                      </div>
                    </div>

                    {[
                      ['Attack Detected', stats?.attack_detected ?? 0, 'red'],
                      ['Anomaly Review', stats?.anomaly_review ?? 0, 'orange'],
                      ['Benign Traffic', stats?.benign ?? 0, 'green']
                    ].map(([label, value, color]) => {
                      const total = stats?.total_records || 0
                      const percent = total ? (value / total) * 100 : 0

                      return (
                        <div className="summary-item" key={label}>
                          <div className="summary-label">
                            <span>{label}</span>
                            <strong>{value}</strong>
                          </div>
                          <div className="progress-track">
                            <div className={`progress-fill ${color}`} style={{ width: `${percent}%` }} />
                          </div>
                        </div>
                      )
                    })}
                  </div>

                  <div className="panel model-panel">
                    <div className="panel-heading">
                      <div>
                        <h3>AI Detection Engine</h3>
                        <p>Integrated machine learning models</p>
                      </div>
                      <span className="model-badge">ACTIVE</span>
                    </div>

                    <div className="model-row">
                      <div className="model-icon">RF</div>
                      <div>
                        <strong>Random Forest</strong>
                        <p>Primary attack classifier</p>
                      </div>
                      <span className="model-active">Online</span>
                    </div>

                    <div className="model-row">
                      <div className="model-icon secondary">IF</div>
                      <div>
                        <strong>Isolation Forest</strong>
                        <p>Unusual traffic detection</p>
                      </div>
                      <span className="model-active">Online</span>
                    </div>

                    <div className="feature-note">
                      <strong>70</strong>
                      <span>Network traffic input features</span>
                    </div>
                  </div>
                </div>

                <div className="panel alerts-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Recent Threat Alerts</h3>
                      <p>Latest non-benign detections</p>
                    </div>
                    <button className="text-button" onClick={() => setPage('Threat Alerts')}>
                      View all →
                    </button>
                  </div>
                  <AlertTable alerts={alerts.slice(0, 5)} />
                </div>
              </section>
            )}

            {page === 'Threat Alerts' && (
              <section className="dashboard-page">
                <div className="welcome-row">
                  <div>
                    <h2>Security Incidents</h2>
                    <p>Threat records retrieved from the backend database.</p>
                  </div>
                  <span className="data-label">DATABASE RECORDS</span>
                </div>
                <div className="panel alerts-panel">
                  <AlertTable alerts={alerts} />
                </div>
              </section>
            )}

            {page === 'AI Detection' && (
              <section className="dashboard-page">
                <div className="welcome-row">
                  <div>
                    <h2>AI Network Traffic Detection</h2>
                    <p>Submit 70 network traffic features for ML analysis.</p>
                  </div>
                  <span className="data-label">LIVE ML PREDICTION</span>
                </div>

                <div className="panel">
                  <h3>Network Traffic JSON Input</h3>
                  <p className="panel-description">
                    Enter one traffic record as a JSON object containing all 70 features.
                  </p>

                  <textarea
                    className="traffic-input"
                    value={trafficJson}
                    onChange={(e) => setTrafficJson(e.target.value)}
                    placeholder={'{\n  "feature_name": 0.0\n}'}
                    rows={12}
                    spellCheck={false}
                  />

                  {detectionError && (
                    <div className="error-banner">{detectionError}</div>
                  )}

                  <button
                    className="detect-button"
                    onClick={runDetection}
                    disabled={detecting || !trafficJson.trim()}
                  >
                    {detecting ? 'Analysing Traffic...' : 'Run AI Detection'}
                  </button>
                </div>

                {detectionResult && (
                  <div className="panel">
                    <h3>Detection Result</h3>
                    <div className="result-details">
                      <p>Status: <strong>{detectionResult.detection.status}</strong></p>
                      <p>Attack Type: <strong>{detectionResult.detection.attack_type}</strong></p>
                      <p>RF Prediction: <strong>{detectionResult.detection.random_forest_prediction}</strong></p>
                      <p>RF Attack Probability: <strong>{(detectionResult.detection.random_forest_attack_probability * 100).toFixed(2)}%</strong></p>
                      <p>Isolation Forest Anomaly: <strong>{String(detectionResult.detection.isolation_forest_anomaly)}</strong></p>
                      <p>Reason: {detectionResult.detection.reason}</p>
                      <p>Database ID: #{detectionResult.detection_id}</p>
                    </div>
                  </div>
                )}
              </section>
            )}

            {page === 'Analytics' && (
              <section className="dashboard-page">
                <div className="welcome-row">
                  <div>
                    <h2>Traffic Analytics</h2>
                    <p>Statistics calculated from recorded detection results.</p>
                  </div>
                  <span className="data-label">LIVE DATABASE ANALYTICS</span>
                </div>

                <div className="stats-grid">
                  <StatCard label="TOTAL RECORDS" value={stats?.total_records ?? 0} icon="▤" color="blue" />
                  <StatCard label="ATTACKS" value={stats?.attack_detected ?? 0} icon="⚠" color="red" />
                  <StatCard label="ANOMALIES" value={stats?.anomaly_review ?? 0} icon="⌁" color="orange" />
                  <StatCard label="BENIGN" value={stats?.benign ?? 0} icon="✓" color="green" />
                </div>

                <div className="panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Attack Type Distribution</h3>
                      <p>Attack classifications stored in the database</p>
                    </div>
                  </div>

                  {!stats?.attack_types?.length ? (
                    <p className="empty-state">No attack classifications recorded yet.</p>
                  ) : (
                    stats.attack_types.map((item) => (
                      <div className="summary-item" key={item.attack_type}>
                        <div className="summary-label">
                          <span>{item.attack_type}</span>
                          <strong>{item.count}</strong>
                        </div>
                        <div className="progress-track">
                          <div
                            className="progress-fill red"
                            style={{
                              width: `${stats.attack_detected
                                ? (item.count / stats.attack_detected) * 100
                                : 0}%`
                            }}
                          />
                        </div>
                      </div>
                    ))
                  )}
                </div>
              </section>
            )}
          </>
        )}

        <footer className="footer">
          ThreatLens AI · See Every Threat. Secure Every Connection.
        </footer>
      </main>
    </div>
  )
}

function StatCard({ label, value, icon, color }) {
  return (
    <div className="stat-card">
      <div className={`stat-icon ${color}`}>{icon}</div>
      <p>{label}</p>
      <h2>{value.toLocaleString()}</h2>
    </div>
  )
}

function AlertTable({ alerts }) {
  if (!alerts.length) {
    return <p className="empty-state">No threat alerts recorded yet.</p>
  }

  return (
    <div className="table-wrapper">
      <table>
        <thead>
          <tr>
            <th>DETECTION ID</th>
            <th>ATTACK TYPE</th>
            <th>STATUS</th>
            <th>RF PROBABILITY</th>
            <th>TIMESTAMP</th>
          </tr>
        </thead>
        <tbody>
          {alerts.map((alert) => (
            <tr key={alert.id}>
              <td>#{alert.id}</td>
              <td className="attack-name">{alert.attack_type || 'Unknown'}</td>
              <td><span className="alert-badge">{alert.status}</span></td>
              <td>
                {typeof alert.random_forest_attack_probability === 'number'
                  ? `${(alert.random_forest_attack_probability * 100).toFixed(1)}%`
                  : '—'}
              </td>
              <td>{new Date(alert.timestamp).toLocaleString()}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default App
