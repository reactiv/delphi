import { useState } from 'react'
import { api } from '../api/rest'
import type { Settings as SettingsType } from '../types'

interface SettingsProps {
  settings: SettingsType
  onUpdate: (s: SettingsType) => void
}

export function Settings({ settings, onUpdate }: SettingsProps) {
  const [betSize, setBetSize] = useState(settings.bet_size_usd)
  const [edgeThreshold, setEdgeThreshold] = useState(settings.edge_threshold_pp)
  const [saving, setSaving] = useState(false)
  const [saved, setSaved] = useState(false)

  const handleSave = async () => {
    setSaving(true)
    setSaved(false)
    try {
      const updated = await api.updateSettings({
        bet_size_usd: betSize,
        edge_threshold_pp: edgeThreshold,
      })
      onUpdate(updated)
      setSaved(true)
      setTimeout(() => setSaved(false), 2000)
    } finally {
      setSaving(false)
    }
  }

  return (
    <div>
      <div className="header">
        <h1>Settings</h1>
      </div>

      {saved && (
        <div style={{
          background: 'rgba(52, 211, 153, 0.1)',
          border: '1px solid rgba(52, 211, 153, 0.3)',
          borderRadius: 8,
          padding: '10px 16px',
          marginBottom: 16,
          fontSize: '0.85rem',
          color: 'var(--green)',
          textAlign: 'center',
        }}>
          Settings saved
        </div>
      )}

      <div className="settings-form">
        <div className="setting-group">
          <label className="setting-label">Bet Size (USD)</label>
          <div className="setting-hint">Amount per trade in USD</div>
          <input
            type="number"
            className="setting-input"
            value={betSize}
            onChange={(e) => setBetSize(parseFloat(e.target.value) || 0)}
            step={1}
            min={1}
          />
        </div>

        <div className="setting-group">
          <label className="setting-label">Edge Threshold (pp)</label>
          <div className="setting-hint">Minimum edge in percentage points to show trade button</div>
          <input
            type="number"
            className="setting-input"
            value={edgeThreshold}
            onChange={(e) => setEdgeThreshold(parseFloat(e.target.value) || 0)}
            step={0.5}
            min={0}
          />
        </div>

        <button className="save-btn" onClick={handleSave} disabled={saving}>
          {saving ? 'Saving...' : 'Save'}
        </button>
      </div>
    </div>
  )
}
