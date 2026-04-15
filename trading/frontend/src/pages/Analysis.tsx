import { useSports } from '../hooks/usePredictions'
import { useAnalysis } from '../hooks/useAnalysis'
import { CalibrationPlot } from '../components/charts/CalibrationPlot'

function SportAnalysis({ slug, name }: { slug: string; name: string }) {
  const { data, isLoading, error } = useAnalysis(slug)

  if (isLoading) return <div className="loading">Loading {name} analysis...</div>
  if (error) return <div className="error-banner">{name}: {String(error)}</div>
  if (!data) return null

  return (
    <div className="analysis-section">
      <h3>{name}</h3>
      <div className="analysis-stats">
        <div className="analysis-stat">
          <div className="value">{data.auc.toFixed(3)}</div>
          <div className="label">AUC</div>
        </div>
        <div className="analysis-stat">
          <div className="value">{data.log_loss?.toFixed(3) ?? '—'}</div>
          <div className="label">Log Loss</div>
        </div>
        <div className="analysis-stat">
          <div className="value">{data.n_predictions.toLocaleString()}</div>
          <div className="label">Predictions</div>
        </div>
      </div>
      <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginBottom: 12 }}>
        {data.date_range[0]} to {data.date_range[1]}
      </div>

      <CalibrationPlot bins={data.calibration_bins} title={`${name} Calibration`} />

      {data.recent_accuracy.length > 0 && (
        <>
          <h3 style={{ marginTop: 16 }}>Recent Accuracy</h3>
          <div className="components">
            {data.recent_accuracy.map((r) => (
              <div className="component" key={r.period}>
                <span>{r.period}</span>
                <span className="value">{(r.accuracy * 100).toFixed(1)}% ({r.n_games})</span>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  )
}

export function Analysis() {
  const { data: sports, isLoading } = useSports()

  if (isLoading) return <div className="loading">Loading...</div>

  return (
    <div>
      <div className="header">
        <h1>Model Analysis</h1>
      </div>
      {(sports || [])
        .filter((s) => s.loaded)
        .map((s) => (
          <SportAnalysis key={s.slug} slug={s.slug} name={s.name} />
        ))}
    </div>
  )
}
