import type { Component } from '../types'

interface ModelBreakdownProps {
  components: Component[]
}

export function ModelBreakdown({ components }: ModelBreakdownProps) {
  if (components.length === 0) return null

  return (
    <details className="game-details">
      <summary>Model breakdown</summary>
      <div className="components">
        {components.map((c) => (
          <div className="component" key={c.label}>
            <span>{c.label}</span>
            <span className={`value ${c.value > 0 ? 'positive' : c.value < 0 ? 'negative' : ''}`}>
              {typeof c.value === 'number' ? (c.value > 0 ? '+' : '') + c.value.toFixed(3) : c.value}
            </span>
          </div>
        ))}
      </div>
    </details>
  )
}
