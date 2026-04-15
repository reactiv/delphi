interface ProbBarProps {
  team1Prob: number
  team2Prob: number
}

export function ProbBar({ team1Prob, team2Prob }: ProbBarProps) {
  const p1 = Math.round(team1Prob * 100)
  const p2 = Math.round(team2Prob * 100)

  return (
    <div className="prob-bar-container">
      <div className="prob-labels">
        <span className="prob-label home">{p1}%</span>
        <span className="prob-label away">{p2}%</span>
      </div>
      <div className="prob-bar">
        <div className="home-fill" style={{ width: `${p1}%` }} />
        <div className="away-fill" style={{ width: `${p2}%` }} />
      </div>
    </div>
  )
}
