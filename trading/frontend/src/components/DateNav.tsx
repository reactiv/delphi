interface DateNavProps {
  current: string
  onChange: (date: string) => void
}

function addDays(dateStr: string, days: number): string {
  const d = new Date(dateStr + 'T12:00:00')
  d.setDate(d.getDate() + days)
  return d.toISOString().slice(0, 10)
}

function todayStr(): string {
  return new Date().toISOString().slice(0, 10)
}

export function DateNav({ current, onChange }: DateNavProps) {
  return (
    <div className="date-nav">
      <button onClick={() => onChange(addDays(current, -1))}>&larr; Prev</button>
      <button onClick={() => onChange(todayStr())}>Today</button>
      <button onClick={() => onChange(addDays(current, 1))}>Next &rarr;</button>
    </div>
  )
}
