import { Link, useLocation } from 'react-router-dom'
import type { SportInfo } from '../types'

interface SportNavProps {
  sports: SportInfo[]
}

export function SportNav({ sports }: SportNavProps) {
  const location = useLocation()

  return (
    <nav className="top-nav">
      <Link to="/" className="logo">Delphi</Link>
      <div className="nav-links">
        {sports.map((s) => (
          <Link
            key={s.slug}
            to={`/sport/${s.slug}`}
            className={location.pathname === `/sport/${s.slug}` ? 'active' : ''}
          >
            {s.name}
          </Link>
        ))}
        <Link to="/trades" className={location.pathname === '/trades' ? 'active' : ''}>
          Trades
        </Link>
        <Link to="/analysis" className={location.pathname === '/analysis' ? 'active' : ''}>
          Analysis
        </Link>
        <Link to="/settings" className={location.pathname === '/settings' ? 'active' : ''}>
          Settings
        </Link>
      </div>
    </nav>
  )
}
