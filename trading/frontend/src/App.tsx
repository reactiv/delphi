import { useEffect, useState } from 'react'
import { BrowserRouter, Route, Routes } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

import { SportNav } from './components/SportNav'
import { PriceContext, usePriceProvider } from './hooks/usePrices'
import { useSports } from './hooks/usePredictions'
import { Dashboard } from './pages/Dashboard'
import { Sport } from './pages/Sport'
import { Trades } from './pages/Trades'
import { Analysis } from './pages/Analysis'
import { Settings } from './pages/Settings'
import type { Settings as SettingsType } from './types'
import { api } from './api/rest'

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1,
      refetchOnWindowFocus: false,
    },
  },
})

function AppInner() {
  const priceCtx = usePriceProvider()
  const { data: sports } = useSports()
  const [settings, setSettings] = useState<SettingsType>({ bet_size_usd: 5, edge_threshold_pp: 5 })

  useEffect(() => {
    api.getSettings().then(setSettings).catch(() => {})
  }, [])

  return (
    <PriceContext.Provider value={priceCtx}>
      <div className="container">
        <SportNav sports={sports || []} />
        <Routes>
          <Route path="/" element={<Dashboard settings={settings} />} />
          <Route path="/sport/:slug" element={<Sport settings={settings} />} />
          <Route path="/trades" element={<Trades />} />
          <Route path="/analysis" element={<Analysis />} />
          <Route path="/settings" element={<Settings settings={settings} onUpdate={setSettings} />} />
        </Routes>
      </div>
    </PriceContext.Provider>
  )
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <AppInner />
      </BrowserRouter>
    </QueryClientProvider>
  )
}
