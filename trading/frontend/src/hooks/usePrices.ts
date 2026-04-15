import { createContext, useCallback, useContext, useState } from 'react'
import { useWebSocket } from '../api/ws'
import type { PriceSnapshot } from '../types'

interface PriceContextValue {
  prices: PriceSnapshot
  isConnected: boolean
}

export const PriceContext = createContext<PriceContextValue>({
  prices: {},
  isConnected: false,
})

export function usePriceProvider() {
  const [prices, setPrices] = useState<PriceSnapshot>({})

  const onMessage = useCallback((data: { type?: string; games?: PriceSnapshot }) => {
    if (data.games) {
      setPrices((prev) => ({ ...prev, ...data.games }))
    }
  }, [])

  const { isConnected } = useWebSocket('/ws/prices', onMessage)

  return { prices, isConnected }
}

export function usePrices(eventId?: string) {
  const ctx = useContext(PriceContext)
  const price = eventId ? ctx.prices[eventId] : undefined
  return { price, isConnected: ctx.isConnected }
}
