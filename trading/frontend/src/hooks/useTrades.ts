import { useQuery } from '@tanstack/react-query'
import { api } from '../api/rest'

export function useTrades(sport?: string) {
  return useQuery({
    queryKey: ['trades', sport],
    queryFn: () => api.getTrades(sport),
    staleTime: 15_000,
  })
}

export function usePositions(activeOnly = true, sport?: string) {
  return useQuery({
    queryKey: ['positions', activeOnly, sport],
    queryFn: () => api.getPositions(activeOnly, sport),
    staleTime: 15_000,
  })
}
