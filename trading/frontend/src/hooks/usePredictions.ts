import { useQuery } from '@tanstack/react-query'
import { api } from '../api/rest'

export function useSports() {
  return useQuery({
    queryKey: ['sports'],
    queryFn: api.getSports,
    staleTime: 60_000,
  })
}

export function usePredictions(sport: string, date?: string) {
  return useQuery({
    queryKey: ['predictions', sport, date],
    queryFn: () => api.getPredictions(sport, date),
    staleTime: 30_000,
    enabled: !!sport,
  })
}
