import { useQuery } from '@tanstack/react-query'
import { api } from '../api/rest'

export function useAnalysis(sport: string) {
  return useQuery({
    queryKey: ['analysis', sport],
    queryFn: () => api.getAnalysis(sport),
    staleTime: 300_000,
    enabled: !!sport,
  })
}
