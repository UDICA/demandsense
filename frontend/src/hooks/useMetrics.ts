import { useState, useEffect, useCallback, useRef } from 'react'
import type { MetricsSummary } from '../types'
import { api } from '../services/api'

interface UseMetricsResult {
  current: MetricsSummary | null
  history: MetricsSummary[]
  loading: boolean
  error: string | null
  refresh: () => void
}

/**
 * Polls the metrics endpoints at a configurable interval.
 * Returns the current summary, historical data, and loading/error states.
 */
export function useMetrics(intervalMs = 30000): UseMetricsResult {
  const [current, setCurrent] = useState<MetricsSummary | null>(null)
  const [history, setHistory] = useState<MetricsSummary[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const mountedRef = useRef(true)

  const fetchData = useCallback(async () => {
    try {
      const [cur, hist] = await Promise.all([
        api.metrics(),
        api.metricsHistory(),
      ])
      if (mountedRef.current) {
        setCurrent(cur)
        setHistory(hist)
        setError(null)
      }
    } catch (err) {
      if (mountedRef.current) {
        setError(err instanceof Error ? err.message : 'Failed to fetch metrics')
      }
    } finally {
      if (mountedRef.current) {
        setLoading(false)
      }
    }
  }, [])

  useEffect(() => {
    mountedRef.current = true
    void fetchData()
    const id = setInterval(() => void fetchData(), intervalMs)
    return () => {
      mountedRef.current = false
      clearInterval(id)
    }
  }, [fetchData, intervalMs])

  return { current, history, loading, error, refresh: fetchData }
}
