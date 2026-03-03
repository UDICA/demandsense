import { useState, useEffect, useCallback, useRef } from 'react'
import type { HealthResponse } from '../types'
import { api } from '../services/api'

interface UseHealthResult {
  health: HealthResponse | null
  loading: boolean
  error: string | null
  refresh: () => void
}

/**
 * Polls the health endpoint at a configurable interval.
 * Returns the current health state and loading/error states.
 */
export function useHealth(intervalMs = 15000): UseHealthResult {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const mountedRef = useRef(true)

  const fetchData = useCallback(async () => {
    try {
      const data = await api.health()
      if (mountedRef.current) {
        setHealth(data)
        setError(null)
      }
    } catch (err) {
      if (mountedRef.current) {
        setError(err instanceof Error ? err.message : 'Failed to fetch health')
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

  return { health, loading, error, refresh: fetchData }
}
