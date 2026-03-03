import { useState, useEffect, useCallback, useRef } from 'react'
import type { DriftStatus, DriftEvent } from '../types'
import { api } from '../services/api'

interface UseDriftResult {
  status: DriftStatus | null
  events: DriftEvent[]
  loading: boolean
  error: string | null
  refresh: () => void
}

/**
 * Polls the drift status and events endpoints at a configurable interval.
 * Returns current drift state, event history, and loading/error states.
 */
export function useDrift(intervalMs = 30000): UseDriftResult {
  const [status, setStatus] = useState<DriftStatus | null>(null)
  const [events, setEvents] = useState<DriftEvent[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const mountedRef = useRef(true)

  const fetchData = useCallback(async () => {
    try {
      const [s, e] = await Promise.all([
        api.driftStatus(),
        api.driftEvents(),
      ])
      if (mountedRef.current) {
        setStatus(s)
        setEvents(e)
        setError(null)
      }
    } catch (err) {
      if (mountedRef.current) {
        setError(err instanceof Error ? err.message : 'Failed to fetch drift data')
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

  return { status, events, loading, error, refresh: fetchData }
}
