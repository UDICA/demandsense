import { useState, useEffect, useCallback, useRef } from 'react'
import type { ModelInfo } from '../types'
import { api } from '../services/api'

interface UseModelsResult {
  model: ModelInfo | null
  history: ModelInfo[]
  loading: boolean
  error: string | null
  refresh: () => void
}

/**
 * Polls the model info and history endpoints at a configurable interval.
 * Returns the current production model, version history, and loading/error states.
 */
export function useModels(intervalMs = 30000): UseModelsResult {
  const [model, setModel] = useState<ModelInfo | null>(null)
  const [history, setHistory] = useState<ModelInfo[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const mountedRef = useRef(true)

  const fetchData = useCallback(async () => {
    try {
      const [info, hist] = await Promise.all([
        api.modelInfo(),
        api.modelHistory(),
      ])
      if (mountedRef.current) {
        setModel(info)
        setHistory(hist)
        setError(null)
      }
    } catch (err) {
      if (mountedRef.current) {
        setError(err instanceof Error ? err.message : 'Failed to fetch model data')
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

  return { model, history, loading, error, refresh: fetchData }
}
