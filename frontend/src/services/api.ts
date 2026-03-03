import type {
  ActualsRecord,
  ActualsResponse,
  DriftEvent,
  DriftStatus,
  HealthResponse,
  MetricsSummary,
  ModelInfo,
  PredictRequest,
  PredictResponse,
} from '../types'

const API_BASE = import.meta.env.VITE_API_URL || ''

async function fetchJSON<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  })
  if (!res.ok) {
    throw new Error(`API error: ${res.status} ${res.statusText}`)
  }
  return res.json() as Promise<T>
}

export const api = {
  health: () => fetchJSON<HealthResponse>('/health'),

  predict: (req: PredictRequest) =>
    fetchJSON<PredictResponse>('/api/v1/predict', {
      method: 'POST',
      body: JSON.stringify(req),
    }),

  metrics: () => fetchJSON<MetricsSummary>('/api/v1/metrics'),

  metricsHistory: () => fetchJSON<MetricsSummary[]>('/api/v1/metrics/history'),

  driftStatus: () => fetchJSON<DriftStatus>('/api/v1/drift/status'),

  driftEvents: (limit?: number) =>
    fetchJSON<DriftEvent[]>(`/api/v1/drift/events?limit=${limit ?? 50}`),

  modelInfo: () => fetchJSON<ModelInfo>('/api/v1/model/info'),

  modelHistory: () => fetchJSON<ModelInfo[]>('/api/v1/model/history'),

  submitActuals: (records: ActualsRecord[]) =>
    fetchJSON<ActualsResponse>('/api/v1/actuals', {
      method: 'POST',
      body: JSON.stringify({ records }),
    }),
}
