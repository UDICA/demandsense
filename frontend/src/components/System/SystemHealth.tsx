import { clsx } from 'clsx'
import type { HealthResponse, MetricsSummary } from '../../types'

interface SystemHealthProps {
  health: HealthResponse | null
  metrics: MetricsSummary | null
}

interface StatusCardProps {
  label: string
  value: string
  ok: boolean
}

function StatusCard({ label, value, ok }: StatusCardProps) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white p-5">
      <p className="text-xs font-medium uppercase tracking-wider text-slate-500">{label}</p>
      <div className="mt-2 flex items-center gap-2">
        <span
          className={clsx(
            'inline-block h-2.5 w-2.5 rounded-full',
            ok ? 'bg-green-500' : 'bg-red-500',
          )}
        />
        <span className="text-sm font-medium text-slate-800">{value}</span>
      </div>
    </div>
  )
}

/**
 * Grid of status cards showing key system health indicators:
 * API status, model loading state, database connectivity, and
 * prediction volume from the most recent metrics window.
 */
export function SystemHealth({ health, metrics }: SystemHealthProps) {
  const apiOk = health?.status === 'ok'
  const modelOk = health?.model_loaded ?? false
  const dbOk = health?.database_connected ?? false

  return (
    <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
      <StatusCard
        label="API Status"
        value={apiOk ? 'Operational' : 'Unavailable'}
        ok={apiOk}
      />
      <StatusCard
        label="Model"
        value={modelOk ? (health?.model_version ?? 'Loaded') : 'Not loaded'}
        ok={modelOk}
      />
      <StatusCard
        label="Database"
        value={dbOk ? 'Connected' : 'Disconnected'}
        ok={dbOk}
      />
      <div className="rounded-lg border border-slate-200 bg-white p-5">
        <p className="text-xs font-medium uppercase tracking-wider text-slate-500">Prediction Volume</p>
        <div className="mt-2">
          <span className="text-2xl font-semibold text-slate-800">
            {metrics?.num_predictions ?? 0}
          </span>
          <span className="ml-1 text-sm text-slate-400">predictions</span>
        </div>
        <p className="mt-1 text-xs text-slate-400">
          {metrics?.num_actuals ?? 0} actuals ingested
        </p>
      </div>
    </div>
  )
}
