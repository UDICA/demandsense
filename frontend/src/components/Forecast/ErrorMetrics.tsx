import { clsx } from 'clsx'
import type { MetricsSummary } from '../../types'

interface ErrorMetricsProps {
  metrics: MetricsSummary | null
}

interface MetricCardProps {
  label: string
  value: number | null
  unit: string
  color: string
}

function MetricCard({ label, value, unit, color }: MetricCardProps) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white p-5">
      <p className="text-xs font-medium uppercase tracking-wider text-slate-500">{label}</p>
      <div className="mt-2 flex items-baseline gap-1">
        <span className={clsx('text-2xl font-semibold', color)}>
          {value !== null ? value.toFixed(2) : '--'}
        </span>
        <span className="text-sm text-slate-400">{unit}</span>
      </div>
    </div>
  )
}

/**
 * Three summary cards showing the current MAE, MAPE, and RMSE values
 * for the most recent metrics window.
 */
export function ErrorMetrics({ metrics }: ErrorMetricsProps) {
  return (
    <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
      <MetricCard label="MAE" value={metrics?.mae ?? null} unit="units" color="text-emerald-600" />
      <MetricCard label="MAPE" value={metrics?.mape ?? null} unit="%" color="text-amber-600" />
      <MetricCard label="RMSE" value={metrics?.rmse ?? null} unit="units" color="text-blue-600" />
    </div>
  )
}
