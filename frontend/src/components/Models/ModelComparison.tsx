import { clsx } from 'clsx'
import type { ModelInfo } from '../../types'

interface ModelComparisonProps {
  current: ModelInfo
  history: ModelInfo[]
}

interface MetricRowProps {
  label: string
  currentValue: number | null
  previousValue: number | null
  lowerIsBetter: boolean
}

function MetricRow({ label, currentValue, previousValue, lowerIsBetter }: MetricRowProps) {
  const delta = currentValue !== null && previousValue !== null && previousValue !== 0
    ? ((currentValue - previousValue) / previousValue) * 100
    : null

  const improved = delta !== null
    ? (lowerIsBetter ? delta < 0 : delta > 0)
    : null

  return (
    <div className="flex items-center justify-between rounded-md bg-slate-50 px-4 py-3">
      <span className="text-sm text-slate-600">{label}</span>
      <div className="flex items-center gap-4">
        <span className="font-mono text-sm text-slate-400">
          {previousValue?.toFixed(3) ?? '--'}
        </span>
        <span className="text-slate-300">-&gt;</span>
        <span className="font-mono text-sm font-medium text-slate-800">
          {currentValue?.toFixed(3) ?? '--'}
        </span>
        {delta !== null && (
          <span
            className={clsx(
              'rounded-full px-2 py-0.5 text-xs font-medium',
              improved ? 'bg-green-50 text-green-700' : 'bg-red-50 text-red-700',
            )}
          >
            {delta > 0 ? '+' : ''}{delta.toFixed(1)}%
          </span>
        )}
      </div>
    </div>
  )
}

/**
 * Side-by-side comparison of the current production model against the
 * previous version. Shows metric deltas with improvement/regression indicators.
 */
export function ModelComparison({ current, history }: ModelComparisonProps) {
  // Find the previous version (the one right before current in the history)
  const currentIdx = history.findIndex((m) => m.model_version === current.model_version)
  const previous = currentIdx >= 0 && currentIdx < history.length - 1
    ? history[currentIdx + 1]
    : null

  if (!previous) {
    return null
  }

  return (
    <div className="rounded-lg border border-slate-200 bg-white p-6">
      <h3 className="mb-1 text-sm font-medium text-slate-700">Model Comparison</h3>
      <p className="mb-4 text-xs text-slate-400">
        {previous.model_version} vs {current.model_version} (current)
      </p>

      <div className="space-y-2">
        <MetricRow
          label="MAE"
          previousValue={previous.mae}
          currentValue={current.mae}
          lowerIsBetter={true}
        />
        <MetricRow
          label="MAPE"
          previousValue={previous.mape}
          currentValue={current.mape}
          lowerIsBetter={true}
        />
        <MetricRow
          label="RMSE"
          previousValue={previous.rmse}
          currentValue={current.rmse}
          lowerIsBetter={true}
        />
      </div>
    </div>
  )
}
