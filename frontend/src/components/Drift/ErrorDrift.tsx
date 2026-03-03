import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
} from 'recharts'
import type { DriftStatus } from '../../types'

interface ErrorDriftProps {
  status: DriftStatus
}

/**
 * Visualization of concept drift — compares current error metrics against
 * the baseline established at model deployment time. When the current MAE
 * diverges significantly from the baseline, concept drift is flagged.
 */
export function ErrorDrift({ status }: ErrorDriftProps) {
  const current = status.error_mae_current
  const baseline = status.error_mae_baseline

  // Build a simple two-point comparison since we get aggregate values from the API
  const data = [
    { label: 'Baseline', mae: baseline ?? 0 },
    { label: 'Current', mae: current ?? 0 },
  ]

  const ratio = baseline && current && baseline > 0 ? current / baseline : null
  const percentChange = ratio !== null ? ((ratio - 1) * 100).toFixed(1) : null

  return (
    <div className="rounded-lg border border-slate-200 bg-white p-6">
      <h3 className="mb-4 text-sm font-medium text-slate-700">Concept Drift (Error Trend)</h3>

      {current === null && baseline === null ? (
        <div className="flex h-48 items-center justify-center text-sm text-slate-400">
          No error drift data available yet.
        </div>
      ) : (
        <>
          <div className="mb-4 grid grid-cols-2 gap-4">
            <div className="rounded-md bg-slate-50 p-3">
              <p className="text-xs text-slate-500">Baseline MAE</p>
              <p className="mt-1 text-lg font-semibold text-slate-700">
                {baseline?.toFixed(2) ?? '--'}
              </p>
            </div>
            <div className="rounded-md bg-slate-50 p-3">
              <p className="text-xs text-slate-500">Current MAE</p>
              <p className="mt-1 text-lg font-semibold text-slate-700">
                {current?.toFixed(2) ?? '--'}
              </p>
              {percentChange !== null && (
                <p className={`mt-0.5 text-xs ${Number(percentChange) > 0 ? 'text-red-500' : 'text-green-500'}`}>
                  {Number(percentChange) > 0 ? '+' : ''}{percentChange}% vs baseline
                </p>
              )}
            </div>
          </div>

          <ResponsiveContainer width="100%" height={180}>
            <LineChart data={data} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis
                dataKey="label"
                tick={{ fontSize: 12, fill: '#64748b' }}
                stroke="#cbd5e1"
              />
              <YAxis
                tick={{ fontSize: 12, fill: '#64748b' }}
                stroke="#cbd5e1"
                domain={[0, 'auto']}
              />
              <Tooltip
                formatter={(value) => [Number(value).toFixed(2), 'MAE']}
                contentStyle={{ fontSize: 12, borderRadius: 8, border: '1px solid #e2e8f0' }}
              />
              {baseline !== null && (
                <ReferenceLine
                  y={baseline}
                  stroke="#94a3b8"
                  strokeDasharray="4 4"
                  label={{ value: 'Baseline', fontSize: 11, fill: '#94a3b8' }}
                />
              )}
              <Line
                type="monotone"
                dataKey="mae"
                stroke="#ef4444"
                strokeWidth={2}
                dot={{ r: 4, fill: '#ef4444' }}
              />
            </LineChart>
          </ResponsiveContainer>
        </>
      )}
    </div>
  )
}
