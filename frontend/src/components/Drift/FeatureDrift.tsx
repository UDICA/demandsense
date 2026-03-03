import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  Cell,
} from 'recharts'
import type { DriftFeatureDetail, SystemStatus } from '../../types'

interface FeatureDriftProps {
  features: DriftFeatureDetail[]
}

interface BarDataPoint {
  feature: string
  psi: number
  status: SystemStatus
}

const STATUS_COLORS: Record<SystemStatus, string> = {
  healthy: '#22c55e',
  warning: '#eab308',
  critical: '#ef4444',
  retraining: '#3b82f6',
}

/**
 * Horizontal bar chart showing PSI (Population Stability Index) per feature.
 * Color-coded by drift status. Reference lines mark warning (0.1) and
 * critical (0.25) thresholds — standard PSI interpretation boundaries.
 */
export function FeatureDrift({ features }: FeatureDriftProps) {
  const data: BarDataPoint[] = features
    .map((f) => ({
      feature: f.feature,
      psi: f.psi ?? 0,
      status: f.status,
    }))
    .sort((a, b) => b.psi - a.psi)

  if (data.length === 0) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-6">
        <h3 className="text-sm font-medium text-slate-700">Feature Drift (PSI)</h3>
        <div className="mt-8 flex h-48 items-center justify-center text-sm text-slate-400">
          No feature drift data available.
        </div>
      </div>
    )
  }

  return (
    <div className="rounded-lg border border-slate-200 bg-white p-6">
      <h3 className="mb-4 text-sm font-medium text-slate-700">Feature Drift (PSI)</h3>
      <ResponsiveContainer width="100%" height={Math.max(200, data.length * 36)}>
        <BarChart data={data} layout="vertical" margin={{ top: 5, right: 30, bottom: 5, left: 80 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
          <XAxis
            type="number"
            tick={{ fontSize: 12, fill: '#64748b' }}
            stroke="#cbd5e1"
            domain={[0, 'auto']}
          />
          <YAxis
            type="category"
            dataKey="feature"
            tick={{ fontSize: 11, fill: '#64748b' }}
            stroke="#cbd5e1"
            width={75}
          />
          <Tooltip
            formatter={(value) => [Number(value).toFixed(4), 'PSI']}
            contentStyle={{ fontSize: 12, borderRadius: 8, border: '1px solid #e2e8f0' }}
          />
          <ReferenceLine x={0.1} stroke="#eab308" strokeDasharray="4 4" />
          <ReferenceLine x={0.25} stroke="#ef4444" strokeDasharray="4 4" />
          <Bar dataKey="psi" radius={[0, 4, 4, 0]} maxBarSize={24}>
            {data.map((entry, index) => (
              <Cell key={index} fill={STATUS_COLORS[entry.status]} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <div className="mt-3 flex gap-4 text-xs text-slate-400">
        <span>Warning threshold: 0.1</span>
        <span>Critical threshold: 0.25</span>
      </div>
    </div>
  )
}
