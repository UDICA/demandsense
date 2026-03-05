import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
} from 'recharts'
import { format, parseISO } from 'date-fns'
import type { MetricsSummary } from '../../types'

interface CoverageChartProps {
  history: MetricsSummary[]
}

interface CoveragePoint {
  date: string
  coverage: number
}

function toCoverageData(history: MetricsSummary[]): CoveragePoint[] {
  return history
    .filter((m) => m.period_end !== null && m.coverage_90 !== null)
    .map((m) => ({
      date: m.period_end!,
      coverage: (m.coverage_90 ?? 0) * 100,
    }))
    .sort((a, b) => a.date.localeCompare(b.date))
}

function formatDate(dateStr: string): string {
  try {
    return format(parseISO(dateStr), 'MMM d')
  } catch {
    return dateStr
  }
}

/**
 * Bar chart showing prediction interval coverage over time.
 * A reference line at 90% marks the target — bars falling below
 * indicate the model's uncertainty estimates are too narrow.
 */
export function CoverageChart({ history }: CoverageChartProps) {
  const data = toCoverageData(history)

  if (data.length === 0) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-6">
        <h3 className="text-sm font-medium text-slate-700">Prediction Interval Coverage</h3>
        <div className="mt-8 flex h-48 items-center justify-center text-sm text-slate-400">
          No coverage data available yet.
        </div>
      </div>
    )
  }

  return (
    <div className="rounded-lg border border-slate-200 bg-white p-6">
      <h3 className="mb-4 text-sm font-medium text-slate-700">
        Prediction Interval Coverage (90% target)
      </h3>
      <ResponsiveContainer width="100%" height={280}>
        <BarChart data={data} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis
            dataKey="date"
            tickFormatter={formatDate}
            tick={{ fontSize: 12, fill: '#64748b' }}
            stroke="#cbd5e1"
          />
          <YAxis
            domain={[0, 100]}
            tick={{ fontSize: 12, fill: '#64748b' }}
            stroke="#cbd5e1"
            tickFormatter={(v: number) => `${v}%`}
          />
          <Tooltip
            labelFormatter={(label) => {
              try { return format(parseISO(String(label)), 'MMM d, yyyy') } catch { return String(label) }
            }}
            formatter={(value) => [`${Number(value).toFixed(1)}%`, 'Coverage']}
            contentStyle={{ fontSize: 12, borderRadius: 8, border: '1px solid #e2e8f0' }}
          />
          <ReferenceLine y={90} stroke="#ef4444" strokeDasharray="4 4" label={{ value: '90% target', fontSize: 11, fill: '#ef4444' }} />
          <Bar dataKey="coverage" fill="#9333ea" radius={[4, 4, 0, 0]} maxBarSize={40} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}
