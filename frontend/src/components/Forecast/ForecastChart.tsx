import {
  ResponsiveContainer,
  ComposedChart,
  Line,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts'
import { format, parseISO } from 'date-fns'
import type { MetricsSummary } from '../../types'

interface ForecastChartProps {
  history: MetricsSummary[]
}

interface ChartDataPoint {
  date: string
  mae: number | null
  mape: number | null
  rmse: number | null
}

function toChartData(history: MetricsSummary[]): ChartDataPoint[] {
  return history
    .filter((m) => m.period_end !== null)
    .map((m) => ({
      date: m.period_end!,
      mae: m.mae,
      mape: m.mape,
      rmse: m.rmse,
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
 * Time series chart showing error metrics (MAE, MAPE, RMSE) over time.
 * Uses the metrics history endpoint data — each point represents a window's
 * aggregate forecast quality.
 */
export function ForecastChart({ history }: ForecastChartProps) {
  const data = toChartData(history)

  if (data.length === 0) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-6">
        <h3 className="text-sm font-medium text-slate-700">Error Metrics Over Time</h3>
        <div className="mt-8 flex h-48 items-center justify-center text-sm text-slate-400">
          No historical metrics available yet. Feed actuals to see forecast performance.
        </div>
      </div>
    )
  }

  return (
    <div className="rounded-lg border border-slate-200 bg-white p-6">
      <h3 className="mb-4 text-sm font-medium text-slate-700">Error Metrics Over Time</h3>
      <ResponsiveContainer width="100%" height={280}>
        <ComposedChart data={data} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis
            dataKey="date"
            tickFormatter={formatDate}
            tick={{ fontSize: 12, fill: '#64748b' }}
            stroke="#cbd5e1"
          />
          <YAxis tick={{ fontSize: 12, fill: '#64748b' }} stroke="#cbd5e1" />
          <Tooltip
            labelFormatter={(label) => {
              try { return format(parseISO(String(label)), 'MMM d, yyyy') } catch { return String(label) }
            }}
            contentStyle={{ fontSize: 12, borderRadius: 8, border: '1px solid #e2e8f0' }}
          />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          <Area
            type="monotone"
            dataKey="rmse"
            name="RMSE"
            fill="#f3e8ff"
            stroke="#9333ea"
            fillOpacity={0.3}
            strokeWidth={1.5}
          />
          <Line
            type="monotone"
            dataKey="mae"
            name="MAE"
            stroke="#84cc16"
            strokeWidth={2}
            dot={false}
          />
          <Line
            type="monotone"
            dataKey="mape"
            name="MAPE %"
            stroke="#eab308"
            strokeWidth={2}
            dot={false}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  )
}
