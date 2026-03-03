import { ForecastChart } from '../components/Forecast/ForecastChart'
import { ErrorMetrics } from '../components/Forecast/ErrorMetrics'
import { CoverageChart } from '../components/Forecast/CoverageChart'
import { useMetrics } from '../hooks/useMetrics'

export function ForecastPage() {
  const { current, history, loading, error } = useMetrics()

  if (loading) {
    return <LoadingSkeleton />
  }

  if (error) {
    return <ErrorBanner message={error} />
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-slate-800">Forecast Performance</h2>
        <p className="mt-1 text-sm text-slate-500">
          Predicted vs actual demand, error metrics, and prediction interval coverage.
        </p>
      </div>

      <ErrorMetrics metrics={current} />

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <ForecastChart history={history} />
        <CoverageChart history={history} />
      </div>
    </div>
  )
}

function LoadingSkeleton() {
  return (
    <div className="space-y-6">
      <div className="h-6 w-48 animate-pulse rounded bg-slate-200" />
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        {[0, 1, 2].map((i) => (
          <div key={i} className="h-24 animate-pulse rounded-lg bg-slate-200" />
        ))}
      </div>
      <div className="h-72 animate-pulse rounded-lg bg-slate-200" />
    </div>
  )
}

function ErrorBanner({ message }: { message: string }) {
  return (
    <div className="rounded-lg border border-red-200 bg-red-50 p-4">
      <p className="text-sm font-medium text-red-800">Failed to load metrics</p>
      <p className="mt-1 text-sm text-red-600">{message}</p>
    </div>
  )
}
