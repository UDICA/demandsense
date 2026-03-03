import { SystemHealth } from '../components/System/SystemHealth'
import { AlertHistory } from '../components/System/AlertHistory'
import { useHealth } from '../hooks/useHealth'
import { useDrift } from '../hooks/useDrift'
import { useMetrics } from '../hooks/useMetrics'

export function SystemPage() {
  const { health, loading: healthLoading, error: healthError } = useHealth()
  const { events, loading: driftLoading, error: driftError } = useDrift()
  const { current: metrics, loading: metricsLoading } = useMetrics()

  const loading = healthLoading || driftLoading || metricsLoading
  const error = healthError || driftError

  if (loading) {
    return <LoadingSkeleton />
  }

  if (error) {
    return <ErrorBanner message={error} />
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-slate-800">System Health</h2>
        <p className="mt-1 text-sm text-slate-500">
          Service status, prediction volume, and alert history.
        </p>
      </div>

      <SystemHealth health={health} metrics={metrics} />

      <AlertHistory events={events} />
    </div>
  )
}

function LoadingSkeleton() {
  return (
    <div className="space-y-6">
      <div className="h-6 w-48 animate-pulse rounded bg-slate-200" />
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-4">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="h-24 animate-pulse rounded-lg bg-slate-200" />
        ))}
      </div>
      <div className="h-64 animate-pulse rounded-lg bg-slate-200" />
    </div>
  )
}

function ErrorBanner({ message }: { message: string }) {
  return (
    <div className="rounded-lg border border-red-200 bg-red-50 p-4">
      <p className="text-sm font-medium text-red-800">Failed to load system data</p>
      <p className="mt-1 text-sm text-red-600">{message}</p>
    </div>
  )
}
