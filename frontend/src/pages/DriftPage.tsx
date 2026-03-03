import { DriftOverview } from '../components/Drift/DriftOverview'
import { FeatureDrift } from '../components/Drift/FeatureDrift'
import { ErrorDrift } from '../components/Drift/ErrorDrift'
import { DriftTimeline } from '../components/Drift/DriftTimeline'
import { useDrift } from '../hooks/useDrift'

export function DriftPage() {
  const { status, events, loading, error } = useDrift()

  if (loading) {
    return <LoadingSkeleton />
  }

  if (error) {
    return <ErrorBanner message={error} />
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-slate-800">Drift Monitor</h2>
        <p className="mt-1 text-sm text-slate-500">
          Feature distribution drift, error-based concept drift, and event history.
        </p>
      </div>

      {status && <DriftOverview status={status} />}

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        {status && <FeatureDrift features={status.feature_details} />}
        {status && <ErrorDrift status={status} />}
      </div>

      <DriftTimeline events={events} />
    </div>
  )
}

function LoadingSkeleton() {
  return (
    <div className="space-y-6">
      <div className="h-6 w-48 animate-pulse rounded bg-slate-200" />
      <div className="h-32 animate-pulse rounded-lg bg-slate-200" />
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <div className="h-64 animate-pulse rounded-lg bg-slate-200" />
        <div className="h-64 animate-pulse rounded-lg bg-slate-200" />
      </div>
    </div>
  )
}

function ErrorBanner({ message }: { message: string }) {
  return (
    <div className="rounded-lg border border-red-200 bg-red-50 p-4">
      <p className="text-sm font-medium text-red-800">Failed to load drift data</p>
      <p className="mt-1 text-sm text-red-600">{message}</p>
    </div>
  )
}
