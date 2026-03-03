import { ModelRegistry } from '../components/Models/ModelRegistry'
import { ModelComparison } from '../components/Models/ModelComparison'
import { TrainingHistory } from '../components/Models/TrainingHistory'
import { useModels } from '../hooks/useModels'

export function ModelsPage() {
  const { model, history, loading, error } = useModels()

  if (loading) {
    return <LoadingSkeleton />
  }

  if (error) {
    return <ErrorBanner message={error} />
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-slate-800">Model Registry</h2>
        <p className="mt-1 text-sm text-slate-500">
          Model versions, performance comparison, and training history.
        </p>
      </div>

      {model && history.length > 0 && (
        <ModelComparison current={model} history={history} />
      )}

      <ModelRegistry models={history} currentVersion={model?.model_version ?? null} />

      <TrainingHistory models={history} />
    </div>
  )
}

function LoadingSkeleton() {
  return (
    <div className="space-y-6">
      <div className="h-6 w-48 animate-pulse rounded bg-slate-200" />
      <div className="h-32 animate-pulse rounded-lg bg-slate-200" />
      <div className="h-48 animate-pulse rounded-lg bg-slate-200" />
    </div>
  )
}

function ErrorBanner({ message }: { message: string }) {
  return (
    <div className="rounded-lg border border-red-200 bg-red-50 p-4">
      <p className="text-sm font-medium text-red-800">Failed to load model data</p>
      <p className="mt-1 text-sm text-red-600">{message}</p>
    </div>
  )
}
