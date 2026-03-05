import { format, parseISO } from 'date-fns'
import { clsx } from 'clsx'
import type { ModelInfo } from '../../types'

interface ModelRegistryProps {
  models: ModelInfo[]
  currentVersion: string | null
}

function formatDate(dateStr: string | null): string {
  if (!dateStr) return '--'
  try {
    return format(parseISO(dateStr), 'MMM d, yyyy HH:mm')
  } catch {
    return dateStr
  }
}

function formatMetric(value: number | null | undefined): string {
  return value != null ? value.toFixed(3) : '--'
}

/**
 * Table listing all registered model versions with their key metrics.
 * The current production model is highlighted with a distinct row style.
 */
export function ModelRegistry({ models, currentVersion }: ModelRegistryProps) {
  if (models.length === 0) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-6">
        <h3 className="text-sm font-medium text-slate-700">Model Versions</h3>
        <div className="mt-8 flex h-24 items-center justify-center text-sm text-slate-400">
          No models registered yet.
        </div>
      </div>
    )
  }

  return (
    <div className="rounded-lg border border-slate-200 bg-white p-6">
      <h3 className="mb-4 text-sm font-medium text-slate-700">Model Versions</h3>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead>
            <tr className="border-b border-slate-200">
              <th className="pb-2 pr-4 text-xs font-medium uppercase tracking-wider text-slate-500">Version</th>
              <th className="pb-2 pr-4 text-xs font-medium uppercase tracking-wider text-slate-500">Type</th>
              <th className="pb-2 pr-4 text-xs font-medium uppercase tracking-wider text-slate-500">Training Date</th>
              <th className="pb-2 pr-4 text-xs font-medium uppercase tracking-wider text-slate-500">MAE</th>
              <th className="pb-2 pr-4 text-xs font-medium uppercase tracking-wider text-slate-500">MAPE</th>
              <th className="pb-2 pr-4 text-xs font-medium uppercase tracking-wider text-slate-500">RMSE</th>
              <th className="pb-2 text-xs font-medium uppercase tracking-wider text-slate-500">Status</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {models.map((model) => {
              const isCurrent = model.model_version === currentVersion
              return (
                <tr
                  key={model.model_version}
                  className={clsx(
                    'transition-colors',
                    isCurrent ? 'bg-purple-50' : 'hover:bg-slate-50',
                  )}
                >
                  <td className="py-2.5 pr-4 font-medium text-slate-800">
                    {model.model_version}
                    {isCurrent && (
                      <span className="ml-2 inline-flex rounded-full bg-purple-100 px-2 py-0.5 text-xs font-medium text-purple-700">
                        production
                      </span>
                    )}
                  </td>
                  <td className="py-2.5 pr-4 text-slate-600">{model.model_type}</td>
                  <td className="py-2.5 pr-4 text-slate-600">{formatDate(model.training_date)}</td>
                  <td className="py-2.5 pr-4 font-mono text-slate-600">{formatMetric(model.mae)}</td>
                  <td className="py-2.5 pr-4 font-mono text-slate-600">{formatMetric(model.mape)}</td>
                  <td className="py-2.5 pr-4 font-mono text-slate-600">{formatMetric(model.rmse)}</td>
                  <td className="py-2.5 text-slate-600">{model.status}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
