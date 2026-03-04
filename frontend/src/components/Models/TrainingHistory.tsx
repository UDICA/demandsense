import { format, parseISO } from 'date-fns'
import type { ModelInfo } from '../../types'

interface TrainingHistoryProps {
  models: ModelInfo[]
}

function formatDate(dateStr: string | null): string {
  if (!dateStr) return '--'
  try {
    return format(parseISO(dateStr), 'MMM d, yyyy HH:mm')
  } catch {
    return dateStr
  }
}

/**
 * Chronological table of past training runs showing the model type,
 * data range used, and resulting metrics. Useful for auditing the
 * retraining history and understanding how model quality evolved.
 */
export function TrainingHistory({ models }: TrainingHistoryProps) {
  // Show most recent first
  const sorted = [...models].sort((a, b) => {
    const aDate = a.training_date ?? ''
    const bDate = b.training_date ?? ''
    return bDate.localeCompare(aDate)
  })

  if (sorted.length === 0) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-6">
        <h3 className="text-sm font-medium text-slate-700">Training History</h3>
        <div className="mt-8 flex h-24 items-center justify-center text-sm text-slate-400">
          No training runs recorded.
        </div>
      </div>
    )
  }

  return (
    <div className="rounded-lg border border-slate-200 bg-white p-6">
      <h3 className="mb-4 text-sm font-medium text-slate-700">Training History</h3>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead>
            <tr className="border-b border-slate-200">
              <th className="pb-2 pr-4 text-xs font-medium uppercase tracking-wider text-slate-500">Version</th>
              <th className="pb-2 pr-4 text-xs font-medium uppercase tracking-wider text-slate-500">Type</th>
              <th className="pb-2 pr-4 text-xs font-medium uppercase tracking-wider text-slate-500">Trained</th>
              <th className="pb-2 pr-4 text-xs font-medium uppercase tracking-wider text-slate-500">Data Range</th>
              <th className="pb-2 pr-4 text-xs font-medium uppercase tracking-wider text-slate-500">MAE</th>
              <th className="pb-2 pr-4 text-xs font-medium uppercase tracking-wider text-slate-500">MAPE</th>
              <th className="pb-2 text-xs font-medium uppercase tracking-wider text-slate-500">RMSE</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {sorted.map((model) => (
              <tr key={model.model_version} className="hover:bg-slate-50">
                <td className="py-2.5 pr-4 font-medium text-slate-800">{model.model_version}</td>
                <td className="py-2.5 pr-4 text-slate-600">{model.model_type}</td>
                <td className="py-2.5 pr-4 text-slate-600">{formatDate(model.training_date)}</td>
                <td className="py-2.5 pr-4 text-slate-600">{model.training_data_range ?? '--'}</td>
                <td className="py-2.5 pr-4 font-mono text-slate-600">{model.mae?.toFixed(3) ?? '--'}</td>
                <td className="py-2.5 pr-4 font-mono text-slate-600">{model.mape?.toFixed(3) ?? '--'}</td>
                <td className="py-2.5 font-mono text-slate-600">{model.rmse?.toFixed(3) ?? '--'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
