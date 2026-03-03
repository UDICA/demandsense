import { format, parseISO } from 'date-fns'
import type { DriftStatus } from '../../types'
import { StatusBadge } from '../Layout/StatusBadge'

interface DriftOverviewProps {
  status: DriftStatus
}

/**
 * Summary card showing the overall drift state at a glance:
 * overall status, data drift, concept drift, and last check time.
 */
export function DriftOverview({ status }: DriftOverviewProps) {
  const lastChecked = status.last_checked
    ? format(parseISO(status.last_checked), 'MMM d, yyyy HH:mm')
    : 'Never'

  return (
    <div className="rounded-lg border border-slate-200 bg-white p-6">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-medium text-slate-700">Drift Status</h3>
        <StatusBadge status={status.overall_status} size="md" />
      </div>

      <div className="mt-5 grid grid-cols-1 gap-4 sm:grid-cols-3">
        <div className="rounded-md border border-slate-100 bg-slate-50 p-4">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">Data Drift</p>
          <div className="mt-2">
            <StatusBadge status={status.data_drift_status} />
          </div>
          <p className="mt-2 text-xs text-slate-400">
            {status.feature_details.length} feature{status.feature_details.length !== 1 ? 's' : ''} monitored
          </p>
        </div>

        <div className="rounded-md border border-slate-100 bg-slate-50 p-4">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">Concept Drift</p>
          <div className="mt-2">
            <StatusBadge status={status.concept_drift_status} />
          </div>
          <div className="mt-2 space-y-0.5">
            <p className="text-xs text-slate-400">
              Current MAE: {status.error_mae_current?.toFixed(2) ?? '--'}
            </p>
            <p className="text-xs text-slate-400">
              Baseline MAE: {status.error_mae_baseline?.toFixed(2) ?? '--'}
            </p>
          </div>
        </div>

        <div className="rounded-md border border-slate-100 bg-slate-50 p-4">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">Last Checked</p>
          <p className="mt-2 text-sm font-medium text-slate-700">{lastChecked}</p>
          <p className="mt-2 text-xs text-slate-400">
            {status.feature_details.filter((f) => f.status !== 'healthy').length} feature{status.feature_details.filter((f) => f.status !== 'healthy').length !== 1 ? 's' : ''} drifting
          </p>
        </div>
      </div>
    </div>
  )
}
