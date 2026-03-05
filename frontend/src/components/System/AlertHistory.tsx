import { format, parseISO } from 'date-fns'
import { clsx } from 'clsx'
import type { DriftEvent } from '../../types'

interface AlertHistoryProps {
  events: DriftEvent[]
}

const severityColors: Record<string, string> = {
  critical: 'text-red-700 bg-red-50',
  warning: 'text-yellow-700 bg-yellow-50',
  info: 'text-purple-700 bg-purple-50',
}

function formatDate(dateStr: string): string {
  try {
    return format(parseISO(dateStr), 'MMM d, yyyy HH:mm:ss')
  } catch {
    return dateStr
  }
}

/**
 * Table of recent alerts and drift events, sorted newest-first.
 * Each row shows severity, event type, timestamp, and an optional
 * detail summary. Provides an audit trail of system responses.
 */
export function AlertHistory({ events }: AlertHistoryProps) {
  if (events.length === 0) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-6">
        <h3 className="text-sm font-medium text-slate-700">Alert History</h3>
        <div className="mt-8 flex h-24 items-center justify-center text-sm text-slate-400">
          No alerts recorded.
        </div>
      </div>
    )
  }

  return (
    <div className="rounded-lg border border-slate-200 bg-white p-6">
      <h3 className="mb-4 text-sm font-medium text-slate-700">Alert History</h3>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead>
            <tr className="border-b border-slate-200">
              <th className="pb-2 pr-4 text-xs font-medium uppercase tracking-wider text-slate-500">Severity</th>
              <th className="pb-2 pr-4 text-xs font-medium uppercase tracking-wider text-slate-500">Event</th>
              <th className="pb-2 pr-4 text-xs font-medium uppercase tracking-wider text-slate-500">Timestamp</th>
              <th className="pb-2 text-xs font-medium uppercase tracking-wider text-slate-500">Details</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {events.map((event) => (
              <tr key={event.id} className="hover:bg-slate-50">
                <td className="py-2.5 pr-4">
                  <span
                    className={clsx(
                      'inline-flex rounded-full px-2 py-0.5 text-xs font-medium',
                      severityColors[event.severity] ?? 'text-slate-700 bg-slate-50',
                    )}
                  >
                    {event.severity}
                  </span>
                </td>
                <td className="py-2.5 pr-4 text-slate-700">
                  {event.event_type.replace(/_/g, ' ')}
                </td>
                <td className="py-2.5 pr-4 text-slate-500">{formatDate(event.detected_at)}</td>
                <td className="max-w-xs truncate py-2.5 text-slate-500">
                  {event.details ? JSON.stringify(event.details) : '--'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
