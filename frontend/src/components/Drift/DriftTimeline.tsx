import { format, parseISO } from 'date-fns'
import { clsx } from 'clsx'
import type { DriftEvent } from '../../types'

interface DriftTimelineProps {
  events: DriftEvent[]
}

const severityStyles: Record<string, { dot: string; badge: string; badgeBg: string }> = {
  critical: { dot: 'bg-red-500', badge: 'text-red-700', badgeBg: 'bg-red-50' },
  warning: { dot: 'bg-yellow-500', badge: 'text-yellow-700', badgeBg: 'bg-yellow-50' },
  info: { dot: 'bg-purple-500', badge: 'text-purple-700', badgeBg: 'bg-purple-50' },
}

function getSeverityStyle(severity: string) {
  return severityStyles[severity] ?? severityStyles.info
}

/**
 * Vertical timeline showing drift events in reverse chronological order.
 * Each event displays its type, severity badge, timestamp, and optional details.
 */
export function DriftTimeline({ events }: DriftTimelineProps) {
  if (events.length === 0) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-6">
        <h3 className="text-sm font-medium text-slate-700">Drift Event History</h3>
        <div className="mt-8 flex h-24 items-center justify-center text-sm text-slate-400">
          No drift events recorded.
        </div>
      </div>
    )
  }

  return (
    <div className="rounded-lg border border-slate-200 bg-white p-6">
      <h3 className="mb-4 text-sm font-medium text-slate-700">Drift Event History</h3>
      <div className="relative">
        {/* Vertical line */}
        <div className="absolute left-3 top-2 bottom-2 w-px bg-slate-200" />

        <ul className="space-y-4">
          {events.map((event) => {
            const style = getSeverityStyle(event.severity)
            let formattedDate: string
            try {
              formattedDate = format(parseISO(event.detected_at), 'MMM d, yyyy HH:mm')
            } catch {
              formattedDate = event.detected_at
            }

            return (
              <li key={event.id} className="relative flex gap-4 pl-8">
                {/* Dot on the timeline */}
                <span
                  className={clsx(
                    'absolute left-1.5 top-1.5 h-3 w-3 rounded-full ring-2 ring-white',
                    style.dot,
                  )}
                />
                <div className="flex-1 rounded-md border border-slate-100 bg-slate-50 p-3">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <span className="text-sm font-medium text-slate-700">
                        {event.event_type.replace(/_/g, ' ')}
                      </span>
                      <span
                        className={clsx(
                          'rounded-full px-2 py-0.5 text-xs font-medium',
                          style.badge,
                          style.badgeBg,
                        )}
                      >
                        {event.severity}
                      </span>
                    </div>
                    <span className="text-xs text-slate-400">{formattedDate}</span>
                  </div>
                  {event.details && Object.keys(event.details).length > 0 && (
                    <p className="mt-1 text-xs text-slate-500">
                      {JSON.stringify(event.details)}
                    </p>
                  )}
                </div>
              </li>
            )
          })}
        </ul>
      </div>
    </div>
  )
}
