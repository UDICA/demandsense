import { clsx } from 'clsx'
import type { SystemStatus } from '../../types'

interface StatusBadgeProps {
  status: SystemStatus
  label?: string
  size?: 'sm' | 'md'
}

const statusConfig: Record<SystemStatus, { bg: string; text: string; dot: string; defaultLabel: string }> = {
  healthy: {
    bg: 'bg-lime-50 border-lime-200',
    text: 'text-lime-700',
    dot: 'bg-lime-500',
    defaultLabel: 'Healthy',
  },
  warning: {
    bg: 'bg-yellow-50 border-yellow-200',
    text: 'text-yellow-700',
    dot: 'bg-yellow-500',
    defaultLabel: 'Warning',
  },
  critical: {
    bg: 'bg-red-50 border-red-200',
    text: 'text-red-700',
    dot: 'bg-red-500',
    defaultLabel: 'Critical',
  },
  retraining: {
    bg: 'bg-purple-50 border-purple-200',
    text: 'text-purple-700',
    dot: 'bg-purple-500',
    defaultLabel: 'Retraining',
  },
}

/** Small pill badge that displays system status with color-coded indicator. */
export function StatusBadge({ status, label, size = 'sm' }: StatusBadgeProps) {
  const config = statusConfig[status]
  return (
    <span
      className={clsx(
        'inline-flex items-center gap-1.5 rounded-full border font-medium',
        config.bg,
        config.text,
        size === 'sm' ? 'px-2 py-0.5 text-xs' : 'px-3 py-1 text-sm',
      )}
    >
      <span className={clsx('inline-block rounded-full', config.dot, size === 'sm' ? 'h-1.5 w-1.5' : 'h-2 w-2')} />
      {label ?? config.defaultLabel}
    </span>
  )
}
