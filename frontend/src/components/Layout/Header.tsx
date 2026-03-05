import type { SystemStatus } from '../../types'
import { StatusBadge } from './StatusBadge'

interface HeaderProps {
  systemStatus: SystemStatus
}

/** Top bar with application title and global system status indicator. */
export function Header({ systemStatus }: HeaderProps) {
  return (
    <header className="flex h-14 items-center justify-between border-b border-slate-200 bg-white px-6">
      <h1 className="text-lg font-semibold text-purple-900 tracking-tight">
        DemandSense
      </h1>
      <div className="flex items-center gap-3">
        <span className="text-xs text-slate-500">System</span>
        <StatusBadge status={systemStatus} size="md" />
      </div>
    </header>
  )
}
