import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import { Header } from './components/Layout/Header'
import { Sidebar } from './components/Layout/Sidebar'
import { ForecastPage } from './pages/ForecastPage'
import { DriftPage } from './pages/DriftPage'
import { ModelsPage } from './pages/ModelsPage'
import { SystemPage } from './pages/SystemPage'
import { useDrift } from './hooks/useDrift'

function DashboardLayout() {
  const { status } = useDrift()
  const systemStatus = status?.overall_status ?? 'healthy'

  return (
    <div className="flex h-screen overflow-hidden bg-gray-50">
      <Sidebar />
      <div className="flex flex-1 flex-col overflow-hidden">
        <Header systemStatus={systemStatus} />
        <main className="flex-1 overflow-y-auto p-6">
          <Routes>
            <Route path="/forecast" element={<ForecastPage />} />
            <Route path="/drift" element={<DriftPage />} />
            <Route path="/models" element={<ModelsPage />} />
            <Route path="/system" element={<SystemPage />} />
            <Route path="*" element={<Navigate to="/forecast" replace />} />
          </Routes>
        </main>
      </div>
    </div>
  )
}

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/*" element={<DashboardLayout />} />
      </Routes>
    </BrowserRouter>
  )
}

export default App
