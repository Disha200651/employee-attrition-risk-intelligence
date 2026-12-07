import { useEffect, useState } from 'react'
import { AlertCircle, BarChart3, FileSpreadsheet, Gauge, Loader2, SlidersHorizontal } from 'lucide-react'
import EthicsBanner from './components/EthicsBanner'
import RiskSimulator from './components/RiskSimulator'
import ModelBenchmark from './components/ModelBenchmark'
import ThresholdErrorLab from './components/ThresholdErrorLab'
import BatchScoring from './components/BatchScoring'
import { api } from './api/client'

const TABS = [
  { id: 'simulator', label: 'Risk Simulator', icon: Gauge },
  { id: 'benchmark', label: 'Model Benchmark', icon: BarChart3 },
  { id: 'threshold', label: 'Threshold & Errors', icon: SlidersHorizontal },
  { id: 'batch', label: 'Batch Scoring', icon: FileSpreadsheet },
]

export default function App() {
  const [metadata, setMetadata] = useState(null)
  const [error, setError] = useState('')
  const [tab, setTab] = useState('simulator')

  useEffect(() => {
    let cancelled = false
    ;(async () => {
      try {
        const payload = await api.metadata()
        if (!cancelled) setMetadata(payload)
      } catch (requestError) {
        if (!cancelled) setError(requestError.message)
      }
    })()
    return () => {
      cancelled = true
    }
  }, [])

  return (
    <div className="min-h-screen">
      <EthicsBanner />

      <header className="mx-auto max-w-7xl px-4 pb-2 pt-7">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <p className="text-[11px] font-semibold uppercase tracking-[0.18em] text-accent">
              People analytics workbench
            </p>
            <h1 className="mt-1 text-2xl font-bold tracking-tight text-ink sm:text-3xl">
              Employee Attrition Risk Intelligence
            </h1>
            <p className="mt-1.5 max-w-2xl text-sm leading-relaxed text-muted">
              Every score, benchmark and feature importance on this page is produced live by models
              trained on the IBM HR sample — probabilities, SHAP drivers and threshold trade-offs
              are computed on demand, never pre-baked.
            </p>
          </div>
          {metadata && (
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="rounded-full border border-accent-line bg-accent-soft px-3 py-1 font-semibold text-accent">
                Primary: {metadata.primary_model}
              </span>
              <span className="rounded-full border border-line bg-surface px-3 py-1 text-muted shadow-card">
                {metadata.train_rows} train / {metadata.test_rows} test rows
              </span>
            </div>
          )}
        </div>

        <nav className="mt-6 flex gap-1 overflow-x-auto border-b border-line pb-px">
          {TABS.map((item) => {
            const Icon = item.icon
            const active = tab === item.id
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setTab(item.id)}
                className={`flex shrink-0 items-center gap-2 rounded-t-lg border-b-2 px-3.5 py-2.5 text-sm font-medium transition ${
                  active
                    ? 'border-accent bg-accent-soft text-accent'
                    : 'border-transparent text-muted hover:text-ink'
                }`}
              >
                <Icon className="h-4 w-4" aria-hidden="true" />
                {item.label}
              </button>
            )
          })}
        </nav>
      </header>

      <main className="mx-auto max-w-7xl px-4 pb-14 pt-6">
        {error && (
          <div className="flex items-start gap-3 rounded-2xl border border-risk-high-line bg-risk-high-bg p-5 text-sm text-risk-high shadow-card">
            <AlertCircle className="mt-0.5 h-5 w-5 shrink-0" aria-hidden="true" />
            <div>
              <p className="font-semibold text-risk-high">{error}</p>
              <p className="mt-1.5 text-risk-high/85">
                Start the API with{' '}
                <code className="rounded border border-line bg-white px-1.5 py-0.5 text-xs">
                  cd backend &amp;&amp; uvicorn main:app --port 8000
                </code>{' '}
                and make sure the ML artefacts exist (run{' '}
                <code className="rounded border border-line bg-white px-1.5 py-0.5 text-xs">
                  python ml/train.py &amp;&amp; python ml/evaluate.py
                </code>
                ).
              </p>
            </div>
          </div>
        )}

        {!error && !metadata && (
          <div className="flex h-64 items-center justify-center gap-2 text-muted">
            <Loader2 className="h-5 w-5 animate-spin" aria-hidden="true" />
            Loading model metadata from the API…
          </div>
        )}

        {metadata && (
          <>
            {tab === 'simulator' && <RiskSimulator metadata={metadata} />}
            {tab === 'benchmark' && <ModelBenchmark />}
            {tab === 'threshold' && <ThresholdErrorLab />}
            {tab === 'batch' && <BatchScoring metadata={metadata} />}
          </>
        )}
      </main>

      <footer className="border-t border-line bg-surface/70 px-4 py-6">
        <p className="mx-auto max-w-7xl text-[11px] leading-relaxed text-muted">
          Trained on the IBM HR Analytics sample (fictional employees, 1,470 records). Scores are
          probabilities for prioritising support — not judgments about people. Publish an internal
          notice, keep access limited to HR, and never use scores for disciplinary action.
        </p>
      </footer>
    </div>
  )
}
