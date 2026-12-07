import { useEffect, useState } from 'react'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { AlertCircle, Loader2, SlidersHorizontal } from 'lucide-react'
import { api } from '../api/client'

const axisTick = { fill: '#64748b', fontSize: 11 }

function StatTile({ label, value, tone }) {
  return (
    <div className={`rounded-xl border p-3 ${tone}`}>
      <div className="text-[11px] font-medium uppercase tracking-wide opacity-80">{label}</div>
      <div className="mt-0.5 text-xl font-semibold tabular-nums">{value}</div>
    </div>
  )
}

function CaseCard({ study, tone }) {
  if (!study) return null
  return (
    <div className={`rounded-2xl border p-5 ${tone.border}`}>
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <h3 className={`text-sm font-semibold ${tone.text}`}>{study.label}</h3>
        <span className="rounded-full border border-line bg-page px-2 py-0.5 text-[11px] text-muted">
          employee #{study.employee_index} · p = {study.attrition_probability.toFixed(2)}
        </span>
      </div>
      <p className="mb-3 text-xs text-muted">
        Actual: <span className="font-semibold text-ink">{study.actual_attrition}</span> ·
        Predicted: <span className="font-semibold text-ink">{study.predicted_attrition}</span>
      </p>

      <dl className="mb-3 grid grid-cols-2 gap-x-4 gap-y-1 text-xs">
        {Object.entries(study.key_attributes)
          .slice(0, 8)
          .map(([key, value]) => (
            <div key={key} className="flex justify-between gap-2 border-b border-line/70 py-1">
              <dt className="text-muted">{key}</dt>
              <dd className="font-medium text-ink/90">{String(value)}</dd>
            </div>
          ))}
      </dl>

      <p className="mb-2 text-xs leading-relaxed text-ink/90">{study.reason}</p>
      <p className="rounded-lg border border-line bg-page p-2.5 text-xs leading-relaxed text-muted">
        <span className="font-semibold text-ink/90">Business cost: </span>
        {study.business_cost}
      </p>
    </div>
  )
}

export default function ThresholdErrorLab() {
  const [insights, setInsights] = useState(null)
  const [error, setError] = useState('')
  const [threshold, setThreshold] = useState(0.5)

  useEffect(() => {
    let cancelled = false
    ;(async () => {
      try {
        const payload = await api.insights()
        if (!cancelled) {
          setInsights(payload)
          setThreshold(payload.default_threshold)
        }
      } catch (requestError) {
        if (!cancelled) setError(requestError.message)
      }
    })()
    return () => {
      cancelled = true
    }
  }, [])

  if (error) {
    return (
      <div className="flex items-start gap-2 rounded-xl border border-risk-high-line bg-risk-high-bg p-4 text-sm text-risk-high">
        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
        {error}
      </div>
    )
  }

  if (!insights) {
    return (
      <div className="flex h-60 items-center justify-center gap-2 text-muted">
        <Loader2 className="h-5 w-5 animate-spin" aria-hidden="true" />
        Loading the threshold sweep…
      </div>
    )
  }

  const sweep = insights.threshold_sweep
  const point = sweep.reduce((closest, item) =>
    Math.abs(item.threshold - threshold) < Math.abs(closest.threshold - threshold)
      ? item
      : closest,
  )
  const best = insights.best_threshold_by_f1
  const totalPositives = point.tp + point.fn
  const totalNegatives = point.tn + point.fp

  return (
    <div className="space-y-5">
      <section className="rounded-2xl border border-line bg-surface p-5 shadow-card">
        <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 text-base font-semibold text-ink">
            <SlidersHorizontal className="h-4 w-4 text-accent" aria-hidden="true" />
            Threshold trade-off lab
          </h2>
          <span className="text-[11px] text-muted">
            Best F1 {best.f1.toFixed(3)} at threshold {best.threshold.toFixed(2)}
          </span>
        </div>
        <p className="mb-4 text-xs text-muted">
          The threshold turns a probability into a decision. Lower it and you flag more people
          (higher recall, more false alarms); raise it and you intervene less often but miss more
          people who leave.
        </p>

        <div className="mb-4">
          <div className="mb-1 flex items-center justify-between text-xs text-muted">
            <span>Decision threshold</span>
            <span className="font-semibold tabular-nums text-accent">
              {point.threshold.toFixed(2)}
            </span>
          </div>
          <input
            type="range"
            min="0.10"
            max="0.90"
            step="0.05"
            value={threshold}
            onChange={(event) => setThreshold(Number(event.target.value))}
            aria-label="Decision threshold"
            className="w-full cursor-pointer"
          />
          <div className="mt-1 flex justify-between text-[10px] text-muted">
            <span>0.10 — flag broadly</span>
            <span>0.50 — balanced</span>
            <span>0.90 — intervene rarely</span>
          </div>
        </div>

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <StatTile
            label="TP — flagged, did leave"
            value={point.tp}
            tone="border-risk-low-line bg-risk-low-bg text-risk-low"
          />
          <StatTile
            label="FP — flagged, stayed"
            value={point.fp}
            tone="border-risk-mod-line bg-risk-mod-bg text-risk-mod"
          />
          <StatTile
            label="FN — missed, did leave"
            value={point.fn}
            tone="border-risk-high-line bg-risk-high-bg text-risk-high"
          />
          <StatTile
            label="TN — cleared, stayed"
            value={point.tn}
            tone="border-line bg-page text-ink"
          />
        </div>

        <div className="mt-3 grid gap-3 sm:grid-cols-3">
          <StatTile
            label="Precision"
            value={point.precision.toFixed(3)}
            tone="border-line bg-surface text-ink"
          />
          <StatTile
            label="Recall"
            value={point.recall.toFixed(3)}
            tone="border-line bg-surface text-ink"
          />
          <StatTile
            label="F1-Score"
            value={point.f1.toFixed(3)}
            tone="border-line bg-surface text-ink"
          />
        </div>
        <p className="mt-2 text-[11px] text-muted">
          {totalPositives} employees actually left and {totalNegatives} stayed in the 294-row
          held-out test split.
        </p>
      </section>

      <section className="rounded-2xl border border-line bg-surface p-5 shadow-card">
        <h2 className="mb-3 text-base font-semibold text-ink">
          Precision / Recall / F1 across thresholds
        </h2>
        <div className="h-[280px]">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={sweep} margin={{ top: 8, right: 12, left: -14, bottom: 4 }}>
              <CartesianGrid stroke="#e3e9f2" />
              <XAxis
                dataKey="threshold"
                tick={axisTick}
                axisLine={false}
                tickLine={false}
                tickFormatter={(value) => Number(value).toFixed(2)}
              />
              <YAxis domain={[0, 1]} tick={axisTick} axisLine={false} tickLine={false} />
              <Tooltip
                content={({ active, payload, label }) => {
                  if (!active || !payload?.length) return null
                  return (
                    <div className="rounded-lg border border-line bg-white px-3 py-2 text-xs text-ink shadow-card">
                      <div className="mb-1 font-semibold text-ink">
                        threshold {Number(label).toFixed(2)}
                      </div>
                      {payload.map((item) => (
                        <div key={item.dataKey} className="flex justify-between gap-4">
                          <span style={{ color: item.color }}>{item.dataKey}</span>
                          <span className="tabular-nums">{Number(item.value).toFixed(3)}</span>
                        </div>
                      ))}
                    </div>
                  )
                }}
              />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <ReferenceLine
                x={point.threshold}
                stroke="#4f46e5"
                strokeDasharray="4 4"
                label={{ value: 'selected', fill: '#4f46e5', fontSize: 10, position: 'top' }}
              />
              <Line
                type="monotone"
                dataKey="precision"
                stroke="#0284c7"
                strokeWidth={2}
                dot={{ r: 2 }}
              />
              <Line
                type="monotone"
                dataKey="recall"
                stroke="#e5484d"
                strokeWidth={2}
                dot={{ r: 2 }}
              />
              <Line type="monotone" dataKey="f1" stroke="#059669" strokeWidth={2} dot={{ r: 2 }} />
            </LineChart>
          </ResponsiveContainer>
        </div>
        <p className="mt-2 text-[11px] leading-relaxed text-muted">
          Every point is computed from the primary model&apos;s test-set probabilities — nothing here
          is hardcoded.
        </p>
      </section>

      <section className="grid gap-5 lg:grid-cols-2">
        <div className="space-y-3">
          <h2 className="text-base font-semibold text-ink">False-positive trade-off</h2>
          <p className="text-xs leading-relaxed text-muted">
            Flagging someone who stays costs manager attention, survey fatigue and the discomfort of
            being treated as a flight risk. The upside: the check-in may still surface a real
            problem before it becomes attrition.
          </p>
          <CaseCard
            study={insights.error_analysis.false_positive}
            tone={{
              border: 'border-risk-mod-line bg-risk-mod-bg',
              text: 'text-risk-mod',
            }}
          />
        </div>
        <div className="space-y-3">
          <h2 className="text-base font-semibold text-ink">False-negative trade-off</h2>
          <p className="text-xs leading-relaxed text-muted">
            Missing someone who leaves means unexpected turnover: lost knowledge, backfill cost and a
            heavier load for the team. The upside of a stricter threshold: fewer needless
            conversations.
          </p>
          <CaseCard
            study={insights.error_analysis.false_negative}
            tone={{
              border: 'border-risk-high-line bg-risk-high-bg',
              text: 'text-risk-high',
            }}
          />
        </div>
      </section>
    </div>
  )
}
