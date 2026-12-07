import { useEffect, useMemo, useState } from 'react'
import {
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { AlertCircle, Gauge, Loader2, RotateCcw, UserRound } from 'lucide-react'
import { api } from '../api/client'

const TIER_STYLES = {
  'High Risk': {
    badge: 'border-risk-high-line bg-risk-high-bg text-risk-high',
    stroke: '#e5484d',
    text: 'text-risk-high',
  },
  'Moderate Risk': {
    badge: 'border-risk-mod-line bg-risk-mod-bg text-risk-mod',
    stroke: '#d97706',
    text: 'text-risk-mod',
  },
  'Low Risk': {
    badge: 'border-risk-low-line bg-risk-low-bg text-risk-low',
    stroke: '#059669',
    text: 'text-risk-low',
  },
}

const FIELDS = [
  { key: 'Age', label: 'Age', type: 'number', min: 18, max: 65, step: 1 },
  { key: 'MonthlyIncome', label: 'Monthly Income', type: 'number', min: 0, step: 1 },
  {
    key: 'JobSatisfaction',
    label: 'Job Satisfaction (1-4)',
    type: 'select',
    options: ['1', '2', '3', '4'],
  },
  { key: 'OverTime', label: 'OverTime', type: 'select', options: ['Yes', 'No'] },
  { key: 'TotalWorkingYears', label: 'Total Working Years', type: 'number', min: 0, max: 50 },
  { key: 'YearsAtCompany', label: 'Years at Company', type: 'number', min: 0, max: 40 },
  {
    key: 'YearsSinceLastPromotion',
    label: 'Years Since Last Promotion',
    type: 'number',
    min: 0,
    max: 20,
  },
  {
    key: 'WorkLifeBalance',
    label: 'Work Life Balance (1-4)',
    type: 'select',
    options: ['1', '2', '3', '4'],
  },
  {
    key: 'EnvironmentSatisfaction',
    label: 'Environment Satisfaction (1-4)',
    type: 'select',
    options: ['1', '2', '3', '4'],
  },
  { key: 'Department', label: 'Department', type: 'select' },
  { key: 'JobRole', label: 'Job Role', type: 'select' },
  { key: 'MaritalStatus', label: 'Marital Status', type: 'select' },
  { key: 'DistanceFromHome', label: 'Distance From Home', type: 'number', min: 0, max: 40 },
]

function initialEmployee(metadata) {
  const base = {};
  for (const feature of metadata.feature_names) {
    base[feature] =
      metadata.numeric_defaults[feature] ?? metadata.categorical_defaults[feature] ?? ''
  }
  return base
}

function ProbabilityGauge({ probability, tier }) {
  const size = 260
  const stroke = 20
  const radius = (size - stroke) / 2
  const arc = Math.PI * radius
  const style = TIER_STYLES[tier] ?? TIER_STYLES['Low Risk']
  const clamped = Math.min(Math.max(probability, 0), 1)

  return (
    <div className="flex flex-col items-center">
      <svg
        viewBox={`0 0 ${size} ${size / 2 + 34}`}
        className="w-full max-w-[260px]"
        role="img"
        aria-label={`Attrition probability ${(clamped * 100).toFixed(1)} percent`}
      >
        <path
          d={`M ${stroke / 2} ${size / 2} A ${radius} ${radius} 0 0 1 ${size - stroke / 2} ${size / 2}`}
          fill="none"
          stroke="#e8edf5"
          strokeWidth={stroke}
          strokeLinecap="round"
        />
        <path
          d={`M ${stroke / 2} ${size / 2} A ${radius} ${radius} 0 0 1 ${size - stroke / 2} ${size / 2}`}
          fill="none"
          stroke={style.stroke}
          strokeWidth={stroke}
          strokeLinecap="round"
          strokeDasharray={`${clamped * arc} ${arc}`}
          className="transition-all duration-500"
        />
        <text
          x={size / 2}
          y={size / 2 - 18}
          textAnchor="middle"
          className="fill-ink"
          style={{ fontSize: 44, fontWeight: 700 }}
        >
          {(clamped * 100).toFixed(1)}%
        </text>
        <text
          x={size / 2}
          y={size / 2 + 6}
          textAnchor="middle"
          className="fill-muted"
          style={{ fontSize: 13 }}
        >
          attrition probability
        </text>
      </svg>
      <span
        className={`mt-3 rounded-full border px-4 py-1 text-sm font-semibold ${style.badge}`}
      >
        {tier}
      </span>
    </div>
  )
}

export default function RiskSimulator({ metadata }) {
  const [employee, setEmployee] = useState(() => initialEmployee(metadata))
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)

  const options = useMemo(
    () => ({
      Department: metadata.category_values.Department ?? [],
      JobRole: metadata.category_values.JobRole ?? [],
      MaritalStatus: metadata.category_values.MaritalStatus ?? [],
    }),
    [metadata],
  )

  useEffect(() => {
    let cancelled = false
    const timer = setTimeout(async () => {
      try {
        setLoading(true)
        const payload = await api.predict(employee, 0.5)
        if (!cancelled) {
          setResult(payload)
          setError('')
        }
      } catch (requestError) {
        if (!cancelled) setError(requestError.message)
      } finally {
        if (!cancelled) setLoading(false)
      }
    }, 260)

    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [employee])

  const update = (key, value) => setEmployee((current) => ({ ...current, [key]: value }))

  const applyPreset = (preset) => {
    setEmployee(initialEmployee(metadata))
    setEmployee((current) => {
      const next = { ...current }
      for (const [key, value] of Object.entries(preset.employee)) {
        if (key in next) next[key] = value
      }
      return next
    })
  }

  const drivers = (result?.top_local_drivers ?? []).map((driver) => ({
    name: driver.feature,
    magnitude: Math.abs(driver.shap_value),
    shap: driver.shap_value,
    direction: driver.direction,
    value: driver.value,
  }))

  return (
    <div className="grid gap-5 lg:grid-cols-[1.15fr_1fr]">
      <section className="rounded-2xl border border-line bg-surface p-5 shadow-card">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <h2 className="flex items-center gap-2 text-base font-semibold text-ink">
            <UserRound className="h-4 w-4 text-accent" aria-hidden="true" />
            Employee profile
          </h2>
          <button
            type="button"
            onClick={() => setEmployee(initialEmployee(metadata))}
            className="flex items-center gap-1.5 rounded-lg border border-line px-2.5 py-1.5 text-xs font-medium text-ink/90 transition hover:border-accent-line hover:text-ink"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            Reset to Medians
          </button>
        </div>

        <div className="mb-4 flex flex-wrap gap-2">
          {metadata.presets
            .filter((preset) => preset.id !== 'medians')
            .map((preset) => (
              <button
                key={preset.id}
                type="button"
                onClick={() => applyPreset(preset)}
                title={preset.description}
                className="rounded-lg border border-accent-line bg-accent-soft px-3 py-1.5 text-xs font-medium text-accent transition hover:bg-accent-line/60"
              >
                {preset.label}
              </button>
            ))}
        </div>

        <div className="grid gap-3 sm:grid-cols-2">
          {FIELDS.map((field) => (
            <label key={field.key} className="flex flex-col gap-1">
              <span className="text-[11px] font-medium uppercase tracking-wide text-muted">
                {field.label}
              </span>
              {field.type === 'select' ? (
                <select
                  value={String(employee[field.key] ?? '')}
                  onChange={(event) => update(field.key, event.target.value)}
                  className="rounded-lg border border-line bg-white px-3 py-2 text-sm text-ink outline-none transition focus:border-accent"
                >
                  {(field.options ?? options[field.key] ?? []).map((option) => (
                    <option key={option} value={option}>
                      {option}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  type="number"
                  min={field.min}
                  max={field.max}
                  step={field.step ?? 1}
                  value={employee[field.key] ?? ''}
                  onChange={(event) => {
                    const raw = event.target.value
                    update(field.key, raw === '' ? '' : Number(raw))
                  }}
                  className="rounded-lg border border-line bg-white px-3 py-2 text-sm text-ink outline-none transition focus:border-accent"
                />
              )}
            </label>
          ))}
        </div>
        <p className="mt-3 text-[11px] leading-relaxed text-muted">
          Fields you leave blank are filled with training-set medians / modes by the backend — the
          remaining HR columns (BusinessTravel, Gender, JobLevel, etc.) always use those defaults.
        </p>
      </section>

      <section className="flex flex-col gap-5">
        <div className="rounded-2xl border border-line bg-surface p-5 shadow-card">
          <h2 className="mb-1 flex items-center gap-2 text-base font-semibold text-ink">
            <Gauge className="h-4 w-4 text-accent" aria-hidden="true" />
            Predicted risk
          </h2>
          <p className="mb-4 text-xs text-muted">
            {result
              ? `Decision at threshold ${result.threshold_used.toFixed(2)} → predicted ${
                  result.predicted_attrition === 'Yes' ? 'attrition' : 'retention'
                }`
              : 'Scoring with the primary model…'}
          </p>

          {error ? (
            <div className="flex items-start gap-2 rounded-xl border border-risk-high-line bg-risk-high-bg p-3 text-sm text-risk-high">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              {error}
            </div>
          ) : result ? (
            <div className={loading ? 'opacity-60 transition' : 'transition'}>
              <ProbabilityGauge
                probability={result.attrition_probability}
                tier={result.risk_tier}
              />
            </div>
          ) : (
            <div className="flex h-40 items-center justify-center text-muted">
              <Loader2 className="h-5 w-5 animate-spin" aria-hidden="true" />
            </div>
          )}
        </div>

        {result && (
          <div className="rounded-2xl border border-line bg-surface p-5 shadow-card">
            <div className="mb-1 flex items-baseline justify-between gap-2">
              <h2 className="text-base font-semibold text-ink">What drives this score</h2>
              <span className="text-[11px] uppercase tracking-wide text-muted">
                local SHAP
              </span>
            </div>
            <p className="mb-3 text-xs text-muted">
              Red factors push risk up, green factors pull it down. Length = contribution.
            </p>
            <div className="h-[230px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={drivers} layout="vertical" margin={{ left: 4, right: 28 }}>
                  <XAxis type="number" hide />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={150}
                    tick={{ fill: '#64748b', fontSize: 11 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    cursor={{ fill: 'rgba(79,70,229,0.06)' }}
                    content={({ active, payload }) => {
                      if (!active || !payload?.length) return null
                      const item = payload[0].payload
                      return (
                        <div className="rounded-lg border border-line bg-white px-3 py-2 text-xs text-ink shadow-card">
                          <div className="font-semibold text-ink">{item.name}</div>
                          <div>value: {item.value}</div>
                          <div>
                            SHAP: {item.shap > 0 ? '+' : ''}
                            {item.shap.toFixed(4)} ({item.direction} risk)
                          </div>
                        </div>
                      )
                    }}
                  />
                  <Bar dataKey="magnitude" radius={[0, 4, 4, 0]} barSize={16}>
                    {drivers.map((driver) => (
                      <Cell
                        key={driver.name}
                        fill={driver.direction === 'increases' ? '#e5484d' : '#059669'}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
            <ul className="mt-3 space-y-1.5">
              {result.top_local_drivers.slice(0, 3).map((driver) => (
                <li key={driver.feature} className="text-xs text-muted">
                  <span className="font-medium text-ink">{driver.feature}</span> ={' '}
                  {driver.value} — {driver.direction} risk
                </li>
              ))}
            </ul>
          </div>
        )}

        <div className="rounded-2xl border border-warn-line bg-warn-bg p-4 shadow-card">
          <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-warn-ink">
            Responsible use
          </h3>
          <p className="text-xs leading-relaxed text-warn-ink/90">
            {result?.risk_disclaimer ??
              'Predictions indicate probabilistic risk, not certainty about an employee’s decision.'}
          </p>
        </div>
      </section>
    </div>
  )
}
