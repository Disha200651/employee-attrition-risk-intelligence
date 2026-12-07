import { useEffect, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { AlertCircle, BarChart3, Info, Loader2, Sparkles, Target } from 'lucide-react'
import { api } from '../api/client'

const MODEL_ORDER = ['Logistic Regression', 'Decision Tree', 'Random Forest', 'XGBoost']
const MODEL_COLORS = {
  'Logistic Regression': '#4f46e5',
  'Decision Tree': '#db2777',
  'Random Forest': '#059669',
  XGBoost: '#d97706',
}
const METRICS = [
  { key: 'precision', label: 'Precision' },
  { key: 'recall', label: 'Recall' },
  { key: 'f1_score', label: 'F1-Score' },
  { key: 'roc_auc', label: 'ROC-AUC' },
]

const axisTick = { fill: '#64748b', fontSize: 11 }

const round4 = (value) => Number(value.toFixed(4))

/**
 * Put the raw and calibrated reliability curves on one shared x grid so a single
 * LineChart can draw both against the diagonal reference line.
 */
function mergeCurves(rawCurve, calibratedCurve) {
  if (!rawCurve?.length || !calibratedCurve?.length) return []
  const xs = [
    ...new Set(
      [...rawCurve, ...calibratedCurve].map((point) => point.mean_predicted),
    ),
  ].sort((a, b) => a - b)

  const valueAt = (curve, x) => {
    const sorted = [...curve].sort((a, b) => a.mean_predicted - b.mean_predicted)
    if (x <= sorted[0].mean_predicted) return sorted[0].actual_rate
    const last = sorted[sorted.length - 1]
    if (x >= last.mean_predicted) return last.actual_rate
    for (let index = 1; index < sorted.length; index += 1) {
      const left = sorted[index - 1]
      const right = sorted[index]
      if (x <= right.mean_predicted) {
        const span = right.mean_predicted - left.mean_predicted || 1
        return (
          left.actual_rate +
          ((x - left.mean_predicted) / span) * (right.actual_rate - left.actual_rate)
        )
      }
    }
    return last.actual_rate
  }

  return xs.map((x) => ({
    predicted: round4(x),
    raw: round4(valueAt(rawCurve, x)),
    calibrated: round4(valueAt(calibratedCurve, x)),
  }))
}

function DriverChart({ data, color, label }) {
  return (
    <div className="h-[260px]">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
          data={data}
          layout="vertical"
          margin={{ left: 0, right: 36, top: 4, bottom: 4 }}
        >
          <CartesianGrid horizontal={false} stroke="#e3e9f2" />
          <XAxis type="number" hide />
          <YAxis
            type="category"
            dataKey="feature"
            width={148}
            tick={axisTick}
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
                  <div className="font-semibold text-ink">{item.feature}</div>
                  <div>
                    {label}: {item.value.toFixed(4)}
                  </div>
                </div>
              )
            }}
          />
          <Bar dataKey="value" radius={[0, 4, 4, 0]} barSize={13}>
            {data.map((entry) => (
              <Cell key={entry.feature} fill={color} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

export default function ModelBenchmark() {
  const [comparison, setComparison] = useState(null)
  const [insights, setInsights] = useState(null)
  const [calibration, setCalibration] = useState(null)
  const [calibrationError, setCalibrationError] = useState('')
  const [error, setError] = useState('')

  useEffect(() => {
    let cancelled = false
    ;(async () => {
      try {
        const [comparisonPayload, insightsPayload] = await Promise.all([
          api.comparison(),
          api.insights(),
        ])
        if (!cancelled) {
          setComparison(comparisonPayload)
          setInsights(insightsPayload)
        }
      } catch (requestError) {
        if (!cancelled) setError(requestError.message)
      }

      // The calibration card degrades on its own so an older artefact set
      // cannot take down the whole benchmark tab.
      try {
        const calibrationPayload = await api.calibration()
        if (!cancelled) setCalibration(calibrationPayload)
      } catch (requestError) {
        if (!cancelled) setCalibrationError(requestError.message)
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

  if (!comparison || !insights) {
    return (
      <div className="flex h-60 items-center justify-center gap-2 text-muted">
        <Loader2 className="h-5 w-5 animate-spin" aria-hidden="true" />
        Loading held-out metrics and feature importances…
      </div>
    )
  }

  const models = comparison.models
  const primary = comparison.primary_model
  const metricChart = METRICS.map((metric) => {
    const row = { metric: metric.label }
    for (const name of MODEL_ORDER) row[name] = models[name][metric.key]
    return row
  })

  const shapTop = insights.global_shap_importance.slice(0, 10).map((item) => ({
    feature: item.feature,
    value: item.mean_abs_shap,
  }))
  const permutationTop = insights.permutation_importance
    .filter((item) => item.importance_mean > 0)
    .slice(0, 10)
    .map((item) => ({ feature: item.feature, value: item.importance_mean }))

  const shapNames = shapTop.slice(0, 4).map((item) => item.feature)
  const permutationNames = permutationTop.slice(0, 3).map((item) => item.feature)
  const bestAlternative = MODEL_ORDER.filter((name) => name !== primary).sort(
    (a, b) => models[b].roc_auc - models[a].roc_auc,
  )[0]

  const reliabilityChart = calibration
    ? mergeCurves(calibration.raw.curve, calibration.calibrated.curve)
    : []
  const borderlineBins = calibration
    ? [...calibration.raw.curve]
        .sort(
          (a, b) =>
            Math.abs(a.mean_predicted - 0.5) - Math.abs(b.mean_predicted - 0.5),
        )
        .slice(0, 3)
        .sort((a, b) => a.mean_predicted - b.mean_predicted)
    : []
  const asPercent = (value) => `${(value * 100).toFixed(1)}%`

  return (
    <div className="space-y-5">
      <section className="rounded-2xl border border-line bg-surface p-5 shadow-card">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <h2 className="flex items-center gap-2 text-base font-semibold text-ink">
            <BarChart3 className="h-4 w-4 text-accent" aria-hidden="true" />
            Held-out test benchmark
          </h2>
          <span className="rounded-full border border-accent-line bg-accent-soft px-3 py-1 text-xs font-semibold text-accent">
            Primary model: {primary}
          </span>
        </div>

        <div className="mb-5 overflow-x-auto">
          <table className="w-full min-w-[680px] border-collapse text-sm">
            <thead>
              <tr className="border-b border-line text-left text-[11px] uppercase tracking-wide text-muted">
                <th className="py-2 pr-3 font-medium">Model</th>
                <th className="py-2 pr-3 text-right font-medium">Precision</th>
                <th className="py-2 pr-3 text-right font-medium">Recall</th>
                <th className="py-2 pr-3 text-right font-medium">F1-Score</th>
                <th className="py-2 pr-3 text-right font-medium">ROC-AUC</th>
                <th className="py-2 pr-3 text-right font-medium">5-fold CV AUC</th>
                <th className="py-2 text-right font-medium">TN / FP / FN / TP</th>
              </tr>
            </thead>
            <tbody>
              {MODEL_ORDER.map((name) => {
                const model = models[name]
                const isPrimary = name === primary
                return (
                  <tr
                    key={name}
                    className={`border-b border-line/70 ${
                      isPrimary ? 'bg-accent-soft/70' : ''
                    }`}
                  >
                    <td className="py-2.5 pr-3">
                      <span className="flex items-center gap-2 font-medium text-ink">
                        <span
                          className="h-2 w-2 rounded-full"
                          style={{ backgroundColor: MODEL_COLORS[name] }}
                        />
                        {name}
                        {isPrimary && (
                          <span className="rounded-full border border-accent-line bg-white px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-accent">
                            primary
                          </span>
                        )}
                      </span>
                    </td>
                    <td className="py-2.5 pr-3 text-right tabular-nums text-ink/90">
                      {model.precision.toFixed(3)}
                    </td>
                    <td className="py-2.5 pr-3 text-right tabular-nums text-ink/90">
                      {model.recall.toFixed(3)}
                    </td>
                    <td className="py-2.5 pr-3 text-right tabular-nums text-ink/90">
                      {model.f1_score.toFixed(3)}
                    </td>
                    <td className="py-2.5 pr-3 text-right font-semibold tabular-nums text-ink">
                      {model.roc_auc.toFixed(3)}
                    </td>
                    <td className="py-2.5 pr-3 text-right tabular-nums text-muted">
                      {model.cv.roc_auc_mean.toFixed(3)} ± {model.cv.roc_auc_std.toFixed(3)}
                    </td>
                    <td className="py-2.5 text-right tabular-nums text-muted">
                      {model.confusion_matrix.tn} / {model.confusion_matrix.fp} /{' '}
                      {model.confusion_matrix.fn} / {model.confusion_matrix.tp}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>

        <div className="h-[280px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={metricChart} margin={{ top: 8, right: 8, left: -12, bottom: 4 }}>
              <CartesianGrid vertical={false} stroke="#e3e9f2" />
              <XAxis dataKey="metric" tick={axisTick} axisLine={false} tickLine={false} />
              <YAxis domain={[0, 1]} tick={axisTick} axisLine={false} tickLine={false} />
              <Tooltip
                cursor={{ fill: 'rgba(79,70,229,0.06)' }}
                content={({ active, payload, label }) => {
                  if (!active || !payload?.length) return null
                  return (
                    <div className="rounded-lg border border-line bg-white px-3 py-2 text-xs text-ink shadow-card">
                      <div className="mb-1 font-semibold text-ink">{label}</div>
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
              <Legend wrapperStyle={{ fontSize: 11, color: '#64748b' }} />
              {MODEL_ORDER.map((name) => (
                <Bar
                  key={name}
                  dataKey={name}
                  fill={MODEL_COLORS[name]}
                  radius={[3, 3, 0, 0]}
                  barSize={14}
                />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
        <p className="mt-2 text-[11px] text-muted">
          Thresholded metrics use the 0.50 decision threshold on the 294-row held-out test split; CV
          AUC is 5-fold stratified cross-validation on the training split only.
        </p>
      </section>

      {calibrationError && (
        <div className="flex items-start gap-2 rounded-xl border border-risk-mod-line bg-risk-mod-bg p-4 text-sm text-risk-mod">
          <Info className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <span>
            Calibration card unavailable: {calibrationError} Re-run{' '}
            <code className="rounded border border-line bg-white px-1.5 py-0.5 text-xs">
              python ml/evaluate.py
            </code>{' '}
            and restart the API.
          </span>
        </div>
      )}

      {calibration && (
        <section className="rounded-2xl border border-line bg-surface p-5 shadow-card">
          <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
            <h2 className="flex items-center gap-2 text-base font-semibold text-ink">
              <Target className="h-4 w-4 text-accent" aria-hidden="true" />
              Calibration &amp; reliability
            </h2>
            <span className="rounded-full border border-accent-line bg-accent-soft px-3 py-1 text-xs font-semibold text-accent">
              Brier {calibration.raw.brier_score.toFixed(4)}
            </span>
          </div>
          <p className="mb-4 text-xs leading-relaxed text-muted">
            Is a 0.30 score really 30%? Each point below bins the {calibration.test_rows}{' '}
            test employees and compares the mean predicted probability with how often they
            actually left. The dashed line is perfect reliability — points below it are
            over-confident, so a raw score overstates risk.
          </p>

          <div className="mb-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl border border-line bg-page p-3">
              <div className="text-[11px] font-medium uppercase tracking-wide text-muted">
                Brier — raw scores
              </div>
              <div className="mt-0.5 text-xl font-semibold tabular-nums text-ink">
                {calibration.raw.brier_score.toFixed(4)}
              </div>
              <div className="mt-0.5 text-[11px] text-muted">
                Skill {calibration.raw.brier_skill_score.toFixed(3)} vs a blind forecast
              </div>
            </div>
            <div className="rounded-xl border border-accent-line bg-accent-soft p-3">
              <div className="text-[11px] font-medium uppercase tracking-wide text-accent">
                Brier — calibrated
              </div>
              <div className="mt-0.5 text-xl font-semibold tabular-nums text-accent">
                {calibration.calibrated.brier_score.toFixed(4)}
              </div>
              <div className="mt-0.5 text-[11px] text-accent/80">
                {calibration.calibrated.method} · skill{' '}
                {calibration.calibrated.brier_skill_score.toFixed(3)}
              </div>
            </div>
            <div className="rounded-xl border border-line bg-page p-3">
              <div className="text-[11px] font-medium uppercase tracking-wide text-muted">
                Brier — base rate only
              </div>
              <div className="mt-0.5 text-xl font-semibold tabular-nums text-ink">
                {calibration.base_rate_brier.toFixed(4)}
              </div>
              <div className="mt-0.5 text-[11px] text-muted">
                {asPercent(calibration.base_rate)} of these rows left — the honest baseline
              </div>
            </div>
            <div className="rounded-xl border border-line bg-page p-3">
              <div className="text-[11px] font-medium uppercase tracking-wide text-muted">
                ROC-AUC before → after
              </div>
              <div className="mt-0.5 text-xl font-semibold tabular-nums text-ink">
                {calibration.raw.roc_auc.toFixed(3)} →{' '}
                {calibration.calibrated.roc_auc.toFixed(3)}
              </div>
              <div className="mt-0.5 text-[11px] text-muted">
                Better probabilities cost a little ranking quality
              </div>
            </div>
          </div>

          <div className="mb-5 overflow-x-auto">
            <table className="w-full min-w-[520px] border-collapse text-sm">
              <thead>
                <tr className="border-b border-line text-left text-[11px] uppercase tracking-wide text-muted">
                  <th className="py-2 pr-3 font-medium">Model</th>
                  <th className="py-2 pr-3 text-right font-medium">Brier</th>
                  <th className="py-2 pr-3 text-right font-medium">Skill vs base rate</th>
                  <th className="py-2 text-right font-medium">ROC-AUC</th>
                </tr>
              </thead>
              <tbody>
                {MODEL_ORDER.map((name) => {
                  const row = calibration.models[name]
                  return (
                    <tr
                      key={name}
                      className={`border-b border-line/70 ${
                        name === primary ? 'bg-accent-soft/70' : ''
                      }`}
                    >
                      <td className="py-2 pr-3 font-medium text-ink">{name}</td>
                      <td className="py-2 pr-3 text-right tabular-nums text-ink/90">
                        {row.brier_score.toFixed(4)}
                      </td>
                      <td
                        className={`py-2 pr-3 text-right tabular-nums ${
                          row.brier_skill_score > 0 ? 'text-risk-low' : 'text-risk-high'
                        }`}
                      >
                        {row.brier_skill_score > 0 ? '+' : ''}
                        {row.brier_skill_score.toFixed(3)}
                      </td>
                      <td className="py-2 text-right tabular-nums text-ink/90">
                        {row.roc_auc.toFixed(3)}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>

          <div className="h-[300px]">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart
                data={reliabilityChart}
                margin={{ top: 8, right: 16, left: -14, bottom: 4 }}
              >
                <CartesianGrid stroke="#e3e9f2" />
                <XAxis
                  type="number"
                  dataKey="predicted"
                  domain={[0, 1]}
                  tick={axisTick}
                  axisLine={false}
                  tickLine={false}
                  tickFormatter={(value) => Number(value).toFixed(1)}
                />
                <YAxis
                  domain={[0, 1]}
                  tick={axisTick}
                  axisLine={false}
                  tickLine={false}
                  tickFormatter={(value) => Number(value).toFixed(1)}
                />
                <Tooltip
                  content={({ active, payload, label }) => {
                    if (!active || !payload?.length) return null
                    return (
                      <div className="rounded-lg border border-line bg-white px-3 py-2 text-xs text-ink shadow-card">
                        <div className="mb-1 font-semibold text-ink">
                          predicted {Number(label).toFixed(2)}
                        </div>
                        {payload.map((item) => (
                          <div key={item.dataKey} className="flex justify-between gap-4">
                            <span style={{ color: item.color }}>{item.name}</span>
                            <span className="tabular-nums">
                              {Number(item.value).toFixed(3)}
                            </span>
                          </div>
                        ))}
                      </div>
                    )
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <ReferenceLine
                  segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]}
                  stroke="#94a3b8"
                  strokeDasharray="4 4"
                  label={{
                    value: 'perfect reliability',
                    fill: '#64748b',
                    fontSize: 10,
                    position: 'insideTopLeft',
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="raw"
                  name={`Raw ${primary}`}
                  stroke="#0284c7"
                  strokeWidth={2}
                  dot={{ r: 2.5 }}
                />
                <Line
                  type="monotone"
                  dataKey="calibrated"
                  name={`Calibrated (${calibration.calibrated.method})`}
                  stroke="#4f46e5"
                  strokeWidth={2}
                  dot={{ r: 2.5 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <p className="mt-1 flex justify-between text-[11px] text-muted">
            <span>Predicted probability (binned, quantile bins) →</span>
            <span>↑ observed attrition rate</span>
          </p>

          <h3 className="mb-2 mt-5 text-sm font-semibold text-ink">
            How uncertain is a borderline score?
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[480px] border-collapse text-sm">
              <thead>
                <tr className="border-b border-line text-left text-[11px] uppercase tracking-wide text-muted">
                  <th className="py-2 pr-3 font-medium">Binned prediction</th>
                  <th className="py-2 pr-3 text-right font-medium">Observed rate</th>
                  <th className="py-2 pr-3 text-right font-medium">95% interval</th>
                  <th className="py-2 text-right font-medium">Rows</th>
                </tr>
              </thead>
              <tbody>
                {borderlineBins.map((bin) => (
                  <tr
                    key={bin.mean_predicted}
                    className="border-b border-line/70"
                  >
                    <td className="py-2 pr-3 font-medium tabular-nums text-ink">
                      {bin.mean_predicted.toFixed(2)}
                    </td>
                    <td className="py-2 pr-3 text-right tabular-nums text-ink/90">
                      {asPercent(bin.actual_rate)}
                    </td>
                    <td className="py-2 pr-3 text-right tabular-nums text-muted">
                      {asPercent(bin.actual_lower)}–{asPercent(bin.actual_upper)}
                    </td>
                    <td className="py-2 text-right tabular-nums text-muted">
                      {bin.count}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <p className="mt-3 rounded-lg border border-line bg-page p-3 text-xs leading-relaxed text-muted">
            <span className="font-semibold text-ink/90">Read the intervals, not the point. </span>
            {calibration.note} The simulator still serves the raw probability, so treat a
            borderline score as a prompt for a conversation — not a forecast. The calibrator was
            fitted on training rows only ({calibration.selection_rows} rows used to choose it), and
            the test set was only scored.
          </p>
        </section>
      )}

      <section className="grid gap-5 lg:grid-cols-2">
        <div className="rounded-2xl border border-line bg-surface p-5 shadow-card">
          <h2 className="mb-1 text-base font-semibold text-ink">
            Global SHAP importance
          </h2>
          <p className="mb-3 text-xs text-muted">
            Mean |SHAP| over the test set — average magnitude of each factor&apos;s push on the risk
            score.
          </p>
          <DriverChart data={shapTop} color="#4f46e5" label="mean |SHAP|" />
        </div>
        <div className="rounded-2xl border border-line bg-surface p-5 shadow-card">
          <h2 className="mb-1 text-base font-semibold text-ink">
            Permutation importance
          </h2>
          <p className="mb-3 text-xs text-muted">
            Drop in test ROC-AUC when a feature is shuffled — how much the model relies on it.
          </p>
          <DriverChart data={permutationTop} color="#0284c7" label="Δ ROC-AUC" />
        </div>
      </section>

      <section className="rounded-2xl border border-line bg-surface p-5 shadow-card">
        <h2 className="mb-3 flex items-center gap-2 text-base font-semibold text-ink">
          <Sparkles className="h-4 w-4 text-accent" aria-hidden="true" />
          What this means in plain English
        </h2>
        <ul className="space-y-2 text-sm leading-relaxed text-ink/90">
          <li>
            <span className="font-semibold text-ink">Overtime is the strongest signal.</span>{' '}
            <span className="text-muted">
              The leading SHAP driver ({shapTop[0]?.feature}) and the leading permutation driver (
              {permutationTop[0]?.feature}) agree: sustained extra hours are the biggest
              learned association with attrition — a workload and staffing question first, not a
              character trait.
            </span>
          </li>
          <li>
            <span className="font-semibold text-ink">Satisfaction and stability compound.</span>{' '}
            <span className="text-muted">
              The learned patterns centre on {shapNames.slice(1).join(', ') || 'satisfaction and tenure'}
              , while permutation importance highlights{' '}
              {permutationNames.slice(1).join(', ') || 'the same factors'} — low satisfaction,
              short tenure and long gaps since promotion all raise risk.
            </span>
          </li>
          <li>
            <span className="font-semibold text-ink">
              {primary} wins on the held-out set.
            </span>{' '}
            <span className="text-muted">
              {primary} reaches {models[primary].roc_auc.toFixed(3)} ROC-AUC and{' '}
              {models[primary].f1_score.toFixed(3)} F1, ahead of the next best ensemble (
              {bestAlternative}, {models[bestAlternative].roc_auc.toFixed(3)} ROC-AUC). Logistic
              Regression remains a strong, more transparent baseline at{' '}
              {models['Logistic Regression'].roc_auc.toFixed(3)} ROC-AUC.
            </span>
          </li>
          <li>
            <span className="font-semibold text-ink">Importance is not causation.</span>{' '}
            <span className="text-muted">
              These are associations learned from a small synthetic sample. They tell you where to
              look, not what to change without asking employees directly.
            </span>
          </li>
        </ul>
      </section>
    </div>
  )
}
