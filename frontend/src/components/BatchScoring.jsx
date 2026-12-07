import { useRef, useState } from 'react'
import { AlertCircle, ArrowDownToLine, FileSpreadsheet, Loader2, Upload } from 'lucide-react'
import { api } from '../api/client'

const TIER_FILTERS = ['All', 'High Risk', 'Moderate Risk', 'Low Risk']

const TIER_BADGE = {
  'High Risk': 'border-risk-high-line bg-risk-high-bg text-risk-high',
  'Moderate Risk': 'border-risk-mod-line bg-risk-mod-bg text-risk-mod',
  'Low Risk': 'border-risk-low-line bg-risk-low-bg text-risk-low',
}

const TIER_BAR = {
  'High Risk': 'bg-risk-high-solid',
  'Moderate Risk': 'bg-risk-mod-solid',
  'Low Risk': 'bg-risk-low-solid',
}

function csvEscape(value) {
  const text = String(value ?? '')
  return /[",\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text
}

function buildCsv(columns, rows) {
  const header = columns.map(csvEscape).join(',')
  const body = rows.map((row) => columns.map((column) => csvEscape(row[column])).join(',')).join('\n')
  return `${header}\n${body}\n`
}

function downloadCsv(filename, content) {
  const blob = new Blob([content], { type: 'text/csv;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.appendChild(link)
  link.click()
  link.remove()
  URL.revokeObjectURL(url)
}

export default function BatchScoring({ metadata }) {
  const [result, setResult] = useState(null)
  const [filter, setFilter] = useState('All')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [filename, setFilename] = useState('')
  const inputRef = useRef(null)

  const downloadSample = () => {
    const rows = metadata.presets.map((preset) => preset.employee)
    downloadCsv('sample_employees.csv', buildCsv(metadata.feature_names, rows))
  }

  const handleFile = async (file) => {
    if (!file) return
    setFilename(file.name)
    setLoading(true)
    setError('')
    try {
      const payload = await api.predictBatch(file, 0.5)
      setResult(payload)
      setFilter('All')
    } catch (requestError) {
      setResult(null)
      setError(requestError.message)
    } finally {
      setLoading(false)
    }
  }

  const exportScored = () => {
    if (!result) return
    const rows = result.rows.map((row) => ({
      employee_row: row.row_index,
      attrition_probability: row.attrition_probability,
      predicted_attrition: row.predicted_attrition,
      risk_tier: row.risk_tier,
      top_driver: row.top_driver,
    }))
    downloadCsv(
      `scored_${filename || 'employees'}`,
      buildCsv(
        ['employee_row', 'attrition_probability', 'predicted_attrition', 'risk_tier', 'top_driver'],
        rows,
      ),
    )
  }

  const visibleRows = (result?.rows ?? []).filter(
    (row) => filter === 'All' || row.risk_tier === filter,
  )

  return (
    <div className="space-y-5">
      <section className="rounded-2xl border border-line bg-surface p-5 shadow-card">
        <h2 className="mb-1 flex items-center gap-2 text-base font-semibold text-ink">
          <FileSpreadsheet className="h-4 w-4 text-accent" aria-hidden="true" />
          Batch scoring
        </h2>
        <p className="mb-4 text-xs leading-relaxed text-muted">
          Score a whole workforce CSV. Only the 13 core columns are required — any other model
          column you omit is filled with its training-set median/mode, and those names are listed
          after scoring.
        </p>

        <div className="flex flex-wrap gap-3">
          <button
            type="button"
            onClick={downloadSample}
            className="flex items-center gap-2 rounded-lg border border-line px-3 py-2 text-sm font-medium text-ink/90 transition hover:border-accent-line hover:text-ink"
          >
            <ArrowDownToLine className="h-4 w-4" aria-hidden="true" />
            Download Sample CSV
          </button>

          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            disabled={loading}
            className="flex items-center gap-2 rounded-lg bg-accent px-3.5 py-2 text-sm font-semibold text-white shadow-card transition hover:bg-accent/90 disabled:opacity-60"
          >
            {loading ? (
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            ) : (
              <Upload className="h-4 w-4" aria-hidden="true" />
            )}
            {loading ? 'Scoring…' : 'Upload CSV'}
          </button>
          <input
            ref={inputRef}
            type="file"
            accept=".csv,text/csv"
            className="hidden"
            onChange={(event) => handleFile(event.target.files?.[0])}
          />
        </div>

        {error && (
          <div className="mt-4 flex items-start gap-2 rounded-xl border border-risk-high-line bg-risk-high-bg p-3 text-sm text-risk-high">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
            {error}
          </div>
        )}
      </section>

      {result && (
        <>
          <section className="rounded-2xl border border-line bg-surface p-5 shadow-card">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-base font-semibold text-ink">
                {result.filename} — {result.summary.total_rows} employees
              </h2>
              <button
                type="button"
                onClick={exportScored}
                className="flex items-center gap-2 rounded-lg border border-accent-line bg-accent-soft px-3 py-1.5 text-xs font-semibold text-accent transition hover:bg-accent-line/60"
              >
                <ArrowDownToLine className="h-3.5 w-3.5" aria-hidden="true" />
                Export Scored CSV
              </button>
            </div>

            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
              {[
                { label: 'Average risk', value: `${(result.summary.average_probability * 100).toFixed(1)}%` },
                { label: 'Predicted attrition', value: result.summary.predicted_attrition },
                { label: 'High risk', value: result.summary.high_risk },
                { label: 'Moderate risk', value: result.summary.moderate_risk },
                { label: 'Low risk', value: result.summary.low_risk },
              ].map((item) => (
                <div
                  key={item.label}
                  className="rounded-xl border border-line bg-page p-3"
                >
                  <div className="text-[11px] font-medium uppercase tracking-wide text-muted">
                    {item.label}
                  </div>
                  <div className="mt-0.5 text-xl font-semibold tabular-nums text-ink">
                    {item.value}
                  </div>
                </div>
              ))}
            </div>

            {result.defaults_applied.length > 0 && (
              <p className="mt-3 text-[11px] leading-relaxed text-muted">
                Defaults applied for {result.defaults_applied.length} missing columns:{' '}
                {result.defaults_applied.join(', ')}.
              </p>
            )}
          </section>

          <section className="rounded-2xl border border-line bg-surface p-5 shadow-card">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-base font-semibold text-ink">Scored employees</h2>
              <div className="flex flex-wrap gap-2">
                {TIER_FILTERS.map((tier) => {
                  const active = filter === tier
                  const count =
                    tier === 'All'
                      ? result.rows.length
                      : result.rows.filter((row) => row.risk_tier === tier).length
                  return (
                    <button
                      key={tier}
                      type="button"
                      onClick={() => setFilter(tier)}
                      className={`rounded-full border px-3 py-1 text-xs font-medium transition ${
                        active
                          ? 'border-accent-line bg-accent-soft text-accent'
                          : 'border-line text-muted hover:border-accent-line hover:text-ink'
                      }`}
                    >
                      {tier} ({count})
                    </button>
                  )
                })}
              </div>
            </div>

            <div className="max-h-[460px] overflow-auto rounded-xl border border-line">
              <table className="w-full min-w-[620px] border-collapse text-sm">
                <thead className="sticky top-0 bg-page/95 text-left text-[11px] uppercase tracking-wide text-muted backdrop-blur">
                  <tr>
                    <th className="py-2 pl-3 pr-3 font-medium">Row</th>
                    <th className="py-2 pr-3 font-medium">Attrition probability</th>
                    <th className="py-2 pr-3 font-medium">Prediction</th>
                    <th className="py-2 pr-3 font-medium">Risk tier</th>
                    <th className="py-2 pr-3 font-medium">Top driver</th>
                  </tr>
                </thead>
                <tbody>
                  {visibleRows.map((row) => (
                    <tr key={row.row_index} className="border-t border-line/70">
                      <td className="py-2 pl-3 pr-3 tabular-nums text-muted">
                        {row.row_index + 1}
                      </td>
                      <td className="py-2 pr-3">
                        <div className="flex items-center gap-2">
                          <div className="h-1.5 w-24 overflow-hidden rounded-full bg-line">
                            <div
                              className={`h-full rounded-full ${TIER_BAR[row.risk_tier]}`}
                              style={{ width: `${Math.min(row.attrition_probability * 100, 100)}%` }}
                            />
                          </div>
                          <span className="tabular-nums text-ink/90">
                            {(row.attrition_probability * 100).toFixed(1)}%
                          </span>
                        </div>
                      </td>
                      <td className="py-2 pr-3 text-ink/90">{row.predicted_attrition}</td>
                      <td className="py-2 pr-3">
                        <span
                          className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${TIER_BADGE[row.risk_tier]}`}
                        >
                          {row.risk_tier}
                        </span>
                      </td>
                      <td className="py-2 pr-3 text-muted">{row.top_driver}</td>
                    </tr>
                  ))}
                  {visibleRows.length === 0 && (
                    <tr>
                      <td colSpan={5} className="py-6 text-center text-muted">
                        No employees in this risk tier.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}

      <div className="rounded-2xl border border-warn-line bg-warn-bg p-4 shadow-card">
        <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-warn-ink">
          Responsible use
        </h3>
        <p className="text-xs leading-relaxed text-warn-ink/90">
          {result?.risk_disclaimer ??
            'Scores indicate probabilistic risk, not certainty, and must guide supportive retention actions only.'}
        </p>
      </div>
    </div>
  )
}
