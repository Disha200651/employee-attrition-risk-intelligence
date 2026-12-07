/**
 * Thin fetch wrapper around the attrition FastAPI backend.
 *
 * Every call surfaces a human-readable error: network failures, non-2xx
 * responses (using FastAPI's `detail` when present) and malformed JSON all
 * reject with an Error whose message is safe to show in the UI.
 */

const API_BASE = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '')

class ApiError extends Error {
  constructor(message, status) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function parseError(response) {
  let detail = `Request failed with status ${response.status}`
  try {
    const body = await response.json()
    if (typeof body?.detail === 'string') {
      detail = body.detail
    } else if (Array.isArray(body?.detail)) {
      detail = body.detail.map((item) => item?.msg ?? JSON.stringify(item)).join('; ')
    }
  } catch {
    // Non-JSON body: keep the status-based message.
  }
  return detail
}

async function request(path, options = {}) {
  let response
  try {
    response = await fetch(`${API_BASE}${path}`, options)
  } catch {
    throw new ApiError(
      `Cannot reach the API at ${API_BASE}. Is the FastAPI backend running on port 8000?`,
      0,
    )
  }
  if (!response.ok) {
    throw new ApiError(await parseError(response), response.status)
  }
  try {
    return await response.json()
  } catch {
    throw new ApiError('The API returned a malformed JSON response.', response.status)
  }
}

export const api = {
  baseUrl: API_BASE,

  health: () => request('/health'),

  metadata: () => request('/metadata'),

  comparison: () => request('/model/comparison'),

  insights: () => request('/model/insights'),

  calibration: () => request('/model/calibration'),

  predict: (employee, threshold = 0.5) =>
    request('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ employee, threshold }),
    }),

  predictBatch: (file, threshold = 0.5) => {
    const form = new FormData()
    form.append('file', file)
    form.append('threshold', String(threshold))
    return request('/predict/batch', { method: 'POST', body: form })
  },
}

export { ApiError }
