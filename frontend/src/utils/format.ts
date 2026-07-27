export const MODEL_COLORS: Record<string, string> = {
  actual: '#3B82F6',
  arima: '#F59E0B',
  prophet: '#8B5CF6',
  lstm: '#10B981',
  xgboost: '#EF4444',
}

export function modelKey(model: string) {
  return model.toLowerCase().replace(/[^a-z0-9]/g, '')
}

export function currency(value?: number | string | null) {
  const numeric = Number(value)
  if (!Number.isFinite(numeric)) return 'N/A'
  return new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' }).format(numeric)
}

export function percent(value?: number | string | null, digits = 2) {
  const numeric = Number(value)
  if (!Number.isFinite(numeric)) return 'N/A'
  return `${numeric.toFixed(digits)}%`
}

export function compactNumber(value?: number | string | null) {
  const numeric = Number(value)
  if (!Number.isFinite(numeric)) return 'N/A'
  return new Intl.NumberFormat('en-US', { notation: 'compact' }).format(numeric)
}

export function ratingForMape(value: number) {
  if (value < 1) return { label: 'Exceptional', tone: 'green' as const }
  if (value < 3) return { label: 'Excellent', tone: 'blue' as const }
  if (value < 5) return { label: 'Good', tone: 'amber' as const }
  if (value < 10) return { label: 'Acceptable', tone: 'amber' as const }
  return { label: 'Poor', tone: 'red' as const }
}
