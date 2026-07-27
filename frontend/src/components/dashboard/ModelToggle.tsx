import { MODEL_COLORS, modelKey } from '../../utils/format'
import type { CSSProperties } from 'react'

export function ModelToggle({
  models,
  enabled,
  onToggle,
}: {
  models: string[]
  enabled: Record<string, boolean>
  onToggle: (model: string) => void
}) {
  return (
    <div className="model-toggle">
      {models.map((model) => {
        const key = modelKey(model)
        return (
          <button
            type="button"
            className={enabled[key] ? 'active' : ''}
            key={key}
            onClick={() => onToggle(key)}
            style={{ '--model-color': MODEL_COLORS[key] } as CSSProperties}
          >
            <span />
            {model}
          </button>
        )
      })}
    </div>
  )
}
