import { useState } from 'react'
import { ChevronDown, ShieldAlert } from 'lucide-react'

/**
 * Persistent Responsible-AI notice.
 *
 * Risk vs. certainty is the single most important thing to communicate: the
 * model outputs a probability, not a verdict about a person.
 */
export default function EthicsBanner() {
  const [open, setOpen] = useState(false)

  return (
    <div className="sticky top-0 z-40 border-b border-warn-line bg-warn-bg/95 backdrop-blur-md">
      <div className="mx-auto flex max-w-7xl items-start gap-3 px-4 py-3 sm:items-center">
        <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-warn-ink sm:mt-0" aria-hidden="true" />
        <p className="flex-1 text-[13px] leading-relaxed text-warn-ink">
          <span className="font-semibold uppercase tracking-wide text-warn-ink">
            Risk, not certainty.
          </span>{' '}
          These scores are <strong>probabilistic risk</strong>, not a prediction of what any
          employee will do. The model cannot observe personal life events or a sudden external
          offer, and no score measures an employee&apos;s worth or loyalty. Use it only to guide{' '}
          <strong>supportive retention conversations</strong> — never for punitive, disciplinary or
          termination decisions.
        </p>
        <button
          type="button"
          onClick={() => setOpen((value) => !value)}
          aria-expanded={open}
          className="flex shrink-0 items-center gap-1 rounded-lg border border-warn-line bg-white/80 px-2.5 py-1 text-xs font-medium text-warn-ink transition hover:bg-warn-line/50"
        >
          Why
          <ChevronDown
            className={`h-3.5 w-3.5 transition-transform ${open ? 'rotate-180' : ''}`}
            aria-hidden="true"
          />
        </button>
      </div>

      {open && (
        <div className="mx-auto grid max-w-7xl gap-4 border-t border-warn-line px-4 py-4 text-[13px] leading-relaxed text-warn-ink/90 sm:grid-cols-3">
          <div>
            <h3 className="mb-1 font-semibold text-warn-ink">It cannot see the whole story</h3>
            <p>
              The model only knows the 30 workplace attributes you supply. Relocation, caregiving
              duties, health, a competing offer or a change in a partner&apos;s job are all invisible
              to it — and those are frequently the real reasons people leave.
            </p>
          </div>
          <div>
            <h3 className="mb-1 font-semibold text-warn-ink">Trained on synthetic data</h3>
            <p>
              The IBM HR sample is fictional demo data, not real employees. Treat learned patterns
              as directional signals to investigate, not as facts about your workforce, and validate
              against your own employee population.
            </p>
          </div>
          <div>
            <h3 className="mb-1 font-semibold text-warn-ink">Support, never punish</h3>
            <p>
              A high score should trigger a conversation about workload, growth and satisfaction.
              Using it to deny promotion, exclude someone from projects or pre-emptively manage them
              out is both unjustified and harmful.
            </p>
          </div>
        </div>
      )}
    </div>
  )
}
