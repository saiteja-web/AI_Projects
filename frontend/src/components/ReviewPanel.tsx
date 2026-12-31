import { CitationBadge } from './CitationBadge';
import type { ReviewPayload, SourceRef } from '../types';

interface ReviewPanelProps {
    payload: ReviewPayload | null;
    loading: boolean;
    busy: boolean;
    comment: string;
    error: string | null;
    onCommentChange: (comment: string) => void;
    onDecision: (decision: 'approve' | 'reject') => void;
    onRetry: () => void;
}

export function ReviewPanel({ payload, loading, busy, comment, error, onCommentChange, onDecision, onRetry }: ReviewPanelProps) {
    return (
        <section className="review-panel" aria-labelledby="review-heading">
            <div className="review-banner">
                <span className="review-icon" aria-hidden="true">!</span>
                <div>
                    <p className="eyebrow">HUMAN REVIEW REQUIRED</p>
                    <h2 id="review-heading">Answer review required</h2>
                    <p className="review-banner-subtitle">Proposed answer needs your decision.</p>
                    <p>This is a draft. It has not been approved as a final answer.</p>
                </div>
            </div>

            {payload ? (
                <div className="review-content">
                    <section className="review-reason">
                        <h3>Review reason</h3>
                        <p>{payload.reason}</p>
                    </section>

                    <section className="review-draft">
                        <div className="review-draft-heading"><h3>Proposed answer</h3><span>Unapproved draft</span></div>
                        <p className="review-question">{payload.original_question}</p>
                        <p className="review-answer-text">{payload.draft_answer || 'No proposed answer was provided.'}</p>
                        {payload.citations.length > 0 && (
                            <div className="citation-row" aria-label="Proposed answer citations">
                                {payload.citations.map((citation: SourceRef, index) => (
                                    <CitationBadge key={`${citation.page}-${citation.section}-${index}`} page={citation.page} section={citation.section} />
                                ))}
                            </div>
                        )}
                    </section>

                    <section className="review-evidence-section">
                        <div className="section-heading-row"><h3>Supporting evidence</h3><span>{payload.relevant_evidence.length} passages</span></div>
                        {payload.relevant_evidence.length > 0 ? payload.relevant_evidence.map((evidence) => {
                            const page = evidence.metadata?.page;
                            const section = evidence.metadata?.section;
                            return (
                                <details className="evidence-item" key={evidence.chunk_id}>
                                    <summary>
                                        <span>{typeof section === 'string' && section ? section : `Evidence ${evidence.chunk_id.slice(0, 8)}`}</span>
                                        {typeof page === 'number' && typeof section === 'string' && <CitationBadge page={page} section={section} />}
                                    </summary>
                                    <p>{evidence.text}</p>
                                </details>
                            );
                        }) : <p className="muted-copy">The backend did not provide supporting passages.</p>}
                    </section>

                    <label className="review-comment-label">
                        Reviewer comment <span>(optional)</span>
                        <textarea
                            value={comment}
                            onChange={(event) => onCommentChange(event.target.value)}
                            maxLength={2000}
                            disabled={busy}
                            rows={3}
                            placeholder="Add context for this decision…"
                        />
                    </label>
                </div>
            ) : (
                <div className="review-load-state">
                    <p>{loading ? 'Loading the pending review from the server…' : 'Review details are not available yet.'}</p>
                    {!loading && <button className="secondary-button" type="button" onClick={onRetry}>Retry review details</button>}
                </div>
            )}

            {error && <p className="review-error" role="alert">{error}</p>}
            <footer className="review-actions">
                {payload ? (
                    <>
                        <button className="reject-button" type="button" disabled={busy} onClick={() => onDecision('reject')}>{busy ? 'Submitting…' : 'Reject'}</button>
                        <button className="approve-button" type="button" disabled={busy} onClick={() => onDecision('approve')}>{busy ? 'Submitting…' : 'Approve'}</button>
                    </>
                ) : null}
            </footer>
        </section>
    );
}
