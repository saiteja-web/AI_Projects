import type { AgenticChatStatus } from '../types';

export type ExecutionStatus = AgenticChatStatus | 'idle' | 'processing' | 'api_error';

export interface ExecutionSummary {
    status: ExecutionStatus;
    requestId?: string;
    reviewId?: string;
    query?: string;
}

interface AgentExecutionPanelProps {
    sessionId: string;
    summary: ExecutionSummary;
    open: boolean;
    onClose: () => void;
    onCollapse: () => void;
}

const statusLabels: Record<ExecutionStatus, string> = {
    idle: 'No request yet',
    processing: 'Request in progress',
    api_error: 'Request failed',
    completed: 'Completed',
    awaiting_review: 'Awaiting review',
    review_approved: 'Review approved',
    review_rejected: 'Review rejected',
    insufficient_evidence: 'Insufficient evidence',
    failed: 'Failed',
};

export function AgentExecutionPanel({ sessionId, summary, open, onClose, onCollapse }: AgentExecutionPanelProps) {
    return (
        <aside id="execution-panel" className={`execution-panel${open ? ' is-open' : ''}`} aria-label="Agent execution summary" aria-hidden={!open}>
            <header className="execution-header">
                <div>
                    <p className="eyebrow">OBSERVABILITY</p>
                    <h2>Agent execution</h2>
                </div>
                <button className="icon-button execution-collapse-button" type="button" onClick={onCollapse} aria-label="Collapse execution panel">×</button>
                <button className="icon-button mobile-close-button" type="button" onClick={onClose} aria-label="Close execution panel">×</button>
            </header>

            <div className="execution-content">
                <section className="execution-card">
                    <div className="execution-card-heading">
                        <span className="execution-pulse" aria-hidden="true" />
                        <h3>Run summary</h3>
                    </div>
                    <p className={`execution-status status-${summary.status}`}>{statusLabels[summary.status]}</p>
                    {summary.query && <div className="execution-query"><span>Submitted question</span><p>{summary.query}</p></div>}
                    <dl className="execution-identifiers">
                        <div><dt>Session</dt><dd title={sessionId}>{sessionId}</dd></div>
                        {summary.requestId && <div><dt>Request</dt><dd title={summary.requestId}>{summary.requestId}</dd></div>}
                        {summary.reviewId && <div><dt>Review</dt><dd title={summary.reviewId}>{summary.reviewId}</dd></div>}
                    </dl>
                </section>

                <section className="trace-unavailable">
                    <div className="trace-icon" aria-hidden="true">⌁</div>
                    <h3>Node-level trace unavailable</h3>
                    <p>The current API returns request status and review details, but not per-node events or retrieval metrics.</p>
                </section>

                <section className="execution-capabilities" aria-label="Workflow stages not reported by the API">
                    <p className="sidebar-section-label">WORKFLOW DETAIL</p>
                    <ul>
                        <li>Query understanding</li>
                        <li>Retrieval attempts</li>
                        <li>Evidence evaluation</li>
                        <li>Query rewriting</li>
                        <li>Answer synthesis</li>
                        <li>Grounding evaluation</li>
                        <li>Citation validation</li>
                        <li>Human review</li>
                    </ul>
                    <p className="trace-footnote">Stage status and timing are not included in the current response.</p>
                </section>
            </div>
        </aside>
    );
}
