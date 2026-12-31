import { useCallback, useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { AgentExecutionPanel, type ExecutionSummary } from './AgentExecutionPanel';
import { AppSidebar } from './AppSidebar';
import { MessageList } from './MessageList';
import { ReviewPanel } from './ReviewPanel';
import {
    fetchModels,
    getChatHistory,
    getReviewPayload,
    resumeReview,
    sendAgenticChatMessage,
    uploadPDF,
} from '../services/api';
import type {
    AgenticChatResponse,
    Message,
    ModelsResponse,
    ReviewPayload,
} from '../types';

interface ChatPageProps {
    sessionId: string;
}

interface PendingReview {
    requestId: string;
    reviewId: string;
    payload: ReviewPayload | null;
}

type Operation = 'sending' | 'recovering' | 'reviewing' | 'uploading' | null;

const pendingReviewKey = (sessionId: string) => `agentic-review:${sessionId}`;

function readPendingReviewIds(sessionId: string): Omit<PendingReview, 'payload'> | null {
    try {
        const stored = sessionStorage.getItem(pendingReviewKey(sessionId));
        if (!stored) return null;
        const value: unknown = JSON.parse(stored);
        if (
            typeof value === 'object' && value !== null &&
            'requestId' in value && typeof value.requestId === 'string' &&
            'reviewId' in value && typeof value.reviewId === 'string'
        ) {
            return { requestId: value.requestId, reviewId: value.reviewId };
        }
    } catch {
        // A stale or malformed browser entry must not block the chat page.
    }
    return null;
}

function savePendingReviewIds(sessionId: string, requestId: string, reviewId: string) {
    try {
        sessionStorage.setItem(
            pendingReviewKey(sessionId),
            JSON.stringify({ requestId, reviewId })
        );
    } catch {
        // Keep the in-memory review usable when browser storage is unavailable.
    }
}

function clearPendingReviewIds(sessionId: string) {
    try {
        sessionStorage.removeItem(pendingReviewKey(sessionId));
    } catch {
        // A storage restriction must not block completion of a review decision.
    }
}

function responseError(error: unknown): string {
    if (error instanceof Error && error.message) return error.message;
    return 'The request could not be completed. Please try again.';
}

function reviewPayloadFrom(response: AgenticChatResponse): ReviewPayload | null {
    return response.status === 'awaiting_review' ? response.review_payload : null;
}

export function ChatPage({ sessionId }: ChatPageProps) {
    const [messages, setMessages] = useState<Message[]>([]);
    const [input, setInput] = useState('');
    const [operation, setOperation] = useState<Operation>(null);
    const [error, setError] = useState<string | null>(null);
    const [models, setModels] = useState<ModelsResponse | null>(null);
    const [selectedModel, setSelectedModel] = useState<string>('gemini-2.5-flash');
    const [pendingReview, setPendingReview] = useState<PendingReview | null>(null);
    const [reviewComment, setReviewComment] = useState('');
    const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
    const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
    const [executionOpen, setExecutionOpen] = useState(() => window.innerWidth > 1150);
    const [executionSummary, setExecutionSummary] = useState<ExecutionSummary>({ status: 'idle' });
    const navigate = useNavigate();
    const messagesEndRef = useRef<HTMLDivElement>(null);
    const busy = operation !== null;

    useEffect(() => {
        const controller = new AbortController();
        fetchModels(controller.signal)
            .then((modelsData) => {
                setModels(modelsData);
                setSelectedModel(modelsData.default_model);
            })
            .catch((loadError: unknown) => {
                if (!controller.signal.aborted) console.error('Failed to load models:', loadError);
            });
        return () => controller.abort();
    }, []);

    useEffect(() => {
        const controller = new AbortController();
        getChatHistory(sessionId, controller.signal)
            .then((history) => setMessages(history.messages))
            .catch((loadError: unknown) => {
                if (controller.signal.aborted) return;
                const status = (loadError as { response?: { status?: number } })?.response?.status;
                if (status === 404 || status === 422) navigate('/404');
                else setError(responseError(loadError));
            });
        return () => controller.abort();
    }, [sessionId, navigate]);

    // Only the opaque request/review identifiers are persisted. The review text
    // and document evidence are reloaded from the backend after a page refresh.
    const recoverReview = useCallback(async (ids: Omit<PendingReview, 'payload'>) => {
        setPendingReview({ ...ids, payload: null });
        setOperation('recovering');
        setError(null);
        try {
            const response = await getReviewPayload(ids.reviewId, sessionId, ids.requestId);
            if (response.status !== 'awaiting_review') {
                clearPendingReviewIds(sessionId);
                setPendingReview(null);
                return;
            }
            setExecutionSummary({
                status: response.status,
                requestId: response.request_id ?? ids.requestId,
                reviewId: response.review_id ?? ids.reviewId,
                query: response.review_payload?.original_question,
            });
            setPendingReview({ ...ids, payload: reviewPayloadFrom(response) });
        } catch (loadError) {
            // Keep identifiers so the reviewer can retry loading the pending item.
            setError(responseError(loadError));
        } finally {
            setOperation(null);
        }
    }, [sessionId]);

    useEffect(() => {
        const ids = readPendingReviewIds(sessionId);
        if (ids) void recoverReview(ids);
    }, [sessionId, recoverReview]);

    useEffect(() => {
        messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }, [messages]);

    const appendAnswer = (response: AgenticChatResponse) => {
        if (!response.answer.trim()) return;
        const messageId = response.request_id
            ? `agentic-answer-${response.request_id}`
            : crypto.randomUUID();
        setMessages((previous) => {
            if (previous.some((message) => message.id === messageId)) return previous;
            return [...previous, {
                id: messageId,
                role: 'ai',
                content: response.answer,
                sources: response.sources ?? [],
                created_at: new Date().toISOString(),
            }];
        });
    };

    const handleSubmit = async (event: React.FormEvent) => {
        event.preventDefault();
        const query = input.trim();
        if (!query || busy || pendingReview) return;

        const requestId = crypto.randomUUID();
        const userMessage: Message = {
            id: `agentic-user-${requestId}`,
            role: 'user',
            content: query,
            sources: [],
            created_at: new Date().toISOString(),
        };
        setOperation('sending');
        setError(null);
        setExecutionSummary({ status: 'processing', requestId, query });
        setMessages((previous) => [...previous, userMessage]);
        setInput('');

        try {
            const response = await sendAgenticChatMessage(
                sessionId,
                query,
                selectedModel,
                requestId
            );
            setExecutionSummary({
                status: response.status,
                requestId: response.request_id ?? requestId,
                reviewId: response.review_id ?? undefined,
                query,
            });
            if (response.status === 'awaiting_review') {
                if (!response.request_id || !response.review_id) {
                    throw new Error('The backend returned an incomplete review reference.');
                }
                savePendingReviewIds(sessionId, response.request_id, response.review_id);
                const payload = reviewPayloadFrom(response);
                if (payload) {
                    setPendingReview({
                        requestId: response.request_id,
                        reviewId: response.review_id,
                        payload,
                    });
                } else {
                    await recoverReview({
                        requestId: response.request_id,
                        reviewId: response.review_id,
                    });
                }
            } else if (response.status === 'failed') {
                throw new Error(response.answer || 'Agentic RAG could not complete this request.');
            } else {
                appendAnswer(response);
            }
        } catch (sendError) {
            setError(responseError(sendError));
            setExecutionSummary({ status: 'api_error', requestId, query });
            setMessages((previous) => previous.filter((message) => message.id !== userMessage.id));
            setInput(query);
        } finally {
            setOperation(null);
        }
    };

    const handleReviewDecision = async (decision: 'approve' | 'reject') => {
        if (!pendingReview || busy) return;
        setOperation('reviewing');
        setError(null);
        try {
            const response = await resumeReview({
                session_id: sessionId,
                request_id: pendingReview.requestId,
                review_id: pendingReview.reviewId,
                decision,
                comment: reviewComment.trim(),
            });
            setExecutionSummary({
                status: response.status,
                requestId: response.request_id ?? pendingReview.requestId,
                reviewId: response.review_id ?? undefined,
                query: pendingReview.payload?.original_question,
            });
            if (response.status === 'awaiting_review') {
                // Keep the pending review intact if the graph requests another decision.
                setPendingReview({ ...pendingReview, payload: reviewPayloadFrom(response) });
                return;
            }
            if (response.status === 'failed') {
                throw new Error(response.answer || 'The review decision could not be completed.');
            }
            appendAnswer(response);
            clearPendingReviewIds(sessionId);
            setPendingReview(null);
            setReviewComment('');
        } catch (reviewError) {
            // Do not clear either the payload or its identifiers on a failed resume.
            setError(responseError(reviewError));
            setExecutionSummary({
                status: 'api_error',
                requestId: pendingReview.requestId,
                reviewId: pendingReview.reviewId,
                query: pendingReview.payload?.original_question,
            });
        } finally {
            setOperation(null);
        }
    };

    const availableModels = models?.models || [];
    const latestQuestion = [...messages].reverse().find((message) => message.role === 'user')?.content;

    const handleAttachment = async (event: React.ChangeEvent<HTMLInputElement>) => {
        const file = event.target.files?.[0];
        event.target.value = '';
        if (!file) return;
        if (!file.name.toLowerCase().endsWith('.pdf')) {
            setError('Only PDF files are supported.');
            return;
        }
        setOperation('uploading');
        setError(null);
        try {
            const uploaded = await uploadPDF(file);
            navigate(`/chat/${uploaded.session_id}`);
        } catch (uploadError) {
            setError(responseError(uploadError));
        } finally {
            setOperation(null);
        }
    };

    return (
        <div className={`app-shell${sidebarCollapsed ? ' sidebar-collapsed' : ''}${executionOpen ? ' execution-open' : ''}`}>
            <AppSidebar
                sessionId={sessionId}
                latestQuestion={latestQuestion}
                collapsed={sidebarCollapsed}
                mobileOpen={mobileSidebarOpen}
                onToggleCollapse={() => setSidebarCollapsed((value) => !value)}
                onCloseMobile={() => setMobileSidebarOpen(false)}
            />
            {mobileSidebarOpen && <button className="drawer-scrim sidebar-scrim" type="button" aria-label="Close navigation" onClick={() => setMobileSidebarOpen(false)} />}

            <main className="conversation-workspace">
                <header className="conversation-header">
                    <div className="conversation-title-group">
                        <button className="icon-button mobile-nav-button" type="button" onClick={() => setMobileSidebarOpen(true)} aria-label="Open sidebar">☰</button>
                        <div className="conversation-title-copy"><p className="eyebrow">DOCUMENT WORKSPACE</p><h1>Document chat</h1></div>
                    </div>
                    <div className="conversation-header-actions">
                        <div className="session-chip"><span className="document-chip-icon" aria-hidden="true">▤</span><span><strong>Current document</strong><small>Session {sessionId.slice(0, 8)}…</small></span></div>
                        <button className="execution-toggle" type="button" onClick={() => setExecutionOpen((value) => !value)} aria-expanded={executionOpen} aria-controls="execution-panel">{executionOpen ? 'Hide' : 'Show'} execution</button>
                        <button className="icon-button execution-mobile-button" type="button" onClick={() => setExecutionOpen(true)} aria-label="Open agent execution panel">⌁</button>
                    </div>
                </header>

                <div className="conversation-scroll-area">
                    <div className="conversation-column">
                        <div className="session-context"><span className="context-dot" /> Answers are grounded in the document attached to this session.</div>
                        <MessageList messages={messages} loading={operation === 'sending'} />
                        <div ref={messagesEndRef} />
                        {pendingReview && (
                            <ReviewPanel
                                payload={pendingReview.payload}
                                loading={operation === 'recovering'}
                                busy={busy}
                                comment={reviewComment}
                                error={error}
                                onCommentChange={setReviewComment}
                                onDecision={(decision) => void handleReviewDecision(decision)}
                                onRetry={() => void recoverReview({ requestId: pendingReview.requestId, reviewId: pendingReview.reviewId })}
                            />
                        )}
                        {error && !pendingReview && <p className="workspace-error" role="alert">{error}</p>}
                    </div>
                </div>

                <form className="composer-wrap" onSubmit={(event) => void handleSubmit(event)}>
                    {models && (
                        <label className="model-picker-label" htmlFor="model-select">Model
                            <select id="model-select" value={selectedModel} onChange={(event) => setSelectedModel(event.target.value)} disabled={busy || Boolean(pendingReview)}>
                                {availableModels.map((model) => <option key={model.id} value={model.id}>{model.name} {model.description && `— ${model.description}`}</option>)}
                            </select>
                        </label>
                    )}
                    <div className="composer">
                        <label className={`attachment-button${busy ? ' is-disabled' : ''}`} title="Upload a PDF">
                            <input type="file" accept="application/pdf,.pdf" onChange={(event) => void handleAttachment(event)} disabled={busy || Boolean(pendingReview)} />
                            <span aria-hidden="true">＋</span><span className="attachment-label">Attach PDF</span>
                        </label>
                        <textarea
                            value={input}
                            onChange={(event) => setInput(event.target.value)}
                            placeholder={pendingReview ? 'Resolve the pending review before asking another question' : 'Ask a question about your document...'}
                            disabled={busy || Boolean(pendingReview)}
                            aria-label="Message"
                            rows={1}
                            onKeyDown={(event) => {
                                if (event.key === 'Enter' && !event.shiftKey) {
                                    event.preventDefault();
                                    if (input.trim() && !busy && !pendingReview) event.currentTarget.form?.requestSubmit();
                                }
                            }}
                        />
                        <button className="send-button" type="submit" disabled={busy || Boolean(pendingReview) || !input.trim()} aria-label={operation === 'sending' ? 'Sending…' : 'Send'}>
                            {operation === 'sending' ? '…' : '↑'}
                        </button>
                    </div>
                    <p className="composer-note">{operation === 'uploading' ? 'Uploading PDF and preparing a new session…' : pendingReview ? 'A review decision is required to continue this session.' : 'AI responses can be imperfect. Check citations against the source document.'}</p>
                </form>
            </main>

            <AgentExecutionPanel
                sessionId={sessionId}
                summary={executionSummary}
                open={executionOpen}
                onClose={() => setExecutionOpen(false)}
                onCollapse={() => setExecutionOpen(false)}
            />
            {executionOpen && <button className="drawer-scrim execution-scrim" type="button" aria-label="Close execution panel" onClick={() => setExecutionOpen(false)} />}
        </div>
    );
}
