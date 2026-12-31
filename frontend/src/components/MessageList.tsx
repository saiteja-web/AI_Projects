import { CitationBadge } from './CitationBadge';
import { MarkdownContent } from './MarkdownContent';
import type { Message } from '../types';

interface MessageListProps {
    messages: Message[];
    loading?: boolean;
}

export function MessageList({ messages, loading = false }: MessageListProps) {
    return (
        <div className="message-list" aria-live="polite">
            {messages.length === 0 && !loading ? (
                <div className="empty-conversation">
                    <span className="empty-icon" aria-hidden="true">✳</span>
                    <h2>What would you like to understand?</h2>
                    <p>Ask a question about the document attached to this session.</p>
                </div>
            ) : messages.map((message) => (
                <article className={`message-row ${message.role === 'user' ? 'user-message' : 'assistant-message'}`} key={message.id}>
                    {message.role === 'ai' && <div className="assistant-avatar" aria-hidden="true">D</div>}
                    <div className="message-main">
                        <p className="message-speaker">{message.role === 'user' ? 'You' : 'Document assistant'}</p>
                        <div className="message-content"><MarkdownContent content={message.content} /></div>
                        {message.role === 'ai' && message.sources.length > 0 && (
                            <details className="message-citations">
                                <summary>Sources <span>{message.sources.length}</span></summary>
                                <div className="citation-row">
                                    {message.sources
                                        .filter((source) => typeof source?.page === 'number')
                                        .map((source, index) => (
                                            <CitationBadge key={`${source.page}-${source.section}-${index}`} page={source.page} section={source.section} />
                                        ))}
                                </div>
                            </details>
                        )}
                    </div>
                </article>
            ))}
            {loading && (
                <div className="message-row assistant-message" role="status" aria-label="Assistant is responding">
                    <div className="assistant-avatar" aria-hidden="true">D</div>
                    <div className="message-main"><p className="message-speaker">Document assistant</p><div className="typing-indicator"><span /><span /><span /></div></div>
                </div>
            )}
        </div>
    );
}
