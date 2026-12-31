import { Link } from 'react-router-dom';

interface AppSidebarProps {
    sessionId?: string;
    latestQuestion?: string;
    collapsed: boolean;
    mobileOpen: boolean;
    onToggleCollapse: () => void;
    onCloseMobile: () => void;
}

export function AppSidebar({
    sessionId,
    latestQuestion,
    collapsed,
    mobileOpen,
    onToggleCollapse,
    onCloseMobile,
}: AppSidebarProps) {
    return (
        <aside className={`app-sidebar${collapsed ? ' is-collapsed' : ''}${mobileOpen ? ' is-mobile-open' : ''}`} aria-label="Application sidebar">
            <div className="sidebar-brand-row">
                <Link to="/" className="brand-lockup" aria-label="Document Intelligence home" onClick={onCloseMobile}>
                    <span className="brand-mark" aria-hidden="true">D</span>
                    {!collapsed && <span className="brand-name">DocuMind<span>Intelligence</span></span>}
                </Link>
                <button className="icon-button sidebar-collapse-button" type="button" onClick={onToggleCollapse} aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'} aria-expanded={!collapsed}>
                    <span aria-hidden="true">{collapsed ? '»' : '«'}</span>
                </button>
                <button className="icon-button mobile-close-button" type="button" onClick={onCloseMobile} aria-label="Close sidebar">×</button>
            </div>

            <nav className="sidebar-nav" aria-label="Main navigation">
                <Link className="new-chat-button" to="/" title={collapsed ? 'New chat' : undefined} onClick={onCloseMobile}>
                    <span className="nav-glyph" aria-hidden="true">＋</span>
                    {!collapsed && <span>New chat</span>}
                </Link>

                <div className="sidebar-section">
                    {!collapsed && <p className="sidebar-section-label">DOCUMENTS</p>}
                    <Link className={`sidebar-item${sessionId ? ' is-active' : ''}`} to={sessionId ? `/chat/${sessionId}` : '/'} title={collapsed ? 'Current document' : undefined} onClick={onCloseMobile}>
                        <span className="nav-glyph" aria-hidden="true">▤</span>
                        {!collapsed && <span className="sidebar-item-copy"><strong>Current document</strong><small>{sessionId ? `Session ${sessionId.slice(0, 8)}…` : 'Upload a PDF to begin'}</small></span>}
                    </Link>
                    <Link className="sidebar-item sidebar-upload-link" to="/" title={collapsed ? 'Manage documents' : undefined} onClick={onCloseMobile}>
                        <span className="nav-glyph" aria-hidden="true">⇧</span>
                        {!collapsed && <span>Manage documents</span>}
                    </Link>
                </div>

                <div className="sidebar-section recent-section">
                    {!collapsed && <p className="sidebar-section-label">RECENT CONVERSATION</p>}
                    {sessionId ? (
                        <Link className="sidebar-item recent-item" to={`/chat/${sessionId}`} title={collapsed ? 'Current conversation' : undefined} onClick={onCloseMobile}>
                            <span className="nav-glyph" aria-hidden="true">◷</span>
                            {!collapsed && <span className="sidebar-item-copy"><strong>{latestQuestion || 'Current conversation'}</strong><small>Current session</small></span>}
                        </Link>
                    ) : !collapsed ? (
                        <p className="sidebar-empty">Your conversations will appear here.</p>
                    ) : null}
                </div>
            </nav>

            {!collapsed && <div className="sidebar-footer"><span className="status-dot" />Document workspace</div>}
        </aside>
    );
}
