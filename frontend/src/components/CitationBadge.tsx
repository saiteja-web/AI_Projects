interface CitationBadgeProps {
    page: number;
    section: string;
}

export function CitationBadge({ page, section }: CitationBadgeProps) {
    return (
        <span className="citation-badge" title={`Source: ${section}, page ${page}`}>
            <span className="citation-page">p.{page} · {section}</span>
        </span>
    );
}
