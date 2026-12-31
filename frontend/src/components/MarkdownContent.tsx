import type { ReactNode } from 'react';

function renderInline(text: string): ReactNode[] {
    return text.split(/(`[^`]+`|\*\*[^*]+\*\*)/g).filter(Boolean).map((part, index) => {
        if (part.startsWith('`') && part.endsWith('`')) return <code key={index}>{part.slice(1, -1)}</code>;
        if (part.startsWith('**') && part.endsWith('**')) return <strong key={index}>{part.slice(2, -2)}</strong>;
        return part;
    });
}

export function MarkdownContent({ content }: { content: string }) {
    const blocks = content.split(/```([^\n]*)\n([\s\S]*?)```/g);
    const rendered: ReactNode[] = [];
    for (let index = 0; index < blocks.length; index += 1) {
        if (index % 3 === 1) {
            const language = blocks[index].trim();
            const code = blocks[index + 1].replace(/\n$/, '');
            rendered.push(
                <pre className="markdown-code" key={`code-${index}`}>
                    {language && <span className="code-language">{language}</span>}
                    <code>{code}</code>
                </pre>
            );
            index += 1;
            continue;
        }
        const paragraphs = blocks[index].split(/\n\s*\n/).filter((paragraph) => paragraph.trim());
        paragraphs.forEach((paragraph, paragraphIndex) => {
            const lines = paragraph.split('\n');
            if (lines.every((line) => /^\s*[-*]\s+/.test(line))) {
                rendered.push(<ul key={`list-${index}-${paragraphIndex}`}>{lines.map((line, lineIndex) => <li key={lineIndex}>{renderInline(line.replace(/^\s*[-*]\s+/, ''))}</li>)}</ul>);
            } else {
                const heading = paragraph.match(/^(#{1,3})\s+(.+)$/);
                if (heading) {
                    const level = heading[1].length;
                    const children = renderInline(heading[2]);
                    if (level === 1) rendered.push(<h2 key={`heading-${index}-${paragraphIndex}`}>{children}</h2>);
                    else if (level === 2) rendered.push(<h3 key={`heading-${index}-${paragraphIndex}`}>{children}</h3>);
                    else rendered.push(<h4 key={`heading-${index}-${paragraphIndex}`}>{children}</h4>);
                } else {
                    rendered.push(<p key={`paragraph-${index}-${paragraphIndex}`}>{lines.map((line, lineIndex) => <span key={lineIndex}>{lineIndex > 0 && <br />}{renderInline(line)}</span>)}</p>);
                }
            }
        });
    }
    return <div className="markdown-content">{rendered}</div>;
}
