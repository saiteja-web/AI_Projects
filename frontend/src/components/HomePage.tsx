import { useState } from 'react';
import { Link } from 'react-router-dom';
import { uploadPDF } from '../services/api';
import type { UploadResponse } from '../types';

export function HomePage() {
    const [file, setFile] = useState<File | null>(null);
    const [uploadResult, setUploadResult] = useState<UploadResponse | null>(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);

    const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
        const selectedFile = event.target.files?.[0];
        if (!selectedFile) return;
        if (!selectedFile.name.toLowerCase().endsWith('.pdf')) {
            setError('Only PDF files are allowed.');
            setFile(null);
            return;
        }
        setFile(selectedFile);
        setError(null);
        setUploadResult(null);
    };

    const handleUpload = async () => {
        if (!file || loading) return;
        setLoading(true);
        setError(null);
        try {
            setUploadResult(await uploadPDF(file));
        } catch (uploadError) {
            setError(uploadError instanceof Error ? uploadError.message : 'Upload failed. Please try again.');
        } finally {
            setLoading(false);
        }
    };

    return (
        <main className="landing-page">
            <header className="landing-header">
                <Link to="/" className="brand-lockup" aria-label="DocuMind Intelligence home">
                    <span className="brand-mark" aria-hidden="true">D</span>
                    <span className="brand-name">DocuMind<span>Intelligence</span></span>
                </Link>
                <span className="landing-header-note">Private document workspace</span>
            </header>

            <section className="landing-content">
                <div className="landing-intro">
                    <span className="landing-kicker"><span className="context-dot" />DOCUMENT INTELLIGENCE</span>
                    <h1>Make your documents<br /><em>easier to understand.</em></h1>
                    <p>Bring a PDF into a focused workspace. Ask questions, explore source citations, and review answers grounded in your document.</p>
                </div>

                <section className="upload-card" aria-labelledby="upload-heading">
                    <div className="upload-card-top"><div className="upload-icon" aria-hidden="true">↑</div><div><h2 id="upload-heading">Start with a document</h2><p>Upload a PDF to create a new conversation.</p></div></div>
                    <label className={`upload-dropzone${file ? ' has-file' : ''}`} htmlFor="file-upload">
                        <input type="file" accept="application/pdf,.pdf" onChange={handleFileChange} id="file-upload" />
                        <span className="dropzone-icon" aria-hidden="true">▤</span>
                        {file ? <><strong>{file.name}</strong><small>{(file.size / (1024 * 1024)).toFixed(2)} MB · Ready to upload</small></> : <><strong>Choose a PDF document</strong><small>Browse your files to get started</small></>}
                        <span className="browse-button">Browse files</span>
                    </label>
                    {error && <p className="workspace-error" role="alert">{error}</p>}
                    {file && <button className="upload-submit" type="button" onClick={() => void handleUpload()} disabled={loading}>{loading ? 'Preparing document…' : 'Upload and open chat'}<span aria-hidden="true">→</span></button>}
                    {uploadResult && (
                        <div className="upload-success" role="status">
                            <div><strong>{uploadResult.filename}</strong><span>Document is ready in its new session.</span></div>
                            <Link className="primary-link-button" to={`/chat/${uploadResult.session_id}`}>Open conversation <span aria-hidden="true">→</span></Link>
                        </div>
                    )}
                    <p className="upload-footnote">PDF files only. Your document is available in its own session.</p>
                </section>

                <div className="landing-features" aria-label="Workspace features">
                    <div><span aria-hidden="true">⌕</span><strong>Grounded answers</strong><small>Responses include page and section references.</small></div>
                    <div><span aria-hidden="true">◈</span><strong>Review when needed</strong><small>Conflicting evidence can be sent for review.</small></div>
                    <div><span aria-hidden="true">↗</span><strong>Keep your context</strong><small>Return to a session and its conversation history.</small></div>
                </div>
            </section>
            <footer className="landing-footer">DocuMind Intelligence <span>•</span> Document conversations, with sources.</footer>
        </main>
    );
}
