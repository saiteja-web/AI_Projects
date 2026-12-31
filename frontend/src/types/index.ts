// this represents a single source citation attached to an AI message
interface SourceRef {
    page: number;
    section: string;
}

// this represents a single message in the chat history
interface Message{
    id:string;
    role:'user'|'ai';
    content:string;
    sources:SourceRef[];
    created_at:string;
}

// the response from GET /api/history/{session_id}
interface ChatHistory {
    session_id: string;
    messages: Message[];
}
// the response from POST /api/upload
interface UploadResponse{
    session_id:string;
    filename:string;
    status: string;
}
// The response from POST /api/chat
interface ChatResponse {
    answer: string;
    sources: SourceRef[];
    session_id: string;
}

type AgenticChatStatus =
    | 'completed'
    | 'awaiting_review'
    | 'review_approved'
    | 'review_rejected'
    | 'insufficient_evidence'
    | 'failed';

interface ReviewEvidence {
    chunk_id: string;
    text: string;
    metadata: Record<string, unknown>;
}

interface ReviewPayload {
    review_id: string;
    original_question: string;
    draft_answer: string;
    relevant_evidence: ReviewEvidence[];
    citations: SourceRef[];
    reason: string;
    available_decisions: Array<'approve' | 'reject'>;
}

interface AgenticChatResponse extends ChatResponse {
    status: AgenticChatStatus;
    request_id: string | null;
    review_id: string | null;
    review_payload: ReviewPayload | null;
}

interface ReviewResumeRequest {
    session_id: string;
    request_id: string;
    review_id: string;
    decision: 'approve' | 'reject';
    comment?: string;
}

// The request body for POST /api/chat
interface ChatRequest {
    session_id: string;
    query: string;
    model_id?: string;
}

// LLM Model info
interface ModelInfo {
    id: string;
    name: string;
    context_tokens?: number;
    description: string;
}

// Response from GET /models/
interface ModelsResponse {
    models: ModelInfo[];
    default_model: string;
}

export type {
    Message,
    ChatHistory,
    ChatResponse,
    AgenticChatResponse,
    AgenticChatStatus,
    ReviewPayload,
    ReviewEvidence,
    ReviewResumeRequest,
    UploadResponse,
    ChatRequest,
    ModelInfo,
    ModelsResponse,
    SourceRef,
};
