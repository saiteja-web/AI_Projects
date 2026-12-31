import axios from 'axios';
import type {
    AgenticChatResponse,
    ChatHistory,
    ChatResponse,
    ModelsResponse,
    ReviewResumeRequest,
    UploadResponse,
} from '../types';


// Base URL for backend API
const API_URL = 'http://localhost:8001';

// Create an axios instance with base URL
const api=axios.create({
    baseURL:API_URL,
});

// Upload a PDF file
export async function uploadPDF(file:File): Promise<UploadResponse>{
    const formData=new FormData();
    formData.append('file',file)
    const response = await api.post<UploadResponse>('/api/upload',formData,{
        headers:{
            'Content-Type':'multipart/form-data',
        },
    });

    return response.data;

}
// send a chat message
export async function sendChatMessage(
    sessionId: string,
    query: string,
    modelId?: string
): Promise<ChatResponse> {
    const response = await api.post<ChatResponse>('/api/chat', {
        session_id: sessionId,
        query,
        model_id: modelId,
    });
    return response.data;
}

// Send a question through the LangGraph Agentic RAG endpoint. This is separate
// from sendChatMessage so the legacy /api/chat contract stays intact.
export async function sendAgenticChatMessage(
    sessionId: string,
    query: string,
    modelId?: string,
    requestId?: string
): Promise<AgenticChatResponse> {
    const response = await api.post<AgenticChatResponse>('/api/agentic-chat', {
        session_id: sessionId,
        query,
        model_id: modelId,
        ...(requestId ? { request_id: requestId } : {}),
    });
    return response.data;
}

export async function getReviewPayload(
    reviewId: string,
    sessionId: string,
    requestId: string
): Promise<AgenticChatResponse> {
    const response = await api.get<AgenticChatResponse>(
        `/api/review/${encodeURIComponent(reviewId)}`,
        { params: { session_id: sessionId, request_id: requestId } }
    );
    return response.data;
}

export async function resumeReview(
    request: ReviewResumeRequest
): Promise<AgenticChatResponse> {
    const response = await api.post<AgenticChatResponse>('/api/review/resume', request);
    return response.data;
}
// Get chat history for a session
export async function getChatHistory(sessionId: string,signal?: AbortSignal): Promise<ChatHistory> {
    const response = await api.get<ChatHistory>(`/api/history/${sessionId}`,{signal});
    return response.data;
}

// Get available LLM models
export async function fetchModels(signal?: AbortSignal): Promise<ModelsResponse> {
    const response = await api.get<ModelsResponse>('/models/',{signal:signal});
    return response.data;
}

// Health check
export async function healthCheck(): Promise<{ status: string }> {
    const response = await api.get('/health');
    return response.data;
}
