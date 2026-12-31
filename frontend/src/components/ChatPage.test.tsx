import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { ChatPage } from './ChatPage';
import {
    fetchModels,
    getChatHistory,
    getReviewPayload,
    resumeReview,
    sendAgenticChatMessage,
} from '../services/api';
import type { AgenticChatResponse, ReviewPayload } from '../types';

jest.mock('../services/api', () => ({
    fetchModels: jest.fn(),
    getChatHistory: jest.fn(),
    getReviewPayload: jest.fn(),
    resumeReview: jest.fn(),
    sendAgenticChatMessage: jest.fn(),
    uploadPDF: jest.fn(),
}));

const mockedFetchModels = jest.mocked(fetchModels);
const mockedGetChatHistory = jest.mocked(getChatHistory);
const mockedGetReviewPayload = jest.mocked(getReviewPayload);
const mockedResumeReview = jest.mocked(resumeReview);
const mockedSendAgenticChatMessage = jest.mocked(sendAgenticChatMessage);

beforeAll(() => {
    window.HTMLElement.prototype.scrollIntoView = jest.fn();
    Object.defineProperty(window.crypto, 'randomUUID', {
        configurable: true,
        value: jest.fn(() => 'generated-request-id'),
    });
});

const sessionId = 'session-123';
const requestId = 'request-456';
const reviewId = 'review-789';
const storageKey = `agentic-review:${sessionId}`;

const reviewPayload: ReviewPayload = {
    review_id: reviewId,
    original_question: 'What is the policy?',
    draft_answer: 'The policy allows 24 days.',
    relevant_evidence: [{
        chunk_id: 'chunk-1',
        text: 'Employees receive 24 days.',
        metadata: { page: 2, section: 'Leave' },
    }],
    citations: [{ page: 2, section: 'Leave' }],
    reason: 'Two documents report different entitlements.',
    available_decisions: ['approve', 'reject'],
};

function response(overrides: Partial<AgenticChatResponse> = {}): AgenticChatResponse {
    return {
        answer: '',
        sources: [],
        session_id: sessionId,
        status: 'awaiting_review',
        request_id: requestId,
        review_id: reviewId,
        review_payload: reviewPayload,
        ...overrides,
    };
}

function renderChat() {
    return render(
        <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
            <ChatPage sessionId={sessionId} />
        </MemoryRouter>
    );
}

async function submitQuestion(question = 'What is the policy?') {
    fireEvent.change(screen.getByPlaceholderText('Ask a question about your document...'), {
        target: { value: question },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Send' }));
}

beforeEach(() => {
    sessionStorage.clear();
    mockedFetchModels.mockResolvedValue({ models: [], default_model: 'gemini-2.5-flash' });
    mockedGetChatHistory.mockResolvedValue({ session_id: sessionId, messages: [] });
});

describe('ChatPage Agentic RAG integration', () => {
    it('shows a completed answer and its citations', async () => {
        mockedSendAgenticChatMessage.mockResolvedValue(response({
            status: 'completed',
            answer: 'The policy allows 24 days.',
            sources: [{ page: 2, section: 'Leave' }],
            review_id: null,
            review_payload: null,
        }));

        renderChat();
        await submitQuestion();

        expect(await screen.findByText('The policy allows 24 days.')).toBeInTheDocument();
        expect(screen.getByText('p.2 · Leave')).toBeInTheDocument();
        expect(mockedSendAgenticChatMessage).toHaveBeenCalledWith(
            sessionId,
            'What is the policy?',
            'gemini-2.5-flash',
            expect.any(String)
        );
    });

    it('loads and displays the existing conversation history', async () => {
        mockedGetChatHistory.mockResolvedValue({
            session_id: sessionId,
            messages: [{
                id: 'history-message-1',
                role: 'ai',
                content: 'Earlier answer from this document.',
                sources: [],
                created_at: '2026-01-01T00:00:00Z',
            }],
        });

        renderChat();

        expect(await screen.findByText('Earlier answer from this document.')).toBeInTheDocument();
        expect(mockedGetChatHistory).toHaveBeenCalledWith(sessionId, expect.any(AbortSignal));
    });

    it('shows the review reason, draft, evidence, citations, and stores only identifiers', async () => {
        mockedSendAgenticChatMessage.mockResolvedValue(response());

        renderChat();
        await submitQuestion();

        expect(await screen.findByText('Answer review required')).toBeInTheDocument();
        expect(screen.getByText(reviewPayload.reason)).toBeInTheDocument();
        expect(screen.getByText(reviewPayload.draft_answer)).toBeInTheDocument();
        expect(screen.getByText('Employees receive 24 days.')).toBeInTheDocument();
        expect(screen.getAllByText('p.2 · Leave')).toHaveLength(2);
        expect(JSON.parse(sessionStorage.getItem(storageKey) ?? '{}')).toEqual({ requestId, reviewId });
    });

    it('resumes an approved review and displays the terminal answer', async () => {
        mockedSendAgenticChatMessage.mockResolvedValue(response());
        mockedResumeReview.mockResolvedValue(response({
            status: 'review_approved',
            answer: 'Approved: the policy allows 24 days.',
            review_id: null,
            review_payload: null,
        }));

        renderChat();
        await submitQuestion();
        await screen.findByRole('button', { name: 'Approve' });
        fireEvent.change(screen.getByLabelText('Reviewer comment (optional)'), {
            target: { value: 'Citations checked.' },
        });
        fireEvent.click(screen.getByRole('button', { name: 'Approve' }));

        expect(await screen.findByText('Approved: the policy allows 24 days.')).toBeInTheDocument();
        expect(mockedResumeReview).toHaveBeenCalledWith({
            session_id: sessionId,
            request_id: requestId,
            review_id: reviewId,
            decision: 'approve',
            comment: 'Citations checked.',
        });
        expect(sessionStorage.getItem(storageKey)).toBeNull();
    });

    it('resumes a rejected review and displays the returned rejection response', async () => {
        mockedSendAgenticChatMessage.mockResolvedValue(response());
        mockedResumeReview.mockResolvedValue(response({
            status: 'review_rejected',
            answer: 'This draft was not approved. Please clarify the question or provide more information.',
            review_id: null,
            review_payload: null,
        }));

        renderChat();
        await submitQuestion();
        fireEvent.click(await screen.findByRole('button', { name: 'Reject' }));

        expect(await screen.findByText(/This draft was not approved/)).toBeInTheDocument();
        expect(mockedResumeReview).toHaveBeenCalledWith(expect.objectContaining({
            decision: 'reject',
            session_id: sessionId,
            request_id: requestId,
            review_id: reviewId,
        }));
        expect(sessionStorage.getItem(storageKey)).toBeNull();
    });

    it('keeps pending review information when resume fails', async () => {
        mockedSendAgenticChatMessage.mockResolvedValue(response());
        mockedResumeReview.mockRejectedValue(new Error('Review service unavailable'));

        renderChat();
        await submitQuestion();
        fireEvent.click(await screen.findByRole('button', { name: 'Approve' }));

        expect(await screen.findByRole('alert')).toHaveTextContent('Review service unavailable');
        expect(screen.getByText(reviewPayload.draft_answer)).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Approve' })).toBeEnabled();
        expect(sessionStorage.getItem(storageKey)).not.toBeNull();
    });

    it('restores an interrupted review from stored identifiers after a page refresh', async () => {
        sessionStorage.setItem(storageKey, JSON.stringify({ requestId, reviewId }));
        mockedGetReviewPayload.mockResolvedValue(response());

        renderChat();

        expect(await screen.findByText(reviewPayload.draft_answer)).toBeInTheDocument();
        expect(mockedGetReviewPayload).toHaveBeenCalledWith(reviewId, sessionId, requestId);
    });

    it('shows initial API failures and restores the question for retry', async () => {
        mockedSendAgenticChatMessage.mockRejectedValue(new Error('Agentic API unavailable'));

        renderChat();
        await submitQuestion('Retry this question');

        expect(await screen.findByRole('alert')).toHaveTextContent('Agentic API unavailable');
        expect(screen.getByPlaceholderText('Ask a question about your document...')).toHaveValue('Retry this question');
    });

    it('blocks duplicate question submissions while the request is in flight', async () => {
        let finishRequest!: (value: AgenticChatResponse) => void;
        mockedSendAgenticChatMessage.mockReturnValue(new Promise((resolve) => {
            finishRequest = resolve;
        }));

        renderChat();
        await submitQuestion();
        const sendButton = screen.getByRole('button', { name: 'Sending…' });
        expect(sendButton).toBeDisabled();
        fireEvent.click(sendButton);
        expect(mockedSendAgenticChatMessage).toHaveBeenCalledTimes(1);

        finishRequest(response({
            status: 'completed',
            answer: 'Done.',
            review_id: null,
            review_payload: null,
        }));
        expect(await screen.findByText('Done.')).toBeInTheDocument();
    });

    it('keeps stored review identifiers when review detail recovery fails', async () => {
        sessionStorage.setItem(storageKey, JSON.stringify({ requestId, reviewId }));
        mockedGetReviewPayload.mockRejectedValue(new Error('Review lookup failed'));

        renderChat();

        expect(await screen.findByRole('alert')).toHaveTextContent('Review lookup failed');
        expect(screen.getByRole('button', { name: 'Retry review details' })).toBeEnabled();
        expect(sessionStorage.getItem(storageKey)).not.toBeNull();
    });
});
