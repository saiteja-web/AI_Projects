import axios from 'axios';
import {
    getReviewPayload,
    resumeReview,
    sendAgenticChatMessage,
    sendChatMessage,
} from './api';
import type { AgenticChatResponse, ChatResponse } from '../types';

jest.mock('axios', () => ({
    __esModule: true,
    default: {
        create: jest.fn(() => ({ post: jest.fn(), get: jest.fn() })),
    },
}));

const client = (axios.create as jest.Mock).mock.results[0].value as {
    post: jest.Mock;
    get: jest.Mock;
};

beforeEach(() => {
    client.post.mockReset();
    client.get.mockReset();
});

describe('chat API contracts', () => {
    it('keeps legacy chat on /api/chat with its original request body', async () => {
        const result: ChatResponse = { answer: 'Legacy answer', sources: [], session_id: 'session-1' };
        client.post.mockResolvedValue({ data: result });

        await expect(sendChatMessage('session-1', 'Question?', 'gemini-2.5-flash')).resolves.toEqual(result);
        expect(client.post).toHaveBeenCalledWith('/api/chat', {
            session_id: 'session-1',
            query: 'Question?',
            model_id: 'gemini-2.5-flash',
        });
    });

    it('sends agentic requests with their idempotency key to /api/agentic-chat', async () => {
        const result = { status: 'awaiting_review' } as AgenticChatResponse;
        client.post.mockResolvedValue({ data: result });

        await expect(sendAgenticChatMessage('session-1', 'Question?', 'gemini-2.5-flash', 'request-1')).resolves.toEqual(result);
        expect(client.post).toHaveBeenCalledWith('/api/agentic-chat', {
            session_id: 'session-1',
            query: 'Question?',
            model_id: 'gemini-2.5-flash',
            request_id: 'request-1',
        });
    });

    it('loads a pending review with its session and request identifiers', async () => {
        const result = { status: 'awaiting_review' } as AgenticChatResponse;
        client.get.mockResolvedValue({ data: result });

        await expect(getReviewPayload('review-1', 'session-1', 'request-1')).resolves.toEqual(result);
        expect(client.get).toHaveBeenCalledWith('/api/review/review-1', {
            params: { session_id: 'session-1', request_id: 'request-1' },
        });
    });

    it('sends the decision and optional comment to /api/review/resume', async () => {
        const result = { status: 'review_approved' } as AgenticChatResponse;
        const payload = {
            session_id: 'session-1',
            request_id: 'request-1',
            review_id: 'review-1',
            decision: 'approve' as const,
            comment: 'Checked citations.',
        };
        client.post.mockResolvedValue({ data: result });

        await expect(resumeReview(payload)).resolves.toEqual(result);
        expect(client.post).toHaveBeenCalledWith('/api/review/resume', payload);
    });
});
