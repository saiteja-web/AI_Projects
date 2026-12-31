import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { HomePage } from './HomePage';
import { uploadPDF } from '../services/api';

jest.mock('../services/api', () => ({ uploadPDF: jest.fn() }));

const mockedUploadPDF = jest.mocked(uploadPDF);

it('uploads a selected PDF and links to the created document session', async () => {
    mockedUploadPDF.mockResolvedValue({
        session_id: 'uploaded-session',
        filename: 'handbook.pdf',
        status: 'processed',
    });
    render(<MemoryRouter><HomePage /></MemoryRouter>);

    fireEvent.change(document.getElementById('file-upload') as HTMLInputElement, {
        target: { files: [new File(['document'], 'handbook.pdf', { type: 'application/pdf' })] },
    });
    fireEvent.click(screen.getByRole('button', { name: /upload and open chat/i }));

    expect(await screen.findByText('handbook.pdf')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /open conversation/i })).toHaveAttribute('href', '/chat/uploaded-session');
    expect(mockedUploadPDF).toHaveBeenCalledWith(expect.any(File));
});
