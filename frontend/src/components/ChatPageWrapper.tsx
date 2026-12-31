import {ChatPage} from './ChatPage';
import { useParams } from 'react-router-dom';
import { NotFoundPage } from './NotFoundPage';

export function ChatPageWrapper() {
    const { sessionId } = useParams();
    
 if(!sessionId||sessionId.trim() === '') {
 return (
            //    <h1>Chat Page for Session: {sessionId}</h1>
            <NotFoundPage />
        );        
    }
    else{

        return (
            //    <h1>Chat Page for Session: {sessionId}</h1>
            <ChatPage sessionId={sessionId } />
        );
    }
}