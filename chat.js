const chatContent = document.getElementById('chat-content');
const userInput = document.getElementById('user-input');
const sendBtn = document.getElementById('send-btn');
const chatToggleBtn = document.getElementById('chat-toggle-btn');
const chatWindow = document.getElementById('chat-window');
const closeChat = document.getElementById('close-chat');

chatToggleBtn.onclick = () => {
    chatWindow.style.display = chatWindow.style.display === 'none' ? 'flex' : 'none';
};

closeChat.onclick = () => {
    chatWindow.style.display = 'none';
};

async function sendMessage() {
    const text = userInput.value.trim();
    if (!text) return;

    appendMessage('user', text);
    userInput.value = '';

    try {
        // FastAPI 서버(/chat)로 데이터 전송
        const response = await fetch("http://127.0.0.1:8000/chat", {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            // 1. [수정] 서버가 기다리는 키값 'message'로 변경
            body: JSON.stringify({ message: text }) 
        });

        const data = await response.json();
        
        // 2. [수정] 서버가 주는 키값 'answer'로 변경
        appendMessage('bot', data.answer); 
        
    } catch (error) {
        console.error("Error:", error);
        appendMessage('bot', "서버와 연결할 수 없습니다. FastAPI가 켜져 있는지 확인해 주세요.");
    }
}

function appendMessage(sender, text) {
    const msgDiv = document.createElement('div');
    msgDiv.className = `message ${sender === 'user' ? 'user-msg' : 'bot-msg'}`;
    msgDiv.innerText = text;
    chatContent.appendChild(msgDiv);
    chatContent.scrollTop = chatContent.scrollHeight;
}

sendBtn.onclick = sendMessage;
userInput.onkeypress = (e) => { if (e.key === 'Enter') sendMessage(); };