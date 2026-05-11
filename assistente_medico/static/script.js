document.addEventListener('DOMContentLoaded', () => {
    const chatBox = document.getElementById('chat-box');
    const userInput = document.getElementById('user-input');
    const sendBtn = document.getElementById('send-btn');
    const typingIndicator = document.getElementById('typing-indicator');

    // Manda mensagem ao apertar Enter (sem shift)
    userInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    sendBtn.addEventListener('click', sendMessage);

    async function sendMessage() {
        const text = userInput.value.trim();
        if (!text) return;

        // Limpa input e redimensiona
        userInput.value = '';
        
        // Renderiza bolha do usuário
        appendMessage(text, 'user');

        // Mostra digitando
        typingIndicator.style.display = 'flex';
        chatBox.scrollTop = chatBox.scrollHeight;

        try {
            // Timeout de 10 minutos para máquinas mais lentas
            const controller = new AbortController();
            const timeoutId = setTimeout(() => controller.abort(), 600000);

            // Chamada para a API (FastAPI backend rodando no localhost:8000)
            const response = await fetch('/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ message: text }),
                signal: controller.signal
            });

            clearTimeout(timeoutId);

            const data = await response.json();
            
            // Esconde digitando
            typingIndicator.style.display = 'none';

            if (data.error) {
                // Exibe mensagem de erro retornada pelo backend
                appendMessage('⚠️ ' + data.error, 'ai');
            } else if (data.reply) {
                // Renderiza resposta da IA convertido de Markdown para HTML
                appendMessage(marked.parse(data.reply), 'ai', true);
            }

        } catch (error) {
            typingIndicator.style.display = 'none';
            appendMessage("Desculpe, ocorreu um erro de conexão com o sistema central. Verifique se o backend Python foi inicializado e se a IA foi baixada.", 'ai');
        }
    }

    function appendMessage(text, sender, isHTML = false) {
        const msgDiv = document.createElement('div');
        msgDiv.className = `message ${sender}-message`;

        const bubble = document.createElement('div');
        bubble.className = 'bubble';
        
        if (isHTML) {
            bubble.innerHTML = text; // Saída processada pelo marked.js
        } else {
            bubble.textContent = text;
        }

        msgDiv.appendChild(bubble);
        chatBox.appendChild(msgDiv);

        // Desce a barra de rolagem dinamicamente
        chatBox.scrollTop = chatBox.scrollHeight;
    }
});
