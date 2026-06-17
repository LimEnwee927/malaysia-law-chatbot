const SESSION_KEY = "law_chat_session_id";

async function sendMessage() {
    const input = document.getElementById("userInput");
    const message = input.value.trim();
    if (!message) return;

    addMessage("You", message);
    input.value = "";

    const loadingId = addLoadingMessage();
    const sessionId = localStorage.getItem(SESSION_KEY);

    try {
        const res = await fetch("/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ message, session_id: sessionId })
        });

        removeLoadingMessage(loadingId);
        const data = await res.json();

        if (data.session_id) {
            localStorage.setItem(SESSION_KEY, data.session_id);
        }

        addMessage("Bot", data.error ? "Error: " + data.error : data.reply);

    } catch (err) {
        removeLoadingMessage(loadingId);
        addMessage("Bot", "Server error: " + err.message);
    }
}

function addLoadingMessage() {
    const chatbox = document.getElementById("chatbox");
    const msg = document.createElement("div");
    msg.className = "bot-msg";
    msg.id = "loading-" + Date.now();
    msg.innerHTML = "<b>Bot:</b> <i>Thinking...</i>";
    chatbox.appendChild(msg);
    chatbox.scrollTop = chatbox.scrollHeight;
    return msg.id;
}

function removeLoadingMessage(id) {
    const el = document.getElementById(id);
    if (el) el.remove();
}

function addMessage(sender, text) {
    const chatbox = document.getElementById("chatbox");
    const msg = document.createElement("div");
    msg.className = sender === "You" ? "user-msg" : "bot-msg";
    msg.innerHTML = `<b>${sender}:</b> ${text}`;
    chatbox.appendChild(msg);
    chatbox.scrollTop = chatbox.scrollHeight;
}
