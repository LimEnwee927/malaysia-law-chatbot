const SESSION_KEY = "law_chat_session_id";

marked.setOptions({ breaks: true });

document.addEventListener("DOMContentLoaded", () => {
  const ta = document.getElementById("userInput");

  // Enter sends, Shift+Enter adds newline
  ta.addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });

  // Auto-grow textarea
  ta.addEventListener("input", () => {
    ta.style.height = "auto";
    ta.style.height = ta.scrollHeight + "px";
  });
});

async function sendMessage() {
  const input = document.getElementById("userInput");
  const message = input.value.trim();
  if (!message) return;

  addMessage("user", message);
  input.value = "";
  input.style.height = "auto";

  const loadingId = addThinking();
  const sessionId = localStorage.getItem(SESSION_KEY);

  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, session_id: sessionId })
    });

    removeThinking(loadingId);
    const data = await res.json();

    if (data.session_id) {
      localStorage.setItem(SESSION_KEY, data.session_id);
    }

    addMessage("bot", data.error ? "Error: " + data.error : data.reply);

  } catch (err) {
    removeThinking(loadingId);
    addMessage("bot", "Connection error: " + err.message);
  }
}

async function resetChat() {
  const sessionId = localStorage.getItem(SESSION_KEY);
  if (sessionId) {
    await fetch("/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId })
    });
    localStorage.removeItem(SESSION_KEY);
  }
  document.getElementById("chatbox").innerHTML = "";
}

function addMessage(role, text) {
  const chatbox = document.getElementById("chatbox");

  const row = document.createElement("div");
  row.className = `msg-row ${role}`;

  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.textContent = role === "user" ? "You" : "J";

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  if (role === "bot") {
    // Split off citation block — catches **Legal References:, ## Legal References:,
    // **References:, ## References:, and plain Legal References: variants
    const citIdx = text.search(/(?:\*+|#{1,3}\s*)?Legal\s+References?:|(?:\*+|#{1,3}\s*)References?:/i);
    if (citIdx > 0) {
      const mainText = text.slice(0, citIdx).trim();
      const citText  = text.slice(citIdx).trim();
      bubble.innerHTML = marked.parse(mainText);

      const cite = document.createElement("div");
      cite.className = "citation-block";
      cite.innerHTML = marked.parse(citText);
      bubble.appendChild(cite);
    } else {
      bubble.innerHTML = marked.parse(text);
    }
  } else {
    bubble.textContent = text;
  }

  row.appendChild(avatar);
  row.appendChild(bubble);
  chatbox.appendChild(row);
  chatbox.scrollTop = chatbox.scrollHeight;
}

function addThinking() {
  const chatbox = document.getElementById("chatbox");
  const row = document.createElement("div");
  row.className = "msg-row bot";
  const id = "thinking-" + Date.now();
  row.id = id;
  row.innerHTML = `
    <div class="avatar">J</div>
    <div class="bubble thinking"><span></span><span></span><span></span></div>
  `;
  chatbox.appendChild(row);
  chatbox.scrollTop = chatbox.scrollHeight;
  return id;
}

function removeThinking(id) {
  const el = document.getElementById(id);
  if (el) el.remove();
}
