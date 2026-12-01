"use strict";

const connection = document.querySelector("#connection");
const retryHealth = document.querySelector("#retry-health");
const documentCount = document.querySelector("#document-count");
const chunkCount = document.querySelector("#chunk-count");
const generationMode = document.querySelector("#generation-mode");
const modeSelect = document.querySelector("#retrieval-mode");
const resetButton = document.querySelector("#new-conversation");
const startPanel = document.querySelector("#start-panel");
const messages = document.querySelector("#messages");
const form = document.querySelector("#question-form");
const questionInput = document.querySelector("#question");
const sendButton = document.querySelector("#send-button");
const requestStatus = document.querySelector("#request-status");
const characterCount = document.querySelector("#character-count");

const modes = new Map([
  ["bm25", "BM25 · Từ khóa"],
  ["dense", "Dense · Ngữ nghĩa"],
  ["hybrid", "Hybrid · Kết hợp"],
  ["rerank", "Rerank · Xếp hạng lại"],
]);
const generators = new Map([
  ["gemini", "Gemini"],
  ["extractive", "Trích từ tài liệu"],
]);
const numberFormat = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 1 });

let pending = false;

function element(name, className, text) {
  const node = document.createElement(name);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function status(message, state = "") {
  requestStatus.dataset.state = state;
  requestStatus.textContent = message;
}

function setPending(value) {
  pending = value;
  sendButton.disabled = value;
  resetButton.disabled = value;
  modeSelect.disabled = value || !modeSelect.value;
  form.setAttribute("aria-busy", String(value));
}

function updateCharacterCount() {
  const count = questionInput.value.length;
  characterCount.hidden = count < questionInput.maxLength * 0.8;
  characterCount.textContent = `${count}/${questionInput.maxLength}`;
}

function updateConversationView() {
  const hasMessages = messages.childElementCount > 0;
  startPanel.hidden = hasMessages;
  messages.hidden = !hasMessages;
  resetButton.hidden = !hasMessages;
}

function reset() {
  if (pending) return;
  messages.replaceChildren();
  questionInput.value = "";
  status("");
  updateCharacterCount();
  updateConversationView();
  questionInput.focus({ preventScroll: true });
}

function displayCount(node, value) {
  node.textContent = Number.isInteger(value) && value >= 0 ? numberFormat.format(value) : "—";
}

async function loadHealth() {
  connection.dataset.state = "checking";
  connection.textContent = "Đang kiểm tra kết nối";
  retryHealth.hidden = true;

  try {
    const response = await fetch("/api/health", { signal: AbortSignal.timeout(8000) });
    if (!response.ok) throw new Error("Request failed");
    const health = await response.json();
    const available = Array.isArray(health.retrieval_modes)
      ? [...new Set(health.retrieval_modes.filter((mode) => modes.has(mode)))]
      : [];
    if (available.length === 0) throw new Error("No retrieval modes");

    const previousMode = modeSelect.value;
    const options = available.map((mode) => {
      const option = element("option", "", modes.get(mode));
      option.value = mode;
      return option;
    });
    modeSelect.replaceChildren(...options);
    modeSelect.value = available.includes(previousMode)
      ? previousMode
      : available.includes(health.default_retrieval) ? health.default_retrieval : available[0];
    modeSelect.disabled = pending;
    displayCount(documentCount, health.document_count);
    displayCount(chunkCount, health.chunk_count);
    generationMode.textContent = generators.get(health.generation_mode) ?? "—";
    connection.dataset.state = "ready";
    connection.textContent = "API sẵn sàng";
  } catch {
    const option = element("option", "", "Mặc định");
    option.value = "";
    modeSelect.replaceChildren(option);
    modeSelect.disabled = true;
    connection.dataset.state = "offline";
    connection.textContent = "Chưa kết nối được API";
    retryHealth.hidden = false;
  }
}

function safeSourceUrl(value) {
  try {
    const url = new URL(value);
    if (url.protocol === "https:" && !url.username && !url.password) return url.href;
  } catch {
    return null;
  }
  return null;
}

function sourcesSection(citations) {
  const section = element("section", "source-group");
  const list = element("ul", "source-list");
  const seen = new Set();
  for (const source of citations) {
    if (!source || typeof source.title !== "string") continue;
    const key = source.chunk_id || `${source.url}:${source.excerpt}`;
    if (seen.has(key)) continue;
    seen.add(key);

    const row = element("li");
    const url = safeSourceUrl(source.url);
    const title = element(url ? "a" : "span", "source-title", source.title);
    if (url) {
      title.href = url;
      title.target = "_blank";
      title.rel = "noopener noreferrer";
    }
    row.append(title);
    if (typeof source.excerpt === "string" && source.excerpt.trim()) {
      row.append(element("p", "", source.excerpt));
    }
    list.append(row);
  }
  if (list.childElementCount === 0) return null;
  section.append(element("h3", "", "Nguồn trích dẫn"), list);
  return section;
}

function questionMessage(question) {
  const article = element("article", "message message-user");
  article.append(element("h2", "", "Bạn"), element("p", "", question));
  return article;
}

function answerMessage(result) {
  const article = element("article", "message message-assistant");
  article.append(element("h2", "", "Ví Giải Đáp"));
  if (result.status === "abstained") {
    article.append(element("span", "answer-state", "Chưa đủ căn cứ để trả lời"));
  }
  article.append(element("p", "", result.answer));

  const sources = sourcesSection(Array.isArray(result.citations) ? result.citations : []);
  if (sources) article.append(sources);

  const info = [];
  const retrievalLabel = modes.get(result.retrieval_mode);
  const generationLabel = generators.get(result.generation_mode);
  const elapsed = result.timings_ms?.total;
  if (retrievalLabel) info.push(retrievalLabel.split(" · ")[0]);
  if (generationLabel) info.push(generationLabel);
  if (Number.isFinite(elapsed) && elapsed >= 0) info.push(`${numberFormat.format(elapsed)} ms`);
  if (info.length) {
    const meta = element("footer", "answer-meta");
    meta.append(...info.map((item) => element("span", "", item)));
    article.append(meta);
  }
  return article;
}

async function requestAnswer(question) {
  const payload = { question };
  if (modeSelect.value) payload.mode = modeSelect.value;
  const response = await fetch("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal: AbortSignal.timeout(90000),
  });
  if (response.status === 422) {
    throw new Error("Câu hỏi hoặc cách truy xuất chưa hợp lệ. Hãy thử đổi cách truy xuất hoặc viết lại câu hỏi.");
  }
  if (response.status === 429) throw new Error("Dịch vụ đang bận. Bạn có thể thử lại sau ít phút.");
  if (!response.ok) throw new Error("Chưa lấy được câu trả lời. Vui lòng thử lại.");
  const result = await response.json();
  if (!["answered", "abstained"].includes(result.status) || typeof result.answer !== "string" || !result.answer.trim()) {
    throw new Error("Phản hồi chưa đúng định dạng. Vui lòng thử lại.");
  }
  return result;
}

async function ask() {
  if (pending) return;
  const question = questionInput.value.trim();
  if (question.length < questionInput.minLength || question.length > questionInput.maxLength) {
    status(`Nhập câu hỏi từ ${questionInput.minLength} đến ${questionInput.maxLength} ký tự.`, "error");
    questionInput.focus();
    return;
  }

  const user = questionMessage(question);
  messages.append(user);
  updateConversationView();
  questionInput.value = "";
  updateCharacterCount();
  setPending(true);
  status("Đang tra tài liệu và chuẩn bị câu trả lời…");
  questionInput.focus({ preventScroll: true });
  user.scrollIntoView({ block: "nearest" });

  try {
    const result = await requestAnswer(question);
    const answer = answerMessage(result);
    messages.append(answer);
    status("");
    if (!questionInput.value) answer.scrollIntoView({ block: "nearest" });
    if (connection.dataset.state === "offline") void loadHealth();
  } catch (error) {
    user.remove();
    updateConversationView();
    if (!questionInput.value) questionInput.value = question;
    updateCharacterCount();
    const message = error.name === "TimeoutError" ? "Yêu cầu mất quá nhiều thời gian. Vui lòng thử lại."
      : error instanceof TypeError ? "Không kết nối được API. Kiểm tra máy chủ rồi thử lại."
        : error.message;
    status(message, "error");
  } finally {
    setPending(false);
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  void ask();
});
questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    if (!pending) form.requestSubmit();
  }
});
questionInput.addEventListener("input", updateCharacterCount);
resetButton.addEventListener("click", reset);
retryHealth.addEventListener("click", loadHealth);
for (const suggestion of document.querySelectorAll("[data-question]")) {
  suggestion.addEventListener("click", () => {
    if (pending) return;
    questionInput.value = suggestion.dataset.question;
    form.requestSubmit();
  });
}

void loadHealth();
