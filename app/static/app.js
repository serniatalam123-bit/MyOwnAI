const $ = (id) => document.getElementById(id);

const els = {
  status: $("status"),
  prompt: $("prompt"),
  maxTokens: $("maxTokens"),
  temperature: $("temperature"),
  topK: $("topK"),
  seed: $("seed"),
  generate: $("generate"),
  copy: $("copy"),
  output: $("output"),
  meta: $("meta"),
  error: $("error"),
};

let busy = false;

function setBadge(text, kind) {
  els.status.textContent = text;
  els.status.className = `badge badge--${kind}`;
}

function showError(message) {
  els.error.textContent = message;
  els.error.hidden = false;
}

function clearError() {
  els.error.hidden = true;
  els.error.textContent = "";
}

function describeError(payload, response) {
  if (!payload) return `Request failed (HTTP ${response.status}).`;
  const detail = payload.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((item) => `${(item.loc || []).join(".")}: ${item.msg}`)
      .join("; ");
  }
  return `Request failed (HTTP ${response.status}).`;
}

async function refreshStatus() {
  try {
    const response = await fetch("/api/model/status");
    const data = await response.json();
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    if (data.loaded) {
      const step = data.step == null ? "unknown" : data.step;
      setBadge(`Model ready · step ${step} · ${data.device}`, "ok");
      els.meta.textContent =
        `Checkpoint: ${data.checkpoint} · ${data.parameters_total?.toLocaleString() ?? "?"} parameters`;
    } else {
      setBadge("No checkpoint loaded", "warn");
      showError(
        data.error ||
          "No model is loaded. Start the server with --checkpoint PATH."
      );
    }
  } catch (error) {
    setBadge("Server unreachable", "err");
    showError(`Could not reach the local server: ${error.message}`);
  }
}

function readNumber(input, fallback, { integer = false } = {}) {
  const raw = input.value.trim();
  if (raw === "") return fallback;
  const value = Number(raw);
  if (!Number.isFinite(value)) return fallback;
  return integer ? Math.trunc(value) : value;
}

async function generate() {
  if (busy) return;
  busy = true;
  els.generate.disabled = true;
  els.generate.textContent = "Generating…";
  clearError();
  els.meta.textContent = "";

  const seedRaw = els.seed.value.trim();
  const body = {
    prompt: els.prompt.value,
    max_new_tokens: readNumber(els.maxTokens, 128, { integer: true }),
    temperature: readNumber(els.temperature, 0.8),
    top_k: readNumber(els.topK, 40, { integer: true }),
    seed: seedRaw === "" ? null : readNumber(els.seed, null, { integer: true }),
  };

  try {
    const response = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    let payload = null;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
    if (!response.ok) {
      showError(describeError(payload, response));
      return;
    }
    els.output.textContent = payload.full_text;
    els.meta.textContent = `${payload.generated_tokens} tokens generated on ${payload.device}.`;
  } catch (error) {
    showError(`Generation failed: ${error.message}`);
  } finally {
    busy = false;
    els.generate.disabled = false;
    els.generate.textContent = "Generate";
  }
}

async function copyOutput() {
  const text = els.output.textContent;
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    els.copy.textContent = "Copied";
    setTimeout(() => (els.copy.textContent = "Copy"), 1200);
  } catch {
    showError("Clipboard access was blocked by the browser.");
  }
}

els.generate.addEventListener("click", generate);
els.copy.addEventListener("click", copyOutput);
els.prompt.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    generate();
  }
});

refreshStatus();
