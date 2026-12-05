"use strict";

const $ = (id) => document.getElementById(id);
const key = document.querySelector('meta[name="notai-key"]').content;
const effortLevels = ["Low", "Medium", "High", "Max"];
const sizeLabels = {Tiny: "Tiny", Small: "Small", Oeuvre: "Oeuvre", Ode: "Ode", Parable: "Parable"};
const views = ["chat", "train", "models", "servers", "settings"];
const defaults = {theme: "system", density: "comfortable", motion: "system", accent: "lime",
                  custom: true, enter: true, details: false, tooltips: true, privacy: true};
const pathFields = ["folder", "validation-folder", "import-model-folder"];
let scanPreview;

function basename(value) {
    return value.replace(/[\\/]+$/, "").split(/[\\/]/).at(-1) || "(root)";
}

function privateText(value) {
    if (!appearance.privacy || typeof value !== "string") return value;
    for (const id of pathFields) {
        const paths = ($(id)?.value || "").split(/\r?\n/).map(s => s.trim()).filter(s => /[\\/]/.test(s));
        for (const path of paths.sort((a, b) => b.length - a.length)) value = value.replaceAll(path, basename(path));
    }
    return value
        .replace(/\[\d{1,2}[/.-]\d{1,2}[/.-]\d{4}\s+\d{1,2}:\d{2}(?::\d{2})?\]\s*[^:\r\n]{1,80}:/g, "[speaker hidden]:")
        .replace(/(?:https?:\/\/)[^\s<>"']+/gi, "[link hidden]")
        .replace(/(?:\b[A-Z]:[\\/]|\\\\|\/(?:home|Users|mnt|tmp|var|private|opt|media)\/)[^\r\n"'<>,;|]+/gi, path => basename(path.trimEnd()))
        .replace(/[\w.+-]+@[\w.-]+\.[a-z]{2,}|\b(?:github_pat_|ghp_|sk-)[\w-]+/gi, "[redacted]")
        .replace(/\b(?:\d{1,3}\.){3}\d{1,3}\b|(?<!\w)(?:[\da-f]{0,4}:){2,}[\da-f:]+(?!\w)/gi, "[address hidden]")
        .replace(/(?<!\w)(?:\+?\d[ ()-]*){9,}(?!\w)/g, "[number hidden]");
}

function refreshPathHints() {
    for (const id of pathFields) {
        const field = $(id);
        const hint = field?.nextElementSibling;
        if (hint?.classList.contains("private-path-preview"))
            hint.textContent = field.value.split(/\r?\n/).map(value => value.trim()).filter(Boolean)
                .map(basename).join("\n") || field.placeholder;
    }
}
let appearance = {...defaults};
const networkFields = ["architecture", "width", "layers", "context", "vocab", "heads", "kernel", "state_size", "dropout", "tied"];
const profileFields = ["engine", "size", ...networkFields, "device", "device_index", "workers", "initialization", "epochs", "lr", "batch",
    "validation", "steps", "seed", "mixed_precision", "tf32", "optimizer", "schedule", "warmup", "weight_decay", "clip_norm",
    "validate_every", "validation_batches", "checkpoint_every", "patience", "index_passages"];
const bundledModels = ["starter-small", "starter-native", "starter-neural", "starter-neural-11", "starter-neural-111", "starter-neural-112"];
function modelTitle(model) {
    const name = model.name.replace(/^NOTAI(?=[ -])/, "NUMB");
    return model.id.startsWith("starter-neural") ? name + " (pretrained)" : name;
}
const phaseNames = {idle: "Idle", running: "Running", stopping: "Stopping", finished: "Saved", failed: "Failed", cancelled: "Stopped"};
const formatNumber = new Intl.NumberFormat();
const compact = new Intl.NumberFormat(undefined, {notation: "compact", maximumFractionDigits: 2});
const settingInputs = ["effort", "mode", "chat-engine", "context-match", "system", "temperature", "top-k", "max-tokens", "chat-seed", "use-history", "force-reply"];
const computeDefaults = {device: "auto", adapter: "-1", threads: 4, fallback: true};
let compute = {...computeDefaults};
const state = {info: null, hardware: null, models: [], profiles: [], chats: [], active: null, job: null,
               view: "chat", busy: false, generation: 0, resume: null, retryAssistant: false};
let toastTimer;

function node(tag, className = "", string = "") {
    const item = document.createElement(tag);
    if (className) item.className = className;
    if (string) item.textContent = privateText(string);
    return item;
}

function button(text, className, action) {
    const item = node("button", className, text);
    item.type = "button";
    item.addEventListener("click", action);
    return item;
}

function toast(text, error = false) {
    const item = $("toast");
    item.textContent = privateText(text);
    item.classList.toggle("error", error);
    item.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { item.hidden = true; }, error ? 8000 : 3400);
}

async function api(route, payload) {
    const headers = {"X-NOTAI-Key": key};
    let response;
    if (payload === undefined) {
        response = await fetch("/api/" + route, {headers});
    } else {
        headers["Content-Type"] = "application/json";
        response = await fetch("/api/" + route, {method: "POST", headers, body: JSON.stringify(payload)});
    }
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "NUMB could not complete that request.");
    return result;
}

async function streamReply(payload, onEvent) {
    const response = await fetch("/api/respond-stream", {
        method: "POST",
        headers: {"X-NOTAI-Key": key, "Content-Type": "application/json"},
        body: JSON.stringify(payload)
    });
    if (!response.ok || !response.body) {
        const error = await response.json().catch(() => ({}));
        throw new Error(response.status === 404 ? "Restart NUMB from its Desktop launcher to load live replies."
            : error.error || "Could not start the reply.");
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    try {
        for (;;) {
            const {done, value} = await reader.read();
            if (done) throw new Error("The connection closed before the reply was saved.");
            buffer += decoder.decode(value, {stream: true});
            let newline;
            while ((newline = buffer.indexOf("\n")) >= 0) {
                const event = JSON.parse(buffer.slice(0, newline));
                buffer = buffer.slice(newline + 1);
                if (event.kind === "error") throw new Error(event.value);
                if (event.kind === "done") return event.value;
                onEvent(event);
            }
        }
    } finally {
        reader.cancel().catch(() => {});
    }
}

function safe(action) {
    return async (event) => {
        try {
            await action(event);
        } catch (error) {
            toast(error.message, true);
        }
    };
}

function stored(keyName, fallback) {
    try { return JSON.parse(localStorage.getItem("notai-" + keyName)) ?? fallback; }
    catch { return fallback; }
}

function remember(keyName, value) {
    try { localStorage.setItem("notai-" + keyName, JSON.stringify(value)); }
    catch { /* The interface still works with browser storage disabled. */ }
}

function setView(view) {
    if (!views.includes(view)) view = "chat";
    state.view = view;
    for (const name of views) {
        $(name + "-view").hidden = name !== view;
        const tab = document.querySelector('[data-view="' + name + '"]');
        tab.classList.toggle("selected", name === view);
        if (name === view) tab.setAttribute("aria-current", "page");
        else tab.removeAttribute("aria-current");
    }
    if (location.hash !== "#" + view) history.replaceState(null, "", "#" + view);
    if (view === "train") {
        probeHardware();
        if (state.job) requestAnimationFrame(() => drawChart(state.job.metrics));
    }
    if (view === "servers") refreshServers();
    if (view === "settings") probeHardware();
}

function applyAppearance() {
    for (const [name, value] of Object.entries(appearance)) {
        const input = $("appearance-" + name);
        if (input.type === "checkbox") input.checked = value;
        else input.value = value;
        document.documentElement.dataset[name] = value;
    }
    $("compose-hint").textContent = enterHint();
    refreshPathHints();
    if (scanPreview) showScan(scanPreview);
    if (state.job) {
        $("job-message").textContent = privateText(state.job.message || "");
        $("logs").replaceChildren(...state.job.logs.map(line => node("li", "", line)));
    }
    if (state.view === "servers") refreshServers();
    if (state.info) {
        refreshChatSettings();
        if (!state.busy) renderChat();
        if (state.view === "train") drawChart(state.job?.metrics);
    }
}

function enterHint() {
    return appearance.enter ? "Enter to send · Shift + Enter for a new line" : "Enter adds a new line · Use Send to submit";
}

function replyName(details) {
    if (!details?.model) return "NUMB";
    if (/^(?:NOTAI|NUMB) Local Assistant/.test(details.model)) return details.model.replace(/^NOTAI(?=[ -])/, 'NUMB');
    const name = details.model_display_name || state.models.find(model => model.id === details.generator_id)?.name;
    const identifier = details.model_id || details.generator_id;
    return appearance.custom && identifier && !bundledModels.includes(identifier) &&
        name && !/^(?:NOTAI|NUMB)-[\d.]+-(Tiny|Small|Oeuvre|Ode|Parable)$/.test(name)
        ? name + (details.model.match(/ \[[^\]]+\]$/)?.[0] || "") : details.model.replace(/^NOTAI(?=[ -])/, 'NUMB');
}

function activeLabel(model, effort) {
    return replyName({model: model.model + " [" + effort + "]", model_id: model.id, model_display_name: model.name});
}

function serverURL(raw, directory = false) {
    const url = new URL(raw);
    if (!["http:", "https:"].includes(url.protocol) || url.username || url.password ||
            url.search || url.hash || url.pathname !== "/" || directory && url.protocol === "http:" &&
            !["127.0.0.1", "localhost"].includes(url.hostname))
        throw new Error(directory ? "Enter an HTTPS directory URL or a local directory URL."
            : "Enter the server address without a password, query, or path.");
    return url.origin;
}

let serverRefresh = 0;
async function refreshServers() {
    const ticket = ++serverRefresh;
    const status = $("servers-status"), list = $("server-list");
    const raw = $("directory-url").value.trim();
    status.textContent = "Checking for servers…";
    try {
        const local = await api("servers");
        const addresses = new Map(local.map(server => [server.url, server]));
        let directoryError = "";
        if (raw) {
            try {
                const url = serverURL(raw, true);
                remember("directory-url", url);
                const res = await fetch(url + "/servers", {credentials: "omit", redirect: "error", signal: AbortSignal.timeout(6000)});
                if (!res.ok) throw new Error("Couldn’t read this directory.");
                const entries = await res.json();
                if (!Array.isArray(entries)) throw new Error("This URL isn’t a NUMB directory.");
                for (const server of entries.slice(0, 100)) {
                    if (server && typeof server.url === "string") addresses.set(server.url, server);
                }
            } catch (error) { directoryError = error.message; }
        } else remember("directory-url", "");
        if (ticket !== serverRefresh) return;
        list.replaceChildren();
        for (const server of addresses.values()) {
            let url;
            try { url = serverURL(server.url); }
            catch { continue; }
            const card = node("article", "block stack server-card");
            const join = node("a", "primary join-link", "Join server");
            join.href = url;
            join.target = "_blank";
            join.rel = "noopener noreferrer";
            card.append(node("h3", "", String(server.name || "NUMB server").slice(0, 70)),
                node("p", "hint", String(server.description || "").slice(0, 220)),
                node("p", "hint", [url, server.password ? "Password required" : "Open access",
                    Number(server.models || 1) + " model(s)", server.room ? "Guest room" : ""].filter(Boolean).join(" · ")), join);
            if (server.downloads) {
                const download = node("a", "outline join-link", "Download models");
                download.href = url + "/#download";
                download.target = "_blank";
                download.rel = "noopener noreferrer";
                card.append(download);
            }
            list.append(card);
        }
        status.textContent = directoryError || (list.childElementCount ? "" : "No listed servers found.");
    } catch (error) { if (ticket === serverRefresh) status.textContent = error.message; }
}

function addFieldHelp() {
    const help = {
        epochs: "How many passes the trainer makes. Steps per epoch can shorten each pass.",
        lr: "Controls how much the weights change with each update.",
        batch: "Examples per update. A larger batch can increase throughput and memory use.",
        workers: "CPU threads used for training or indexing.",
        validation: "Percentage held out when you do not supply a separate validation folder.",
        steps: "Limits updates in each epoch. Zero uses all available batches.",
        seed: "Controls the initial weights and shuffle for repeatable runs.",
        mixed_precision: "Uses bfloat16 math on supported CUDA GPUs.",
        optimizer: "Auto uses fused AdamW on CUDA when available. Choose Standard for compatibility.",
        weight_decay: "Regularizes the weights during updates.",
        clip_norm: "Caps gradient size before each optimizer update.",
        validate_every: "Runs validation at this interval and at the final epoch.",
        validation_batches: "Maximum batches used for each validation check. Zero evaluates the whole split.",
        checkpoint_every: "Controls routine saves. Best validation and final checkpoints are always saved.",
        patience: "Stop after this many validation checks without improvement.",
        index_passages: "Needed for source lookup and the Local Assistant editor’s reference passages.",
        temperature: "Higher values allow more varied replies.",
        "top-k": "Limits sampling to the highest scoring tokens.",
        "max-tokens": "Maximum output length in model tokens.",
        "chat-seed": "Reuse a seed to repeat the sampling sequence."
    };
    for (const [key, description] of Object.entries(help)) {
        const input = $("train-form").elements.namedItem(key) || $(key);
        const label = input?.closest("label");
        if (!label) continue;
        const hint = node("span", "field-help", description);
        hint.id = "help-" + key;
        input.setAttribute("aria-describedby", hint.id);
        label.classList.add("with-help");
        label.append(hint);
    }
}

function showSettings(show) {
    $("chat-settings").hidden = !show;
    document.querySelector(".chat-columns").classList.toggle("closed", !show);
    $("toggle-settings").setAttribute("aria-expanded", String(show));
    remember("show-settings", show);
}

function chosenModel() {
    return state.models.find((model) => model.id === $("model-select").value);
}

function usingAssistant() {
    return $("mode").value !== "Grounded" && $("chat-engine").value === "assistant" && state.info?.assistant?.available;
}

function refreshChatSettings() {
    if (!state.info) return;
    const effort = effortLevels[Number($("effort").value)];
    $("effort-value").value = effort;
    $("effort").setAttribute("aria-valuetext", effort);
    const model = chosenModel();
    const starter = state.models.find((item) => item.id === state.info.default_model && item.engine === "transformer");
    const engine = $("chat-engine").value;
    const generator = model?.engine === "transformer" ? model : starter;
    const neural = engine === "trained" || engine === "smart";
    const [passages, lexical, neuralDrafts] = state.info.efforts[effort];
    const mode = $("mode").value;
    const editing = engine === "smart" && mode !== "Grounded";
    const alteration = model ? stored("alteration-" + model.id, state.info.default_alteration) : state.info.default_alteration;
    $("alteration-group").hidden = !editing || model?.engine !== "transformer";
    $("alteration").value = alteration;
    $("editor-follow-prompt").checked = model ? stored("editor-follow-prompt-" + model.id, true) : true;
    $("alteration-value").value = alteration + "%";
    $("alteration").setAttribute("aria-valuetext", alteration + "% maximum word changes");
    $("context-match-group").hidden = editing ? !Number(alteration) : mode === "Generate";
    $("context-match-hint").textContent = editing
        ? "The editor uses this model’s files for relevant details and tone. If no strong match exists, Auto uses a style sample."
        : "Closest match uses only the selected model’s training files.";
    for (const shortcut of document.querySelectorAll("[data-quick-mode]")) {
        shortcut.setAttribute("aria-pressed", String(shortcut.dataset.quickMode === mode));
    }
    const assistant = usingAssistant();
    $("chat-engine-hint").textContent = assistant ? state.info.assistant.model + " · runs on this PC"
        : mode === "Grounded" ? "Quotes from the selected training library."
            : editing ? (model?.engine !== "transformer" ? "Select a NUMB neural model for draft editing."
                : Number(alteration) ? "The selected model writes the draft. Local Assistant edits it using this model’s files."
                    : "The selected model writes the draft. Editing is off.")
            : neural ? (generator ? generator.name + " generates each reply." : "Install PyTorch and train or load a neural model.")
                : "Samples word patterns learned by the selected statistical model.";
    $("effort-description").textContent = mode === "Grounded"
        ? "Checks up to " + (passages * 2) + " passages for each part of the prompt."
        : assistant
            ? (effort === "High" || effort === "Max"
                ? "Gives the local model time to reason before it answers."
                : "Quick local replies. Use High or Max to give the model more reasoning time.")
            : (editing || mode === "Generate" && neural) ? "Higher effort tries more draft replies from the selected model."
                : "Checks more training passages at higher effort and can sample up to " + (neural ? neuralDrafts : lexical) + " drafts.";
    $("mode-description").textContent = editing
        ? "The selected model drafts from the conversation. The editor uses references from that model."
        : {
        Hybrid: assistant ? "Answers naturally with relevant material from the selected corpus when available."
            : neural ? "The model reads your prompt and any relevant context, then writes a reply token by token."
            : "Matches your request to the selected statistical model’s training library.",
        Grounded: "Answers with passages from this model’s training library.",
        Guided: "Generates a draft with relevant passages as context and shows those passages alongside it.",
        Generate: assistant ? "Local Assistant generates from your message and chat."
            : "Uses the selected model’s weights, your message, and recent chat."
    }[mode];
    $("system-hint").textContent = neural || assistant
        ? "Generation receives this instruction. Corpus answers use formatting cues."
        : 'Try “one sentence,” “use bullets,” or start each answer with "Field note:".';
    $("active-tag").textContent = assistant ? "Local Assistant [" + effort + "]"
        : editing && model ? activeLabel(model, effort) + " · " + (Number(alteration) ? "Editor on" : "Editor off")
        : (mode !== "Grounded" && neural && generator) ? activeLabel(generator, effort)
            : model ? activeLabel(model, effort) : "Choose a trained model";
}

function chatSettings() {
    return {effort: effortLevels[Number($("effort").value)], mode: $("mode").value,
            chat_engine: $("chat-engine").value, context_match: $("context-match").value, system: $("system").value,
            temperature: $("temperature").value, top_k: $("top-k").value, max_tokens: $("max-tokens").value,
            seed: $("chat-seed").value, history: $("use-history").checked, alteration: Number($("alteration").value),
            editor_follow_prompt: $("editor-follow-prompt").checked, force_reply: $("force-reply").checked,
            device: compute.device, device_index: compute.device === "auto" || compute.device === "cpu" ? -1 : compute.adapter,
            threads: compute.threads, cpu_fallback: compute.fallback};
}

function saveSettings() {
    const values = {};
    for (const id of settingInputs) values[id] = $(id).type === "checkbox" ? $(id).checked : $(id).value;
    remember("chat-settings", values);
    refreshChatSettings();
}

function fillSelect(select, items, placeholder, desired) {
    select.replaceChildren();
    if (placeholder) select.append(new Option(placeholder, ""));
    for (const item of items) select.append(new Option(item.label, item.value));
    if ([...select.options].some((option) => option.value === desired)) select.value = desired;
}

function showProfiles(selected = "") {
    fillSelect($("profiles"), [
        {label: "Plain tutor", value: ":tutor"},
        {label: "Brief editor", value: ":editor"},
        {label: "Field notes", value: ":field"},
        ...state.profiles.map((profile) => ({label: profile.name, value: "saved:" + profile.name}))
    ], "Load a voice profile", selected);
    $("remove-profile").hidden = !$("profiles").value.startsWith("saved:");
}

function renderHistory() {
    const list = $("chat-list");
    list.replaceChildren();
    if (!state.chats.length) list.append(node("p", "no-chats", "Your chats will appear here."));
    for (const chat of state.chats) {
        const active = chat.id === state.active?.id;
        const item = button(chat.title, "history-item" + (active ? " current" : ""), safe(async () => {
            const generation = ++state.generation;
            const result = await api("chat?id=" + encodeURIComponent(chat.id));
            if (generation !== state.generation) return;
            state.active = result;
            remember("chat-id", result.id);
            setView("chat");
            renderChat();
        }));
        item.title = privateText(chat.title);
        if (active) item.setAttribute("aria-current", "true");
        list.append(item);
    }
}

function copyText(value) {
    return navigator.clipboard.writeText(privateText(value)).then(() => toast("Copied."));
}

function renderMessage(message) {
    const {role, text, details} = message;
    const item = node("article", "message " + role);
    const heading = node("div", "message-title");
    if (role === "assistant") {
        const mark = node("span", "mark");
        mark.setAttribute("aria-hidden", "true");
        mark.append(node("i"), node("i"), node("i"));
        heading.append(mark);
    }
    heading.append(node("span", "", role === "user" ? "You" : replyName(details)));
    item.append(heading, node("p", "", text));
    if (role !== "assistant" || !details?.method) return item;
    const meta = node("div", "message-meta");
    meta.append(node("span", "", details.method + " · " + details.seconds + " s"),
                button("Copy", "", safe(() => copyText(text))),
                button("Use seed", "", () => {
                    $("chat-seed").value = details.seed;
                    saveSettings();
                    toast("Sampling seed set to " + details.seed + ".");
                }));
    if (details.finish_reason === "length") meta.append(node("span", "", "Reply limit reached"));
    if (details.device_used) meta.append(node("span", "", details.device_used + (details.cpu_fallback ? " (GPU fallback)" : "")));
    if (details.method === "Unverified model draft") {
        meta.append(node("span", "", "This draft failed the relevance check."));
    }
    item.append(meta);
    const panel = node("details", "source-list");
    panel.open = appearance.details;
    const sources = details.sources || [];
    const references = details.context_sources || [];
    const editorSources = details.editor_sources || [];
    const label = sources.length ? sources.length + (sources.length === 1 ? " source" : " sources") + " · response details"
        : references.length || editorSources.length ? "Reference passages · response details" : "Response details";
    panel.append(node("summary", "", label));
    const runDetail = details.generator_id && details.completion_tokens != null
        ? details.completion_tokens + " tokens generated · "
        : details.assistant_model
        ? [details.assistant_model, details.completion_tokens == null ? "" : details.completion_tokens + " tokens"].filter(Boolean).join(" · ") + " · "
        : "";
    const nativeAttempts = Number.isInteger(details.native_drafts) ? details.native_drafts + " NUMB drafts tried · " : "";
    panel.append(node("p", "hint", runDetail + nativeAttempts + details.looked_at + " passages checked · " + details.drafts + " drafts sampled · seed " + details.seed));
    if (details.editor) {
        const editor = details.editor;
        panel.append(node("p", "hint", editor.status ||
            editor.model + " edited the draft · " + editor.changed + "% word changes · " + editor.limit + "% maximum"));
        if (typeof editor.original === "string" && editor.original !== text) {
            const original = node("details", "source-list");
            original.append(node("summary", "", "Original NUMB draft"), node("p", "", editor.original));
            panel.append(original);
        }
    }
    const appendSource = (source, forEditor) => {
        const article = node("article");
        article.append(node("strong", "", source.path + " · " + source.title), node("p", "", source.excerpt));
        if (forEditor || source.weak_match) article.append(node("small", "hint", forEditor
            ? (source.weak_match ? "Editor context · style sample" : "Editor context · relevant reference")
            : "Weak match · closest available"));
        panel.append(article);
    };
    for (const source of [...sources, ...references]) appendSource(source, false);
    for (const source of editorSources) appendSource(source, true);
    if (details.alternatives?.length) {
        const alternatives = node("details", "source-list");
        alternatives.append(node("summary", "", "Alternative drafts"));
        for (const draft of details.alternatives) alternatives.append(node("p", "", draft));
        panel.append(alternatives);
    }
    item.append(panel);
    return item;
}

function renderChat(pending = "") {
    const messages = state.active?.messages || [];
    $("welcome").hidden = Boolean(messages.length || pending);
    $("conversation-actions").hidden = !messages.length;
    const thread = $("thread");
    thread.replaceChildren(...messages.map(renderMessage));
    const replyDetails = messages.at(-1)?.details;
    if (!pending && replyDetails?.needs_context && !replyDetails.editor && state.info?.assistant?.available) {
        const previous = messages.at(-2);
        if (previous?.role === "user") {
            thread.lastElementChild.append(button("Try with Local Assistant", "outline retry-assistant", () => {
                if (state.busy) return;
                state.retryAssistant = true;
                try {
                    $("prompt").value = previous.text;
                    $("chat-form").requestSubmit();
                } finally {
                    state.retryAssistant = false;
                }
            }));
        }
    }
    if (pending) {
        thread.append(renderMessage({role: "user", text: pending}));
        const thinking = renderMessage({role: "assistant",
            text: usingAssistant() ? "Local Assistant is working on this PC…" : "Working on your reply…"});
        thinking.classList.add("pending");
        thread.append(thinking);
    }
    renderHistory();
    requestAnimationFrame(() => { $("timeline").scrollTop = $("timeline").scrollHeight; });
}

async function reloadChats() {
    state.chats = await api("chats");
    renderHistory();
}

function openModel(identifier) {
    $("model-select").value = identifier;
    remember("model", identifier);
    if (identifier.startsWith("starter-neural") && bundledModels.includes(identifier)) {
        $("chat-engine").value = "trained";
        $("mode").value = "Generate";
        saveSettings();
    }
    refreshChatSettings();
    setView("chat");
    $("prompt").focus();
}

function renderModels() {
    const target = $("model-library");
    target.replaceChildren();
    if (!state.models.length) target.append(node("p", "hint", "Train a model to add it here."));
    for (const model of state.models) {
        const card = node("article", "card model-card");
        card.append(node("h3", "", modelTitle(model)), node("code", "", model.model.replace(/^NOTAI(?=[ -])/, "NUMB")));
        const meta = node("div", "model-meta");
        const network = model.network || model.options?.network;
        const architecture = network?.architecture || "transformer";
        const label = state.info.architectures?.[architecture] || "Transformer";
        meta.append(node("span", "", model.engine === "transformer" ? label : "Statistical"),
                    node("span", "", formatNumber.format(model.corpus.passages) + " passages"),
                    node("span", "", (model.disk_bytes / 1048576).toFixed(2) + " MiB"));
        card.append(meta);
        const panel = node("details");
        panel.append(node("summary", "", "Run details"), node("p", "hint", "ID " + model.id),
                     node("p", "hint", model.corpus.files.length + " files · " + model.corpus.examples + " prompt examples"));
        if (model.training_recipe?.source_bytes) {
            panel.append(node("p", "hint", (model.training_recipe.source_bytes / 1048576).toFixed(2) + " MiB starter text"));
        }
        if (network) panel.append(node("p", "hint", network.layers + " layers · " + network.width + " hidden width · " +
            network.context + " context tokens · " + (network.tied ? "Tied weights" : "Separate output weights")));
        if (model.params) panel.append(node("p", "hint", formatNumber.format(model.params) + " parameters · " + model.device_used));
        if (model.transitions) panel.append(node("p", "hint", formatNumber.format(model.transitions) + " learned transitions"));
        const latest = model.metrics.at(-1);
        if (latest) panel.append(node("p", "hint", "Epoch " + latest.epoch + " · loss " + latest.train_loss +
                                      (latest.val_loss === null ? "" : " · validation " + latest.val_loss)));
        if (model.best_epoch) panel.append(node("p", "hint", "Chat uses epoch " + model.best_epoch +
                                           " · best validation loss " + model.best_val_loss));
        card.append(panel);
        const actions = node("div", "card-actions");
        actions.append(button("Open in chat", "outline", () => openModel(model.id)));
        if (model.id === state.info.default_model && model.engine === "transformer") {
            actions.append(button("Fine-tune", "text-btn", () => {
                state.resume = null;
                lockResume(false);
                $("engine").value = "transformer";
                $("preset").value = "custom";
                $("sizes").querySelector('[value="Small"]').checked = true;
                fillNetwork(state.info.starter_network);
                $("initialization").value = "starter";
                syncTraining();
                setView("train");
            }));
        } else if (model.engine === "transformer" && !model.inference_only && !bundledModels.includes(model.id)) {
            actions.append(button("Resume", "text-btn", () => prepareResume(model)));
        }
        card.append(actions);
        target.append(card);
    }
}

async function reloadModels() {
    const restored = stored("model", state.info.default_model);
    const desired = $("model-select").value ||
        (bundledModels.includes(restored) && !stored("native-starter-112", false) ? state.info.default_model : restored);
    state.models = await api("models");
    state.models = state.models.filter(model => !bundledModels.includes(model.id)
        || model.id === state.info.default_model || model.id === "starter-neural-111");
    fillSelect($("model-select"), state.models.map((model) => ({
        label: modelTitle(model) + (model.engine === "transformer" ? "" : " · Text library"), value: model.id
    })), "", desired);
    renderModels();
    refreshChatSettings();
}

function fillNetwork(network = {}) {
    const form = $("train-form").elements;
    for (const name of networkFields) {
        const field = form.namedItem(name);
        if (name === "tied") field.checked = network?.tied ?? true;
        else if (name === "architecture") field.value = network?.architecture || "transformer";
        else field.value = network?.[name] ?? (name === "dropout" ? "" : 0);
    }
}

function currentNetwork(size, overrides = true) {
    const spec = state.info?.sizes?.[size];
    if (!spec) return null;
    const form = $("train-form").elements;
    const architecture = $("architecture").value;
    const numeric = (name, value) => (overrides && Number(form.namedItem(name).value)) || value;
    return {architecture, width: numeric("width", spec.width), context: numeric("context", spec.context),
        vocab: numeric("vocab", spec.vocab),
        layers: numeric("layers", architecture === "transformer" ? spec.layers : architecture === "wavenet" ? 4 : 2),
        heads: architecture === "transformer" ? numeric("heads", spec.heads) : 0,
        kernel: architecture === "wavenet" ? numeric("kernel", 3) : 0,
        state_size: architecture === "ssm" ? numeric("state_size", 4) : 0,
        dropout: overrides && form.dropout.value !== "" ? Number(form.dropout.value) : architecture === "transformer" ? 0 : .1,
        tied: form.tied.checked};
}

function estimatedParameters(shape) {
    const {width: d, vocab, layers, architecture, tied, kernel, state_size: state, context} = shape;
    const perLayer = {transformer: 12*d*d + 13*d, gru: 6*d*d + 6*d, lstm: 8*d*d + 8*d,
        wavenet: (2*kernel+1)*d*d + 5*d, ssm: 4*d*d + 3*d*state + 7*d + 2*state};
    return vocab*d*(tied ? 1 : 2) + d*d + 3*d + 1 + layers*perLayer[architecture] +
        (architecture === "transformer" ? context*d : 0);
}

function syncTraining() {
    syncAdapters("training", $("device").value, $("training-adapter").value);
    const preset = $("preset").value;
    $("custom-folder").hidden = !["custom", "mixed"].includes(preset);
    $("preset-hint").textContent = {
        starter: "Conversation examples, everyday explanations, writing prompts, and stories.",
        workshop: "A fictional research station with reference notes and question–answer examples.",
        custom: "Scans this folder and its subfolders for readable text.",
        mixed: "Combines readable files from your folder with the included Starter Library."
    }[preset];
    const neural = $("engine").value === "transformer";
    const streamAllowed = neural && preset === "custom";
    const streaming = streamAllowed && $("streaming").checked;
    $("streaming-control").hidden = !streamAllowed;
    $("data-format-field").hidden = !neural || streaming || !["custom", "mixed"].includes(preset);
    $("stream-limits").hidden = !streaming;
    $("file-cap").hidden = $("sample-limit-hint").hidden = streaming;
    $("neural-options").hidden = $("device-field").hidden = !neural;
    $("validation-folders").hidden = !neural;
    $("validation-percent").hidden = streaming || Boolean($("validation-folder").value.trim());
    const size = $("sizes").querySelector("input:checked")?.value;
    const shape = currentNetwork(size);
    const starter = state.info?.starter_network;
    const canWarmStart = state.info?.neural_ready && size === "Small" && shape && starter &&
        networkFields.every(key => shape[key] === starter[key]);
    $("initialization").querySelector('[value="starter"]').disabled = !canWarmStart;
    if (!canWarmStart && $("initialization").value === "starter") $("initialization").value = "scratch";
    $("workers-label").querySelector("span").textContent = neural ? "CPU threads" : "CPU workers";
    const architecture = $("architecture").value;
    $("heads-field").hidden = architecture !== "transformer";
    $("kernel-field").hidden = architecture !== "wavenet";
    $("state-size-field").hidden = architecture !== "ssm";
    $("architecture-hint").textContent = {
        gru: "Two recurrent layers by default, with a compact state for generating one token at a time.",
        lstm: "Uses a separate memory cell in each recurrent layer.",
        transformer: "Uses attention across tokens in the current context.",
        wavenet: "Uses gated causal convolutions with increasing dilation to see earlier tokens.",
        ssm: "Updates a compact diagonal state based on each token. This is a plain PyTorch implementation."
    }[architecture];
    $("architecture-estimate").textContent = shape ? formatNumber.format(estimatedParameters(shape)) +
        " estimated parameters at the vocabulary cap" : "";
    $("engine-hint").textContent = neural
        ? (state.hardware?.torch ? "PyTorch " + state.hardware.torch + " · runs on this computer."
                                 : "PyTorch is required. See README.md for installation.")
        : "Learns variable-length word patterns in one pass. Uses CPU processes for parallel training.";
    if (state.info) {
        for (const [size, stats] of Object.entries(state.info.sizes)) {
            $("size-" + size).textContent = neural ? compact.format(estimatedParameters(currentNetwork(size, false))) +
                " preset params" : stats.order + " words";
        }
    }
    $("launch").firstChild.textContent = state.resume ? "Resume " + state.resume.name + " " : "Start training ";
    $("drop-resume").hidden = !state.resume;
}

function prepareResume(model) {
    state.resume = model;
    const form = $("train-form");
    $("validation-folder").value = "";
    $("streaming").checked = false;
    $("data-format").value = "text";
    $("device").value = model.options.device || "auto";
    fillNetwork(model.network || model.options.network);
    syncAdapters("training", $("device").value, model.options.device_index ?? -1);
    for (const [keyName, value] of Object.entries(model.options)) {
        const input = form.elements.namedItem(keyName);
        if (!input) continue;
        if (input.type === "checkbox") input.checked = value;
        else input.value = value;
    }
    $("scan-result").hidden = true;
    lockResume(true);
    syncTraining();
    setView("train");
}

function lockResume(lock) {
    for (const name of ["preset", "data_format", "folder", "validation_folder", "max_mib", "engine", "name", "validation", "initialization",
                         "streaming", "train_mib", "validation_mib", "index_passages"]) {
        $("train-form").elements.namedItem(name).disabled = lock;
    }
    for (const field of networkFields) $("train-form").elements.namedItem(field).disabled = lock;
    $("reset-architecture").disabled = lock;
    for (const item of $("sizes").querySelectorAll("input")) item.disabled = lock;
    $("pick-folder").disabled = lock;
    $("pick-validation").disabled = lock;
    $("inspect").disabled = lock;
    $("discord-settings").disabled = lock;
}

function trainValues() {
    const values = Object.fromEntries(new FormData($("train-form")));
    values.mixed_precision = $("train-form").elements.mixed_precision.checked;
    values.tied = $("train-form").elements.tied.checked;
    values.tf32 = $("train-form").elements.tf32.checked;
    values.index_passages = $("train-form").elements.index_passages.checked;
    values.streaming = values.engine === "transformer" && values.preset === "custom" && $("streaming").checked;
    if ($("data-format-field").hidden) values.data_format = "text";
    if (values.engine === "statistical") delete values.validation_folder;
    if (state.resume) {
        values.resume = state.resume.id;
        values.engine = state.resume.engine;
        values.size = state.resume.size;
    }
    return values;
}

function showScan(data) {
    scanPreview = data;
    const target = $("scan-result");
    target.hidden = false;
    if (data.streaming) {
        target.replaceChildren();
        for (const [label, split] of [["Training", data], ["Validation", data.validation]]) {
            if (!split) continue;
            const panel = node("details");
            panel.append(node("summary", "", label + " · " + split.files.length + " files · " +
                (split.disk_bytes / 1048576).toFixed(1) + " MiB on disk · " +
                (split.limit_mib ? "cap " + split.limit_mib + " MiB" : "full split")));
            for (const file of split.files.slice(0, 100)) panel.append(node("p", "hint", file.path));
            target.append(panel);
        }
        return;
    }
    target.replaceChildren(node("strong", "", data.files.length + " files · " + formatNumber.format(data.words) +
                                " words · " + data.passages + " passages · " + data.examples + " chat examples"));
    if (data.discord_pairs) target.append(node("p", "hint",
        formatNumber.format(data.discord_pairs) + " Discord reply pairs. Automatic validation holds out conversation blocks."));
    const filePanel = node("details");
    filePanel.append(node("summary", "", "Included files"));
    const list = node("ul");
    for (const file of data.files.slice(0, 100)) list.append(node("li", "", file.path + " · " + file.words + " words" +
        (file.sampled ? " (sampled from start)" : "")));
    if (data.files.length > 100) list.append(node("li", "", "And " + (data.files.length - 100) + " more."));
    filePanel.append(list);
    target.append(filePanel);
    if (data.validation) {
        const heldOut = node("details");
        heldOut.append(node("summary", "", "Validation · " + data.validation.passages + " held-out passages"));
        for (const file of data.validation.files.slice(0, 100))
            heldOut.append(node("p", "hint", file.path + (file.sampled ? " (sampled from start)" : "")));
        for (const entry of data.validation.skipped)
            heldOut.append(node("p", "hint", entry.path + " · " + entry.reason));
        target.append(heldOut);
    }
    if (data.preview.length) {
        const peek = node("details");
        peek.append(node("summary", "", "Preview text"));
        for (const item of data.preview) {
            peek.append(node("pre", "", (item.question ? "User: " + item.question + "\nAssistant: " : "") + item.text));
        }
        target.append(peek);
    }
    if (data.skipped_total) {
        const skipped = node("details");
        skipped.append(node("summary", "", data.skipped_total + " skipped"));
        for (const entry of data.skipped) skipped.append(node("p", "hint", entry.path + " · " + entry.reason));
        target.append(skipped);
    }
}

function drawChart(metrics = []) {
    const canvas = $("chart");
    const bounds = canvas.getBoundingClientRect();
    if (!bounds.width) return;
    $("chart-empty").hidden = Boolean(metrics.length);
    $("chart-key").hidden = !metrics.length;
    $("chart-key").lastElementChild.hidden = !metrics.some((metric) => metric.val_loss !== null);
    const last = metrics.at(-1);
    $("loss-latest").textContent = last ? "Epoch " + last.epoch + " · train " + last.train_loss +
        (last.val_loss === null ? "" : " · validation " + last.val_loss) + " · " + last.tokens_per_second + " tokens/s" : "";
    const device = window.devicePixelRatio || 1;
    canvas.width = bounds.width * device;
    canvas.height = bounds.height * device;
    const ctx = canvas.getContext("2d");
    ctx.scale(device, device);
    if (!metrics.length) return;
    const values = metrics.flatMap((metric) => [metric.train_loss, metric.val_loss]).filter((value) => value !== null);
    const low = Math.min(...values);
    const high = Math.max(...values);
    const range = Math.max(high - low, .25);
    const x = (index) => 38 + (bounds.width - 46) * (metrics.length === 1 ? .5 : index / (metrics.length - 1));
    const y = (value) => 8 + (bounds.height - 18) * ((high - value) / range);
    ctx.font = "10px Consolas, monospace";
    for (let i = 0; i < 4; i++) {
        const value = high - range * i / 3;
        const theme = getComputedStyle($("chart"));
        ctx.fillStyle = theme.color;
        ctx.fillText(value.toFixed(2), 1, y(value) + 3);
        ctx.strokeStyle = "#82907e70";
        ctx.beginPath();
        ctx.moveTo(36, y(value));
        ctx.lineTo(bounds.width - 3, y(value));
        ctx.stroke();
    }
    for (const [metric, color] of [["train_loss", "#c4f58d"], ["val_loss", "#eabb88"]]) {
        ctx.strokeStyle = ctx.fillStyle = color;
        ctx.lineWidth = 2;
        const points = metrics.map((item, index) => [x(index), item[metric]]).filter(([, value]) => value !== null);
        if (points.length === 1) {
            ctx.beginPath();
            ctx.arc(points[0][0], y(points[0][1]), 3, 0, 2 * Math.PI);
            ctx.fill();
        } else if (points.length > 1) {
            ctx.beginPath();
            ctx.moveTo(points[0][0], y(points[0][1]));
            for (const [xx, value] of points.slice(1)) ctx.lineTo(xx, y(value));
            ctx.stroke();
        }
    }
}

async function poll() {
    const previous = state.job;
    const job = await api("job");
    state.job = job;
    renderJobTiming(job);
    if (previous?.status === job.status && previous?.message === job.message &&
        previous?.done === job.done && previous?.metrics.length === job.metrics.length) return;
    const active = ["running", "stopping"].includes(job.status);
    const badge = $("job-state");
    badge.textContent = phaseNames[job.status];
    badge.className = "value-chip" + (job.status === "failed" ? " warn" : job.status === "idle" ? " neutral" : "");
    $("job-message").textContent = privateText(job.message) || "Training progress will appear here.";
    const progress = $("progress");
    progress.max = job.total || 1;
    if (active && !job.total) progress.removeAttribute("value");
    else progress.value = job.done || 0;
    $("job-count").textContent = job.total ? job.done + " / " + job.total + " steps"
        : (job.done ? job.done + " steps" : active ? "Preparing…" : phaseNames[job.status]);
    $("job-device").textContent = [job.device_used, job.batch_used ? "batch " + job.batch_used : ""].filter(Boolean).join(" · ");
    $("stop").hidden = !active;
    $("stop").disabled = job.status === "stopping";
    $("launch").disabled = active;
    $("use-trained").hidden = job.status !== "finished";
    const logs = job.logs.length ? job.logs : ["Ready."];
    $("logs").replaceChildren(...logs.map((line) => node("li", "", line)));
    $("logs").scrollTop = $("logs").scrollHeight;
    drawChart(job.metrics);
    if (!active && previous && previous.finished !== job.finished && job.finished) {
        await reloadModels();
        if (job.status === "finished") toast(job.message);
        if (job.status === "failed") toast(job.message, true);
    }
}

function renderJobTiming(job) {
    const active = ["running", "stopping"].includes(job.status);
    const done = job.total ? Math.round(100 * job.done / job.total) : null;
    $("sidebar-training").hidden = !active;
    if (active) {
        $("sidebar-training-label").textContent = done === null ? "Preparing local training…" : "Training on this PC · " + done + "%";
        const sidebar = $("sidebar-progress");
        sidebar.max = job.total || 1;
        if (job.total) sidebar.value = job.done;
        else sidebar.removeAttribute("value");
    }
    if (!job.started) {
        $("job-timing").textContent = "";
        return;
    }
    const now = job.finished || Date.now() / 1000;
    const clock = (seconds) => {
        const whole = Math.max(0, Math.round(seconds));
        return whole >= 60 ? Math.floor(whole / 60) + "m " + (whole % 60) + "s" : whole + "s";
    };
    const elapsed = clock(now - job.started) + " elapsed";
    const eta = active && job.done >= 2 && job.total > job.done && job.steps_started
        ? " · about " + clock((now - job.steps_started) * (job.total - job.done) / (job.done - 1)) + " left"
        : "";
    $("job-timing").textContent = (done === null ? "" : done + "% · ") + elapsed + eta;
}

function bind() {
    const architectureForm = $("train-form").elements;
    for (const field of networkFields) {
        architectureForm.namedItem(field).addEventListener("input", () => {
            if (field === "architecture") fillNetwork({architecture: $("architecture").value});
            syncTraining();
        });
    }
    $("reset-architecture").onclick = () => {
        fillNetwork({architecture: $("architecture").value});
        syncTraining();
    };
    $("go-compute-training").onclick = () => setView("train");
    $("device").addEventListener("change", () => syncAdapters("training", $("device").value, -1));
    for (const key of ["device", "adapter", "threads", "fallback"]) {
        const field = $(key === "fallback" ? "chat-cpu-fallback" : "chat-" + key);
        field.addEventListener("change", () => {
            if (!field.reportValidity()) return;
            compute[key] = field.type === "checkbox" ? field.checked : field.value;
            if (key === "device") compute.adapter = "-1";
            remember("compute", compute);
            renderCompute();
        });
    }
    $("pick-model-folder").onclick = safe(async () => {
        const {folder} = await api("pick", {initial: $("import-model-folder").value.trim()});
        if (folder) $("import-model-folder").value = folder;
        refreshPathHints();
    });
    $("import-model-form").onsubmit = safe(async (event) => {
        event.preventDefault();
        const submit = $("import-model-form").querySelector('[type="submit"]');
        if (submit.disabled) return;
        submit.disabled = true;
        try {
            const result = await api("import-model", {folder: $("import-model-folder").value.trim()});
            await reloadModels();
            toast("Imported model " + result.id);
        } finally { submit.disabled = false; }
    });
    $("directory-form").onsubmit = (event) => { event.preventDefault(); refreshServers(); };
    $("join-server-form").onsubmit = safe((event) => {
        event.preventDefault();
        window.open(serverURL($("join-server-url").value.trim()), "_blank", "noopener,noreferrer");
    });
    for (const name of Object.keys(defaults)) {
        const field = $("appearance-" + name);
        field.onchange = () => {
            appearance[name] = field.type === "checkbox" ? field.checked : field.value;
            remember("appearance", appearance);
            applyAppearance();
        };
    }
    $("reset-appearance").onclick = () => {
        appearance = {...defaults};
        remember("appearance", appearance);
        applyAppearance();
    };
    $("save-training-profile").onclick = () => {
        if (state.resume) return toast("Exit resume before saving a training profile.", true);
        if (!$("train-form").reportValidity()) return;
        const values = trainValues();
        remember("training-profile", Object.fromEntries(profileFields.filter(name => values[name] !== undefined)
            .map(name => [name, values[name]])));
        toast("Training settings saved.");
    };
    $("restore-training-profile").onclick = () => {
        if (state.resume || ["running", "stopping"].includes(state.job?.status))
            return toast("Exit resume or finish the run first.", true);
        const profile = stored("training-profile", null);
        if (!profile) return toast("Save a training profile first.", true);
        for (const name of profileFields) {
            if (profile[name] === undefined) continue;
            const field = $("train-form").elements.namedItem(name);
            if (name === "device_index") syncAdapters("training", $("device").value, profile[name]);
            if (field.type === "checkbox") field.checked = profile[name];
            else field.value = profile[name];
        }
        syncTraining();
        setView("train");
        toast("Training settings restored.");
    };
    for (const shortcut of document.querySelectorAll("[data-quick-mode]")) {
        shortcut.addEventListener("click", () => {
            $("mode").value = shortcut.dataset.quickMode;
            saveSettings();
            $("prompt").focus();
        });
    }
    document.querySelectorAll("[data-view]").forEach((tab) => tab.addEventListener("click", () => setView(tab.dataset.view)));
    window.addEventListener("hashchange", () => setView(location.hash.slice(1)));
    window.addEventListener("resize", () => drawChart(state.job?.metrics));
    $("new-chat").onclick = () => {
        state.generation++;
        state.active = null;
        remember("chat-id", "");
        setView("chat");
        renderChat();
        $("prompt").value = "";
        $("prompt").focus();
    };
    $("toggle-settings").onclick = () => showSettings($("chat-settings").hidden);
    $("close-settings").onclick = () => showSettings(false);
    $("model-select").onchange = () => openModel($("model-select").value);
    $("chat-engine").addEventListener("input", () => {
        if ($("chat-engine").value === "smart" && $("mode").value === "Grounded") {
            $("mode").value = "Generate";
        }
    });
    $("alteration").oninput = () => {
        const model = chosenModel();
        if (model) remember("alteration-" + model.id, Number($("alteration").value));
        refreshChatSettings();
    };
    $("editor-follow-prompt").onchange = () => {
        const model = chosenModel();
        if (model) remember("editor-follow-prompt-" + model.id, $("editor-follow-prompt").checked);
    };
    for (const id of settingInputs) $(id).addEventListener("input", saveSettings);
    $("suggestions").onclick = (event) => {
        const item = event.target.closest("[data-prompt]");
        if (item) {
            $("prompt").value = item.dataset.prompt;
            $("prompt").focus();
        }
    };
    $("prompt").addEventListener("keydown", (event) => {
        if (appearance.enter && event.key === "Enter" && !event.shiftKey && !event.isComposing) {
            event.preventDefault();
            $("chat-form").requestSubmit();
        }
    });
    $("chat-form").onsubmit = safe(async (event) => {
        event.preventDefault();
        const prompt = $("prompt").value.trim();
        for (const id of ["temperature", "top-k", "max-tokens", "chat-seed"]) {
            if (!$(id).reportValidity()) return;
        }
        if (!prompt || state.busy || !chosenModel()) return;
        const generation = state.generation;
        state.busy = $("send").disabled = true;
        $("compose-hint").textContent = "Generating a reply…";
        $("prompt").value = "";
        renderChat(prompt);
        try {
            let started = false;
            const options = chatSettings();
            if (state.retryAssistant) {
                options.chat_engine = "assistant";
                options.mode = "Generate";
            }
            const reply = await streamReply({chat_id: state.active?.id, model_id: $("model-select").value,
                                             prompt, options}, ({kind, value}) => {
                if (generation !== state.generation) return;
                const text = document.querySelector(".pending p");
                if (!text) return;
                if (kind === "status" && !started) text.textContent = privateText(value);
                if (kind === "delta") {
                    if (appearance.privacy) return;
                    if (!started) {
                        started = true;
                        text.textContent = "";
                        text.classList.add("streaming");
                    }
                    text.append(document.createTextNode(value));
                    const timeline = $("timeline");
                    if (timeline.scrollHeight - timeline.scrollTop - timeline.clientHeight < 120)
                        timeline.scrollTop = timeline.scrollHeight;
                }
            });
            if (generation === state.generation) {
                state.active = reply;
                remember("chat-id", reply.id);
                renderChat();
            }
            await reloadChats();
        } catch (error) {
            if (generation === state.generation) {
                if (!$("prompt").value) $("prompt").value = prompt;
                renderChat();
            }
            throw error;
        } finally {
            state.busy = $("send").disabled = false;
            $("compose-hint").textContent = enterHint();
        }
    });
    $("export").onclick = () => {
        if (!state.active) return;
        const markdown = "# " + state.active.title + "\n\n" + state.active.messages.map((msg) => {
            const title = msg.role === "user" ? "You" : replyName(msg.details);
            const sources = (msg.details.sources || []).map((source) => "- " + source.path + " — " + source.title);
            const references = (msg.details.context_sources || []).map((source) => "- " + source.path + " — " + source.title);
            return "## " + title + "\n\n" + msg.text + (sources.length ? "\n\nSources\n" + sources.join("\n") : "") +
                   (references.length ? "\n\nReference passages\n" + references.join("\n") : "");
        }).join("\n\n");
        const href = URL.createObjectURL(new Blob([privateText(markdown)], {type: "text/markdown;charset=utf-8"}));
        const anchor = node("a");
        anchor.href = href;
        anchor.download = "NUMB-" + state.active.id.slice(0, 8) + ".md";
        anchor.click();
        setTimeout(() => URL.revokeObjectURL(href), 1000);
    };
    $("delete-chat").onclick = safe(async () => {
        if (!state.active || !confirm("Permanently delete this NUMB conversation?")) return;
        const id = state.active.id;
        await api("delete-chat", {id});
        if (state.active?.id === id) $("new-chat").click();
        await reloadChats();
    });
    $("profiles").onchange = () => {
        const selected = $("profiles").value;
        const custom = selected.startsWith("saved:") && state.profiles.find((item) => item.name === selected.slice(6));
        const builtIn = {":tutor": "Explain in plain language and use a practical example.",
                         ":editor": "Keep answers concise. Use one sentence.",
                         ":field": 'Start each answer with "Field note:". Use bullets when listing details.'}[selected];
        if (custom || builtIn) {
            $("system").value = custom ? custom.system : builtIn;
            saveSettings();
        }
        $("remove-profile").hidden = !custom;
    };
    $("show-profile-form").onclick = () => {
        $("profile-form").hidden = !$("profile-form").hidden;
        if (!$("profile-form").hidden) $("profile-name").focus();
    };
    $("profile-form").onsubmit = safe(async (event) => {
        event.preventDefault();
        const name = $("profile-name").value.trim();
        state.profiles = await api("profile", {name, system: $("system").value});
        showProfiles("saved:" + name);
        $("profile-form").hidden = true;
        $("profile-name").value = "";
        toast("Voice profile saved.");
    });
    $("remove-profile").onclick = safe(async () => {
        const name = $("profiles").value.slice(6);
        if (!name || !confirm('Delete the voice profile "' + name + '"?')) return;
        state.profiles = await api("profile", {name});
        showProfiles();
    });
    for (const id of ["preset", "engine", "folder", "data-format"]) {
        $(id).addEventListener("change", () => {
            if (id !== "engine") $("scan-result").hidden = true;
            syncTraining();
        });
    }
    $("discord-settings").onclick = () => {
        const fields = $("train-form").elements;
        const warm = $("initialization").value === "starter" && state.info.neural_ready;
        const settings = {engine: "transformer", preset: "custom", data_format: "discord", device: "cpu",
            workers: Math.min(state.info.threads, 4), initialization: warm ? "starter" : "scratch",
            epochs: warm ? 12 : 18, lr: warm ? .0004 : .0008,
            batch: 64, validation: 5, steps: 0, seed: 42, max_mib: 8};
        for (const [name, value] of Object.entries(settings)) fields.namedItem(name).value = value;
        $("sizes").querySelector('[value="Small"]').checked = true;
        $("streaming").checked = false;
        $("scan-result").hidden = true;
        syncTraining();
        toast("Discord training settings applied. Choose the folder and scan it before starting.");
    };
    for (const [picker, field] of [["pick-folder", "folder"], ["pick-validation", "validation-folder"]]) {
        $(picker).onclick = safe(async () => {
            $(picker).disabled = true;
            try {
                const folders = $(field).value.split("\n").map(line => line.trim()).filter(Boolean);
                const result = await api("pick", {initial: folders.at(-1) || state.info.data_folder});
                if (result.folder && !folders.includes(result.folder)) {
                    $(field).value = [...folders, result.folder].join("\n");
                    $("scan-result").hidden = true;
                    syncTraining();
                }
            } finally {
                $(picker).disabled = Boolean(state.resume);
            }
        });
    }
    $("validation-folder").addEventListener("input", () => {
        $("scan-result").hidden = true;
        syncTraining();
    });
    $("streaming").addEventListener("change", () => {
        $("scan-result").hidden = true;
        syncTraining();
    });
    $("inspect").onclick = safe(async () => {
        $("inspect").disabled = true;
        $("inspect").textContent = "Scanning…";
        try { showScan(await api("inspect", trainValues())); }
        finally {
            $("inspect").disabled = Boolean(state.resume);
            $("inspect").textContent = "Scan corpus";
        }
    });
    $("train-form").onsubmit = safe(async (event) => {
        event.preventDefault();
        await api("train", trainValues());
        await poll();
    });
    $("stop").onclick = safe(async () => { await api("stop", {}); await poll(); });
    $("use-trained").onclick = () => { if (state.job?.id) openModel(state.job.id); };
    $("train-models").onclick = () => setView("models");
    $("sidebar-training").onclick = () => setView("train");
    $("sizes").addEventListener("change", syncTraining);
    $("new-model").onclick = () => setView("train");
    $("drop-resume").onclick = () => {
        state.resume = null;
        lockResume(false);
        syncTraining();
    };
}

function fillSizeInformation() {
    $("sizes").replaceChildren();
    $("size-reference").replaceChildren();
    for (const [size, stats] of Object.entries(state.info.sizes)) {
        const label = node("label");
        const radio = node("input");
        radio.name = "size";
        radio.type = "radio";
        radio.value = size;
        radio.checked = size === "Small";
        const text = node("span", "", sizeLabels[size]);
        const stat = node("small");
        stat.id = "size-" + size;
        text.append(stat);
        label.append(radio, text);
        $("sizes").append(label);
        const row = node("tr");
        for (const value of [sizeLabels[size], formatNumber.format(stats.params),
                             String(stats.context), stats.order + " previous tokens"]) row.append(node("td", "", value));
        $("size-reference").append(row);
    }
}

function syncAdapters(kind, backend, previous) {
    const adapter = $(kind + "-adapter");
    const names = state.hardware?.adapters?.[backend];
    if (!state.hardware) {
        if (previous !== "" && String(previous) !== "-1") adapter.dataset.pendingAdapter = previous;
        return;
    }
    if (adapter.dataset.pendingAdapter != null) {
        previous = adapter.dataset.pendingAdapter;
        delete adapter.dataset.pendingAdapter;
    }
    const choices = names || [];
    $(kind + "-adapter-field").hidden = !choices.length;
    adapter.replaceChildren(new Option("Automatic", "-1"), ...choices.map((name, i) => new Option(i + " · " + name, String(i))));
    adapter.value = choices[String(previous)] ? String(previous) : "-1";
}

function renderCompute() {
    $("chat-device").value = compute.device;
    $("chat-threads").value = compute.threads;
    $("chat-cpu-fallback").checked = compute.fallback;
    syncAdapters("chat", compute.device, compute.adapter);
}

function probeHardware() {
    if (!state.info || state.hardware || state.checkingHardware) return;
    state.checkingHardware = true;
    api("hardware").then((result) => {
        state.hardware = result;
        const devices = {cuda: result.cuda, directml: result.directml, xpu: result.xpu, mps: result.mps};
        for (const [device, available] of Object.entries(devices)) {
            for (const id of ["device", "chat-device"]) {
                const option = $(id).querySelector('[value="' + device + '"]');
                option.dataset.title ||= option.textContent;
                option.textContent = option.dataset.title + (available ? "" : " (unavailable here)");
            }
        }
        $("compute-summary").textContent = Object.entries(result.adapters || {})
            .flatMap(([backend, names]) => names.map((name, index) => backend.toUpperCase() + " " + index + " · " + name))
            .join(" | ") || "No GPU backend detected by this Python runtime. Try Start-NUMB-GPU.cmd or Install-NUMB-GPU.cmd.";
        renderCompute();
        $("hardware-tag").textContent = result.cuda ? "CUDA · " + result.cuda
            : result.directml ? "DirectML · " + result.directml
            : result.xpu ? "XPU · " + result.xpu
            : result.mps ? "Apple GPU · MPS" : result.threads + " CPU threads · " + (result.torch ? "PyTorch ready" : "Python engine");
        syncTraining();
    }).catch(() => {
        $("hardware-tag").textContent = "Local CPU";
        $("compute-summary").textContent = "Could not check GPU devices. Restart NUMB and try again.";
    })
        .finally(() => { state.checkingHardware = false; });
}

async function init() {
    for (const id of pathFields) {
        const input = $(id);
        const wrap = node("div", "private-path");
        input.before(wrap);
        wrap.append(input, node("span", "private-path-preview"));
        wrap.lastElementChild.setAttribute("aria-hidden", "true");
        input.addEventListener("input", refreshPathHints);
    }
    setInterval(refreshPathHints, 500);
    appearance = {...defaults, ...stored("appearance", {})};
    compute = {...computeDefaults, ...stored("compute", {})};
    renderCompute();
    $("directory-url").value = stored("directory-url", "");
    applyAppearance();
    addFieldHelp();
    bind();
    setView(location.hash.slice(1));
    showSettings(stored("show-settings", innerWidth > 850) && innerWidth > 850);
    state.info = await api("info");
    $("chat-engine").querySelector('[value="assistant"]').disabled = !state.info.assistant.available;
    $("chat-engine").querySelector('[value="smart"]').disabled = !state.info.assistant.available;
    $("hardware-tag").textContent = state.info.threads + " CPU threads";
    if (!state.info.torch_found) $("engine").value = "statistical";
    else if (state.info.neural_ready) {
        fillNetwork({architecture: state.info.starter_network.architecture});
        $("initialization").value = "starter";
    }
    if (state.view === "train" || state.view === "settings") probeHardware();
    fillSizeInformation();
    const values = stored("chat-settings", {});
    for (const id of settingInputs) {
        if (values[id] === undefined) continue;
        if ($(id).type === "checkbox") $(id).checked = values[id];
        else if (id === "chat-engine" && (values[id] === "auto" || (["assistant", "smart"].includes(values[id]) && !state.info.assistant.available))) {
            $(id).value = "trained";
        }
        else $(id).value = values[id];
    }
    if (!stored("generative-default", false)) {
        $("chat-engine").value = "trained";
        $("mode").value = "Generate";
        $("temperature").value = ".35";
        remember("generative-default", true);
        saveSettings();
    }
    if (!stored("generate-from-weights-default", false)) {
        if ($("mode").value === "Hybrid" && ["trained", "smart"].includes($("chat-engine").value)) {
            $("mode").value = "Generate";
            saveSettings();
        }
        remember("generate-from-weights-default", true);
    }
    if (state.info.default_model === "starter-neural-112" && !stored("native-starter-112", false)) {
        if (bundledModels.includes(stored("model", state.info.default_model))) {
            $("chat-engine").value = "trained";
            $("mode").value = "Generate";
            if (values.temperature === undefined || Number(values.temperature) === .35) $("temperature").value = ".25";
            saveSettings();
        }
        remember("model", bundledModels.includes(stored("model", state.info.default_model)) ?
            state.info.default_model : stored("model", state.info.default_model));
        remember("native-starter-112", true);
    }
    if (values.system === undefined) $("system").value = state.info.base_system;
    $("folder").placeholder = "One folder per line, or use Add folder";
    $("workers").value = Math.min(state.info.threads, 4);
    syncTraining();
    await Promise.all([reloadModels(), reloadChats(), poll(), api("profiles").then((profiles) => {
        state.profiles = profiles;
        showProfiles();
    })]);
    const chat = state.chats.find((item) => item.id === stored("chat-id", ""));
    if (chat && !state.generation) state.active = await api("chat?id=" + encodeURIComponent(chat.id));
    renderChat();
    const next = async () => {
        try { await poll(); }
        catch { /* A stopped local server will report an error on the next explicit action. */ }
        finally { setTimeout(next, 750); }
    };
    setTimeout(next, 750);
    setInterval(() => {
        if (state.view === "servers" && document.activeElement !== $("directory-url")) refreshServers();
    }, 10000);
}

init().catch((error) => toast(error.message, true));
