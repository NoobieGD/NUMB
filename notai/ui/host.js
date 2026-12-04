"use strict";

const byId = id => document.getElementById(id);
const key = document.querySelector('meta[name="notai-share"]').content;
const status = byId("host-status");
const models = byId("guest-select");
const chats = new Map();
let info, token, roomTimer, roomUpdate = 0, lastRoom = "";

async function post(path, body) {
    const response = await fetch(path, {method: "POST", cache: "no-store",
        headers: {"X-NOTAI-Share": key, "Content-Type": "application/json", "Authorization": "Bearer " + token},
        body: JSON.stringify(body)});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    return data;
}

function action(handler) {
    return async event => {
        event?.preventDefault();
        try {
            status.textContent = "";
            await handler();
        } catch (error) { status.textContent = error.message; }
    };
}

function display(log, entries) {
    const nodes = entries.map(({guest, text}) => {
        const row = document.createElement("article");
        const label = document.createElement("strong");
        const content = document.createElement("p");
        label.textContent = guest;
        content.textContent = text;
        row.append(label, content);
        return row;
    });
    log.replaceChildren(...nodes);
    log.scrollTop = log.scrollHeight;
}

function showChat() {
    display(byId("guest-log"), (chats.get(models.value) || []).map(({role, text}) => ({
        guest: role === "user" ? "You" : models.selectedOptions[0].textContent, text
    })));
}

byId("join").onsubmit = action(async () => {
    const wantsDownload = document.activeElement === byId("join-download") || location.hash === "#download";
    const joined = await post("/join", {password: byId("password").value});
    token = joined.token;
    models.replaceChildren(...joined.models.map(model => new Option(model.name, model.id)));
    byId("guest-alias").textContent = "You’re " + joined.guest;
    byId("password").value = "";
    byId("join").hidden = true;
    byId("guest-workspace").hidden = false;
    byId("room-tab").hidden = !info.room;
    byId("downloads-tab").hidden = !info.downloads;
    populateDownloads(joined);
    showChat();
    byId("guest-prompt").focus();
    if (wantsDownload && info.downloads) byId("download-dialog").showModal();
});

function populateDownloads(joined) {
    const list = byId("download-list");
    const choices = joined.models.filter(model => model.bytes != null);
    if (joined.archive_bytes) choices.push({id: "all", name: "All models (ZIP)", bytes: joined.archive_bytes});
    list.replaceChildren(...choices.map(model => {
        const download = document.createElement("button");
        download.type = "button";
        download.className = "outline";
        download.textContent = model.name + " · " + (model.bytes / (1024 * 1024)).toFixed(2) + " MiB";
        download.onclick = async () => {
            const result = byId("download-status");
            try {
                const {url} = await post("/download-ticket", {model: model.id});
                const link = document.createElement("a");
                link.href = url;
                link.download = "";
                document.body.append(link);
                link.click();
                link.remove();
                result.textContent = "Download requested.";
            } catch (error) { result.textContent = error.message; }
        };
        return download;
    }));
}

byId("downloads-tab").onclick = () => byId("download-dialog").showModal();
byId("close-download").onclick = () => byId("download-dialog").close();

models.onchange = showChat;
byId("clear-guest-chat").onclick = () => { chats.delete(models.value); showChat(); };
byId("leave").onclick = () => location.reload();
byId("guest-form").onsubmit = action(async () => {
    const input = byId("guest-prompt");
    const send = byId("guest-form").querySelector("button");
    const prompt = input.value.trim();
    if (!prompt || send.disabled) return;
    send.disabled = byId("clear-guest-chat").disabled = true;
    status.textContent = "The model is generating…";
    const model = models.value;
    const history = chats.get(model) || [];
    try {
        const reply = await post("/reply", {model, prompt, force_reply: byId("guest-force-reply").checked,
            history: history.slice(-6).map(({role, text}) => ({role, text: text.slice(0, 1200)}))});
        chats.set(model, [...history, {role: "user", text: prompt}, {role: "assistant", text: reply.text}]);
        if (input.value.trim() === prompt) input.value = "";
        showChat();
        status.textContent = "";
    } finally { send.disabled = byId("clear-guest-chat").disabled = false; }
});

async function refreshRoom(text = "") {
    const version = ++roomUpdate;
    const {messages} = await post("/room", {text});
    const digest = JSON.stringify(messages);
    if (version === roomUpdate && digest !== lastRoom) {
        lastRoom = digest;
        display(byId("room-log"), messages);
    }
}

function roomView(show) {
    byId("guest-model").hidden = show;
    byId("guest-room").hidden = !show;
    byId("room-tab").classList.toggle("selected", show);
    byId("model-tab").classList.toggle("selected", !show);
    clearInterval(roomTimer);
    if (show) {
        const refresh = action(() => refreshRoom());
        refresh();
        roomTimer = setInterval(refresh, 3000);
    }
}

byId("model-tab").onclick = () => roomView(false);
byId("room-tab").onclick = () => roomView(true);
byId("room-form").onsubmit = action(async () => {
    const input = byId("room-text");
    const send = byId("room-form").querySelector("button");
    const text = input.value.trim();
    if (!text || send.disabled) return;
    send.disabled = true;
    try {
        await refreshRoom(text);
        if (input.value.trim() === text) input.value = "";
    } finally { send.disabled = false; }
});

fetch("/info").then(response => response.json()).then(data => {
    info = data;
    byId("host-name").textContent = info.name;
    byId("host-description").textContent = info.description;
    byId("host-logging").hidden = !info.logs_content;
    byId("password-field").hidden = !info.password;
    byId("password").required = info.password;
    byId("join").querySelector("button").disabled = false;
    byId("join-download").hidden = !info.downloads;
    if (location.hash === "#download" && info.downloads && !info.password)
        byId("join").requestSubmit(byId("join-download"));
}).catch(() => { status.textContent = "This server is unavailable."; });
