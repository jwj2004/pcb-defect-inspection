const $ = (sel) => document.querySelector(sel);

const fileInput = $("#fileInput");
const dropzone = $("#dropzone");
const dropText = $("#dropText");
const inspectBtn = $("#inspectBtn");
const scoreThresh = $("#scoreThresh");
const scoreVal = $("#scoreVal");
const msg = $("#msg");
const healthStatus = $("#healthStatus");

let selectedFile = null;

scoreThresh.addEventListener("input", () => {
  scoreVal.textContent = Number(scoreThresh.value).toFixed(2);
});

function setMsg(text, type = "") {
  msg.textContent = text || "";
  msg.className = "msg" + (type ? ` ${type}` : "");
}

function setFile(file) {
  if (!file) return;
  selectedFile = file;
  dropText.textContent = file.name;
  inspectBtn.disabled = false;
  const url = URL.createObjectURL(file);
  $("#origImg").src = url;
  $("#annImg").removeAttribute("src");
  $("#resultCard").hidden = true;
  setMsg("");
}

dropzone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => setFile(fileInput.files[0]));

["dragenter", "dragover"].forEach((ev) => {
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
});
["dragleave", "drop"].forEach((ev) => {
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  });
});
dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files[0];
  setFile(file);
});

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (data.model_ready) {
      healthStatus.textContent = `模型就绪 · ${data.device}`;
      healthStatus.className = "status ok";
    } else {
      healthStatus.textContent = `待训练权重 · ${data.device}`;
      healthStatus.className = "status warn";
    }
  } catch {
    healthStatus.textContent = "服务未连接";
    healthStatus.className = "status";
  }
}

function renderResult(data) {
  $("#resultCard").hidden = false;
  const j = $("#judgment");
  j.textContent = data.judgment;
  j.className = `judgment ${data.judgment}`;
  $("#metrics").textContent =
    `缺陷 ${data.total_defects} 个 · 总面积 ${Math.round(data.total_area_px)} px`;

  const list = $("#defectList");
  list.innerHTML = "";
  (data.defects || []).forEach((d) => {
    const li = document.createElement("li");
    li.textContent = `${d.label_cn}  score=${d.score}  area=${d.area_px}  ${d.severity}${d.is_ng ? " · NG" : ""}`;
    list.appendChild(li);
  });

  if (data.original_url) $("#origImg").src = data.original_url + "?t=" + Date.now();
  if (data.annotated_url) $("#annImg").src = data.annotated_url + "?t=" + Date.now();

  if (data.warning) setMsg(data.warning, "warn");
  else setMsg(`记录 #${data.id} 已入库`, "");
}

inspectBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  inspectBtn.disabled = true;
  setMsg("推理中…");
  const fd = new FormData();
  fd.append("file", selectedFile);
  fd.append("enable_align", $("#enableAlign").checked);
  fd.append("enable_enhance", $("#enableEnhance").checked);
  fd.append("score_thresh", scoreThresh.value);
  try {
    const res = await fetch("/api/inspect", { method: "POST", body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || res.statusText);
    }
    const data = await res.json();
    renderResult(data);
    await loadRecords();
  } catch (e) {
    setMsg(String(e.message || e), "error");
  } finally {
    inspectBtn.disabled = !selectedFile;
  }
});

async function loadRecords() {
  const judgment = $("#filterJudgment").value;
  const qs = new URLSearchParams({ limit: "50" });
  if (judgment) qs.set("judgment", judgment);
  const res = await fetch(`/api/records?${qs}`);
  const data = await res.json();
  const body = $("#recordsBody");
  body.innerHTML = "";
  (data.items || []).forEach((r) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${r.id}</td>
      <td>${r.filename}</td>
      <td><span class="tag ${r.judgment}">${r.judgment}</span></td>
      <td>${r.total_defects}</td>
      <td>${Math.round(r.total_area_px)}</td>
      <td>${(r.created_at || "").replace("T", " ").slice(0, 19)}</td>
      <td><button class="row-btn" data-id="${r.id}">查看</button></td>
    `;
    body.appendChild(tr);
  });
  body.querySelectorAll(".row-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const res = await fetch(`/api/records/${btn.dataset.id}`);
      const data = await res.json();
      renderResult(data);
    });
  });
}

$("#refreshBtn").addEventListener("click", loadRecords);
$("#filterJudgment").addEventListener("change", loadRecords);

loadHealth();
loadRecords();
