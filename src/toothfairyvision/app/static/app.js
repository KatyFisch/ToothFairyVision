// ToothFairyVision page logic.
//
// Flow: pick an image (upload or sample) -> "Analyze" sends it to the server (/api/analyze)
// -> the server answers with boxes, class names and scores -> this file draws the boxes over
// the X-ray, fills the legend and the findings list, and lets the tooth fairy pay one silver
// coin per missing tooth / retained root.
//
// The confidence slider only filters boxes the page already has, so moving it is instant.
//
// If the server has the condyle landmark model, the answer also holds the top of both
// condyles (the jaw joints); drawCondyles() marks them with a ring and a cross.

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------

// One colour per class (the coin classes get the warm "money" colours).
const CLASS_COLORS = {
  "Missing Tooth": "#f3cf55",
  "Retained Root": "#ff9f6b",
  "Dental Caries": "#ff6b8b",
  "Periapical Lesion": "#c77dff",
  "Endodontically Treated Tooth": "#5ee6c0",
  "Impacted Third Molar": "#6bb8ff",
  "Tooth Fracture": "#ff5d5d",
  "Attrition": "#a3e36b",
  "Cyst": "#ff8fd8",
  "Periapical Abnormality": "#d4a5ff",
  "Periodontal Pocket": "#7ee0ff",
};
// Shorter names for the little labels on the boxes.
const SHORT_NAMES = {
  "Missing Tooth": "Missing",
  "Retained Root": "Root",
  "Dental Caries": "Caries",
  "Periapical Lesion": "PA lesion",
  "Endodontically Treated Tooth": "Root canal",
  "Impacted Third Molar": "Impacted",
  "Tooth Fracture": "Fracture",
  "Periapical Abnormality": "PA abnorm.",
  "Periodontal Pocket": "Perio pocket",
};
const COINS_PER_STACK = 12;   // then the next stack starts
const MAX_VISIBLE_COINS = 36; // 3 stacks; the money tag keeps counting beyond this

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

const state = {
  source: null,          // {type: "sample", sample} or {type: "file", file, url}
  result: null,          // last /api/analyze answer
  threshold: 0.6,
  hiddenClasses: new Set(),
  animationId: 0,        // increases on every run, so an old fairy animation knows it should stop
  coinsShown: 0,         // coins currently on the stacks
};

const $ = (id) => document.getElementById(id);
const SVG_NS = "http://www.w3.org/2000/svg";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------------------------------------------------------------------------
// Start-up
// ---------------------------------------------------------------------------

makeStars();
loadModels();
loadSamples();
setupUpload();
setupControls();
$("wand-arm").classList.add("idle");
updateTag(0);

function makeStars() {
  const sky = $("sky");
  for (let i = 0; i < 120; i++) {
    const s = document.createElement("div");
    s.className = "star";
    s.style.left = Math.random() * 100 + "%";
    s.style.top = Math.random() * 100 + "%";
    const size = Math.random() < 0.15 ? 3 : Math.random() < 0.5 ? 2 : 1;
    s.style.width = s.style.height = size + "px";
    s.style.setProperty("--d", 2 + Math.random() * 4 + "s");
    s.style.setProperty("--delay", -Math.random() * 5 + "s");
    sky.appendChild(s);
  }
}

async function loadModels() {
  const data = await (await fetch("/api/models")).json();
  const select = $("model-select");
  for (const m of data.models) {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = m.name;
    select.appendChild(opt);
  }
  select.title = `Runs on: ${data.device}`;
}

async function loadSamples() {
  const data = await (await fetch("/api/samples")).json();
  const gallery = $("gallery");
  for (const sample of data.samples) {
    const btn = document.createElement("button");
    btn.className = "thumb";
    btn.setAttribute("role", "listitem");
    btn.title = `${sample.title}\n${sample.note}\n© ${sample.author}, ${sample.license}`;
    btn.innerHTML = `
      <img src="${sample.url}" alt="" loading="lazy">
      <span class="thumb-tag">${sample.file.startsWith("panoradent") ? "PanoraDent" : "Wikimedia"}</span>
      <div class="thumb-meta">
        <div class="thumb-title"></div>
        <div class="thumb-lic"></div>
      </div>`;
    // textContent (not innerHTML) for the text from the JSON file
    btn.querySelector(".thumb-title").textContent = sample.title;
    btn.querySelector(".thumb-lic").textContent = `${sample.author} · ${sample.license}`;
    btn.addEventListener("click", () => {
      document.querySelectorAll(".thumb").forEach((t) => t.classList.remove("active"));
      btn.classList.add("active");
      selectSource({ type: "sample", sample, url: sample.url });
    });
    gallery.appendChild(btn);
  }
}

function setupUpload() {
  const dz = $("dropzone");
  const input = $("file-input");
  input.addEventListener("change", () => input.files[0] && useFile(input.files[0]));
  dz.addEventListener("keydown", (e) => (e.key === "Enter" || e.key === " ") && input.click());
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("drag"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("drag");
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith("image/")) useFile(file);
  });
}

function useFile(file) {
  document.querySelectorAll(".thumb").forEach((t) => t.classList.remove("active"));
  if (state.source?.type === "file") URL.revokeObjectURL(state.source.url); // free the old preview
  selectSource({ type: "file", file, url: URL.createObjectURL(file) });
}

function setupControls() {
  $("analyze-btn").addEventListener("click", analyze);
  $("threshold").addEventListener("input", (e) => {
    state.threshold = parseFloat(e.target.value);
    $("thr-value").textContent = state.threshold.toFixed(2);
    refresh({ animateCoins: false });
  });
  $("show-labels").addEventListener("change", (e) => $("overlay").classList.toggle("no-labels", !e.target.checked));
  $("show-condyles").addEventListener("change", (e) => $("overlay").classList.toggle("no-condyles", !e.target.checked));
}

// ---------------------------------------------------------------------------
// Choosing an image
// ---------------------------------------------------------------------------

function selectSource(source) {
  state.source = source;
  state.result = null;
  state.animationId++; // stop a running coin animation
  resetFairy("Ready. Press <em>Analyze</em> when you wish.");

  const name = source.type === "sample" ? source.sample.title : source.file.name;
  $("selected-info").innerHTML = `<img src="${source.url}" alt=""><div><strong></strong><div class="muted small">ready to analyze</div></div>`;
  $("selected-info").querySelector("strong").textContent = name;
  $("analyze-btn").disabled = false;

  // Show the image (without boxes yet)
  const img = $("xray");
  img.src = source.url;
  img.hidden = false;
  $("viewer-empty").hidden = true;
  $("viewer").classList.add("has-image");
  $("overlay").hidden = true;
  $("overlay").innerHTML = "";
  $("controls").hidden = true;
  $("legend").innerHTML = "";
  $("findings").innerHTML = "";

  // Credit line (needed by the CC licences of the samples)
  const credit = $("credit");
  if (source.type === "sample") {
    const s = source.sample;
    credit.innerHTML = `Image: <a target="_blank" rel="noopener"></a> by <span></span>, <a target="_blank" rel="noopener"></a>`;
    const [srcLink, licLink] = credit.querySelectorAll("a");
    srcLink.href = s.source_url; srcLink.textContent = s.title;
    credit.querySelector("span").textContent = s.author;
    licLink.href = s.license_url; licLink.textContent = s.license;
  } else {
    credit.textContent = "Your image stays on this computer (it is only sent to the local server).";
  }
}

// ---------------------------------------------------------------------------
// Analyze
// ---------------------------------------------------------------------------

async function analyze() {
  if (!state.source) return;
  const btn = $("analyze-btn");
  btn.disabled = true;
  btn.classList.add("busy");
  btn.innerHTML = `<span class="btn-sparkle">✦</span> Analyzing…`;
  $("viewer").classList.add("scanning");
  $("scanline").hidden = false;
  $("overlay").hidden = true;
  state.animationId++;
  resetFairy("Reading the X-ray…");

  const form = new FormData();
  form.append("model", $("model-select").value);
  if (state.source.type === "sample") form.append("sample_id", state.source.sample.id);
  else form.append("file", state.source.file);

  try {
    const response = await fetch("/api/analyze", { method: "POST", body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || response.statusText);

    state.result = data;
    state.hiddenClasses.clear();
    state.threshold = data.default_threshold;
    $("threshold").min = data.min_score;
    $("threshold").value = data.default_threshold;
    $("thr-value").textContent = data.default_threshold.toFixed(2);
    const condyleInfo = data.condyles.length ? ` · condyles ${data.condyle_seconds}s` : "";
    $("run-info").textContent = `${data.detections.length} candidate boxes · ${data.seconds}s${condyleInfo} on ${data.device}`;
    $("condyle-switch").hidden = data.condyles.length === 0;
    $("controls").hidden = false;
    drawBoxes();
    drawCondyles();
    refresh({ animateCoins: true });
  } catch (err) {
    say(`<span class="error">Something went wrong: ${escapeHtml(err.message)}</span>`);
  } finally {
    $("viewer").classList.remove("scanning");
    $("scanline").hidden = true;
    btn.disabled = false;
    btn.classList.remove("busy");
    btn.innerHTML = `<span class="btn-sparkle">✦</span> Analyze`;
  }
}

// The detections that pass the slider (hidden legend classes are still counted).
function visibleDetections() {
  if (!state.result) return [];
  return state.result.detections.filter((d) => d.score >= state.threshold);
}
function isCoin(label) {
  return state.result.coin_classes.includes(label);
}

// ---------------------------------------------------------------------------
// Drawing the boxes
// ---------------------------------------------------------------------------

// Builds one SVG group per detection (all of them, also the low-scoring ones);
// refresh() then shows or hides them according to the slider and the legend.
function drawBoxes() {
  const { width, height, detections } = state.result;
  const svg = $("overlay");
  svg.innerHTML = "";
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("preserveAspectRatio", "none");
  svg.hidden = false;

  const fontSize = Math.max(12, width / 105); // label size in image pixels
  // Draw low scores first so the confident boxes end up on top.
  const ordered = [...detections].map((d, i) => ({ ...d, i })).reverse();

  ordered.forEach((d, n) => {
    const [x1, y1, x2, y2] = d.box;
    const color = CLASS_COLORS[d.label] || "#ffffff";
    const g = document.createElementNS(SVG_NS, "g");
    g.classList.add("det");
    if (isCoin(d.label)) g.classList.add("coin");
    g.style.setProperty("--c", color);
    g.style.setProperty("--delay", `${Math.min(n * 0.03, 1.2)}s`);
    g.dataset.index = d.i;
    g.dataset.label = d.label;

    const rect = document.createElementNS(SVG_NS, "rect");
    rect.classList.add("box");
    Object.entries({ x: x1, y: y1, width: x2 - x1, height: y2 - y1 }).forEach(([k, v]) => rect.setAttribute(k, v));
    g.appendChild(rect);

    // Little name tag above the box: "Missing 87%"
    const pill = document.createElementNS(SVG_NS, "g");
    pill.classList.add("pill");
    const text = document.createElementNS(SVG_NS, "text");
    text.textContent = `${isCoin(d.label) ? "● " : ""}${SHORT_NAMES[d.label] || d.label} ${Math.round(d.score * 100)}%`;
    text.setAttribute("font-size", fontSize);
    const pad = fontSize * 0.35;
    const pillH = fontSize * 1.35;
    const pillY = y1 - pillH - 2 < 0 ? y1 + 2 : y1 - pillH - 2; // inside the box if there is no room above
    text.setAttribute("x", x1 + pad);
    text.setAttribute("y", pillY + pillH * 0.74);
    const bg = document.createElementNS(SVG_NS, "rect");
    bg.setAttribute("x", x1);
    bg.setAttribute("y", pillY);
    bg.setAttribute("height", pillH);
    bg.setAttribute("rx", pillH / 2.5);
    pill.append(bg, text);
    g.appendChild(pill);
    svg.appendChild(g);
    // The text width is only known once it is in the page.
    bg.setAttribute("width", text.getComputedTextLength() + 2 * pad);

    g.addEventListener("mousemove", (e) => showTooltip(e, d));
    g.addEventListener("mouseleave", hideTooltip);
  });
}

// ---------------------------------------------------------------------------
// Drawing the condyles (landmarks)
// ---------------------------------------------------------------------------

// One marker per condyle top: a ring with a small cross in the middle (the exact point) and a
// tag "Condyle R 92%". Low-confidence points get a dashed ring and a "?" (see
// CONDYLE_UNSURE_BELOW in server.py): the model did not find a convincing condyle there.
// Drawn after the boxes, so they are on top.
function drawCondyles() {
  const { width, condyles, condyle_unsure_below: unsureBelow } = state.result;
  const svg = $("overlay");
  const r = width / 65;               // ring radius in image pixels (~63 px on a 4124-wide OPG)
  const fontSize = Math.max(12, width / 105);

  condyles.forEach((c) => {
    const unsure = c.confidence < unsureBelow;
    const g = document.createElementNS(SVG_NS, "g");
    g.classList.add("condyle");
    if (unsure) g.classList.add("unsure");

    const ring = document.createElementNS(SVG_NS, "circle");
    Object.entries({ cx: c.x, cy: c.y, r }).forEach(([k, v]) => ring.setAttribute(k, v));
    ring.setAttribute("stroke-width", r / 6);
    g.appendChild(ring);
    // The cross marks the predicted point itself.
    [[-1, 0, 1, 0], [0, -1, 0, 1]].forEach(([ax, ay, bx, by]) => {
      const line = document.createElementNS(SVG_NS, "line");
      const k = r * 0.45;
      Object.entries({ x1: c.x + ax * k, y1: c.y + ay * k, x2: c.x + bx * k, y2: c.y + by * k })
        .forEach(([key, v]) => line.setAttribute(key, v));
      line.setAttribute("stroke-width", r / 8);
      g.appendChild(line);
    });

    const text = document.createElementNS(SVG_NS, "text");
    text.textContent = `Condyle ${c.side}${unsure ? "?" : ""} ${Math.round(c.confidence * 100)}%`;
    text.setAttribute("font-size", fontSize);
    text.setAttribute("text-anchor", "middle");
    text.setAttribute("x", c.x);
    text.setAttribute("y", c.y + r + fontSize * 1.1); // below the ring (the condyle top is near the image top)
    text.classList.add("condyle-tag");
    g.appendChild(text);
    svg.appendChild(g);

    g.addEventListener("mousemove", (e) => showCondyleTooltip(e, c, unsure));
    g.addEventListener("mouseleave", hideTooltip);
  });
}

function showCondyleTooltip(event, c, unsure) {
  const side = c.side === "R" ? "right" : "left";
  const note = unsure
    ? "<br>⚠ unsure: the model found no clear condyle here, check by eye"
    : "";
  placeTooltip(event, `<strong style="color:#7ef9ff">Condyle top (patient's ${side})</strong><br>
    Landmark model confidence ${(c.confidence * 100).toFixed(0)}%${note}`);
}

function showTooltip(event, d) {
  placeTooltip(event, `<strong style="color:${CLASS_COLORS[d.label]}">${escapeHtml(d.label)}</strong><br>
    Confidence ${(d.score * 100).toFixed(1)}%${isCoin(d.label) ? "<br>🪙 one silver coin" : ""}`);
}

// Shows the tooltip with the given HTML next to the mouse, inside the viewer.
function placeTooltip(event, html) {
  const tip = $("tooltip");
  const rect = $("viewer").getBoundingClientRect();
  tip.innerHTML = html;
  tip.hidden = false;
  let x = event.clientX - rect.left + 14;
  const y = event.clientY - rect.top + 14;
  if (x + tip.offsetWidth > rect.width) x -= tip.offsetWidth + 28;
  tip.style.left = x + "px";
  tip.style.top = y + "px";
}
function hideTooltip() {
  $("tooltip").hidden = true;
}

// ---------------------------------------------------------------------------
// Slider / legend / findings
// ---------------------------------------------------------------------------

function refresh({ animateCoins }) {
  if (!state.result) return;
  const shown = visibleDetections();

  // Show/hide each box
  document.querySelectorAll("#overlay .det").forEach((g) => {
    const d = state.result.detections[g.dataset.index];
    const visible = d.score >= state.threshold && !state.hiddenClasses.has(d.label);
    g.style.display = visible ? "" : "none";
  });

  // Count per class
  const counts = {};
  for (const d of shown) counts[d.label] = (counts[d.label] || 0) + 1;
  for (const c of state.result.coin_classes) counts[c] ??= 0; // always list the coin classes
  const classes = Object.keys(counts).sort((a, b) =>
    (isCoin(b) - isCoin(a)) || (counts[b] - counts[a]) || a.localeCompare(b));

  // Legend chips (click = hide/show that class on the image)
  const legend = $("legend");
  legend.innerHTML = "";
  for (const label of classes) {
    const chip = document.createElement("button");
    chip.className = "chip";
    chip.style.setProperty("--c", CLASS_COLORS[label] || "#fff");
    if (counts[label] === 0) chip.classList.add("zero");
    if (state.hiddenClasses.has(label)) chip.classList.add("off");
    chip.innerHTML = `<span class="dot"></span><span></span><span class="count">${counts[label]}</span>`;
    chip.children[1].textContent = label;
    chip.title = "Click to hide/show on the image";
    chip.addEventListener("click", () => {
      if (counts[label] === 0) return;
      state.hiddenClasses.has(label) ? state.hiddenClasses.delete(label) : state.hiddenClasses.add(label);
      refresh({ animateCoins: false });
    });
    chip.addEventListener("mouseenter", () => highlight(label, true));
    chip.addEventListener("mouseleave", () => highlight(label, false));
    legend.appendChild(chip);
  }

  // Findings list next to the fairy
  const findings = $("findings");
  findings.innerHTML = classes.filter((c) => counts[c] > 0).length
    ? ""
    : `<p class="muted small">No findings above ${state.threshold.toFixed(2)} confidence.</p>`;
  for (const label of classes.filter((c) => counts[c] > 0)) {
    const row = document.createElement("div");
    row.className = "finding-row";
    row.style.setProperty("--c", CLASS_COLORS[label] || "#fff");
    row.innerHTML = `<span></span><span><span class="n">${counts[label]}</span>${isCoin(label) ? '<span class="coin-mark">🪙</span>' : ""}</span>`;
    row.children[0].textContent = label;
    row.addEventListener("mouseenter", () => highlight(label, true));
    row.addEventListener("mouseleave", () => highlight(label, false));
    findings.appendChild(row);
  }

  // Coins
  const coins = shown.filter((d) => isCoin(d.label)).length;
  if (animateCoins) runFairy(coins, counts);
  else setCoinsInstantly(coins);
}

// Hovering a legend chip or a findings row makes the other boxes fade out.
function highlight(label, on) {
  document.querySelectorAll("#overlay .det").forEach((g) => {
    g.classList.toggle("hl", on && g.dataset.label === label);
    g.classList.toggle("dim", on && g.dataset.label !== label);
  });
}

// ---------------------------------------------------------------------------
// The tooth fairy
// ---------------------------------------------------------------------------

function say(html) {
  const speech = $("speech");
  speech.innerHTML = html;
  speech.classList.remove("pop");
  void speech.offsetWidth; // restart the CSS animation
  speech.classList.add("pop");
}

function resetFairy(message) {
  clearStacks();
  updateTag(0);
  $("fairy").classList.remove("shrug");
  $("wand-arm").className.baseVal = "idle";
  say(message);
}

function clearStacks() {
  document.querySelectorAll(".stack").forEach((s) => (s.innerHTML = ""));
  state.coinsShown = 0;
}

// The tag counts silver coins (one per lost tooth), no currency.
function updateTag(coins) {
  $("tag-amount").textContent = coins;
  $("tag-detail").textContent = coins === 1 ? "silver coin" : "silver coins";
}

// Puts one coin on the stacks (no flying), returns the new slice element.
function addCoinToStack() {
  state.coinsShown++;
  if (state.coinsShown > MAX_VISIBLE_COINS) return null;
  const stack = $(`stack-${Math.ceil(state.coinsShown / COINS_PER_STACK)}`);
  const slice = document.createElement("div");
  slice.className = "coin-slice";
  slice.innerHTML = coinSliceSvg();
  stack.appendChild(slice);
  return slice;
}

function setCoinsInstantly(coins) {
  state.animationId++; // stop a running animation
  $("wand-arm").className.baseVal = "idle";
  clearStacks();
  for (let i = 0; i < coins; i++) {
    const slice = addCoinToStack();
    if (slice) slice.style.animation = "none";
  }
  updateTag(coins);
  say(finalMessage(coins));
}

function finalMessage(coins) {
  if (coins === 0) return "Every tooth is accounted for. No coins are owed tonight.";
  return `${coins} lost ${coins === 1 ? "tooth" : "teeth"}, <strong>${coins} silver ${coins === 1 ? "coin" : "coins"}</strong>. The debt is settled.`;
}

async function runFairy(coins, counts) {
  const myId = ++state.animationId;
  const stillMine = () => myId === state.animationId;
  clearStacks();
  updateTag(0);
  const arm = $("wand-arm");

  if (coins === 0) {
    $("fairy").classList.add("shrug");
    say(finalMessage(0));
    return;
  }

  const missing = counts["Missing Tooth"] || 0;
  const roots = counts["Retained Root"] || 0;
  say(`<strong>${missing}</strong> missing ${missing === 1 ? "tooth" : "teeth"}` +
      (roots ? ` and <strong>${roots}</strong> retained ${roots === 1 ? "root" : "roots"}` : "") + "…");
  await sleep(250);

  // Faster when there are many coins, so it never takes forever.
  const gap = Math.max(40, 140 - coins * 5);
  for (let i = 0; i < coins; i++) {
    if (!stillMine()) return;
    // 1. swing the wand (restart the CSS animation)
    arm.className.baseVal = "";
    void arm.getBoundingClientRect();
    arm.className.baseVal = "swing";
    await sleep(80); // the moment the wand points forward
    if (!stillMine()) return;
    // 2. sparkles + a coin flies from the wand tip to the stack
    const isLast = i === coins - 1;
    const flight = flyCoin();
    if (isLast) await flight; else flight.then(() => {});
    await sleep(gap);
  }
  if (!stillMine()) return;
  await sleep(150);
  arm.className.baseVal = "idle";
  say(finalMessage(coins));
}

// Animates one coin from the wand star to the top of the current stack.
async function flyCoin() {
  const stage = $("stage");
  const stageBox = stage.getBoundingClientRect();
  const star = $("wand-star").getBoundingClientRect();
  const from = { x: star.left + star.width / 2 - stageBox.left, y: star.top + star.height / 2 - stageBox.top };

  sparkleBurst(from);

  // Where will the next coin land? (top of the stack it goes on)
  const next = state.coinsShown + 1;
  const stackIndex = Math.min(3, Math.ceil(next / COINS_PER_STACK));
  const stackBox = $(`stack-${stackIndex}`).getBoundingClientRect();
  const inStack = Math.min(COINS_PER_STACK, next - (stackIndex - 1) * COINS_PER_STACK);
  const to = {
    x: stackBox.left + stackBox.width / 2 - stageBox.left,
    y: stackBox.bottom - stageBox.top - 10 - (inStack - 1) * 8,
  };

  const coin = document.createElement("div");
  coin.className = "flying-coin";
  coin.innerHTML = coinFaceSvg();
  stage.appendChild(coin);
  const half = 17; // half of the coin size, so it is centred on the point
  const midX = (from.x + to.x) / 2;
  const midY = Math.min(from.y, to.y) - 40; // arc upwards
  const anim = coin.animate(
    [
      { transform: `translate(${from.x - half}px, ${from.y - half}px) scale(.2) rotateY(0deg)`, opacity: 0 },
      { transform: `translate(${from.x - half}px, ${from.y - half}px) scale(1.15) rotateY(180deg)`, opacity: 1, offset: 0.2 },
      { transform: `translate(${midX - half}px, ${midY - half}px) scale(1) rotateY(540deg)`, offset: 0.6 },
      { transform: `translate(${to.x - half}px, ${to.y - half}px) scale(.85) rotateY(720deg)`, opacity: 1 },
    ],
    { duration: 360, easing: "cubic-bezier(.45,.05,.55,.95)" }
  );
  await anim.finished;
  coin.remove();
  addCoinToStack();
  updateTag(state.coinsShown);
  const tag = $("tag");
  tag.classList.remove("bump");
  void tag.offsetWidth;
  tag.classList.add("bump");
}

function sparkleBurst(at) {
  const stage = $("stage");
  for (let k = 0; k < 7; k++) {
    const s = document.createElement("span");
    s.className = "sparkle";
    s.textContent = k % 2 ? "✦" : "✧";
    stage.appendChild(s);
    const angle = (Math.PI * 2 * k) / 7 + Math.random() * 0.5;
    const dist = 22 + Math.random() * 26;
    s.animate(
      [
        { transform: `translate(${at.x - 7}px, ${at.y - 9}px) scale(.4)`, opacity: 1 },
        { transform: `translate(${at.x - 7 + Math.cos(angle) * dist}px, ${at.y - 9 + Math.sin(angle) * dist}px) scale(1.1) rotate(90deg)`, opacity: 0 },
      ],
      { duration: 650 + Math.random() * 300, easing: "ease-out" }
    ).finished.then(() => s.remove());
  }
}

// A silver coin seen from the front, with a tooth on it.
function coinFaceSvg() {
  return `<svg viewBox="0 0 40 40" width="34" height="34">
    <defs><radialGradient id="cf" cx="35%" cy="30%" r="75%">
      <stop offset="0" stop-color="#ffffff"/><stop offset=".5" stop-color="#d5dbe6"/><stop offset="1" stop-color="#8a93a8"/></radialGradient></defs>
    <circle cx="20" cy="20" r="18.5" fill="url(#cf)" stroke="#7c8599" stroke-width="1.2"/>
    <circle cx="20" cy="20" r="14.5" fill="none" stroke="#9aa3b6" stroke-width="1" stroke-dasharray="1.5 1.8"/>
    <path d="M13 15c0-4 4-5 7-3.6 3-1.4 7-.4 7 3.6 0 3-1 5-1.6 8-.4 2.5-.8 5-2 5-1.6 0-1.4-5-3.4-5s-1.8 5-3.4 5c-1.2 0-1.6-2.5-2-5-.6-3-1.6-5-1.6-8z"
      fill="#f4f6fa" stroke="#7c8599" stroke-width="1"/>
  </svg>`;
}

// A silver coin seen from the side (one slice of the stack).
function coinSliceSvg() {
  return `<svg viewBox="0 0 54 20" width="54" height="20">
    <defs><linearGradient id="ce" x1="0" x2="1">
      <stop offset="0" stop-color="#8a93a8"/><stop offset=".35" stop-color="#eef1f6"/><stop offset=".7" stop-color="#b4bccb"/><stop offset="1" stop-color="#737c90"/></linearGradient>
      <radialGradient id="ct" cx="40%" cy="40%" r="70%"><stop offset="0" stop-color="#ffffff"/><stop offset="1" stop-color="#c3cad8"/></radialGradient></defs>
    <path d="M2 7v6a25 6 0 0 0 50 0V7z" fill="url(#ce)"/>
    <path d="M2 10.5a25 6 0 0 0 50 0" fill="none" stroke="#6f788c" stroke-width=".6" stroke-dasharray="1.2 1.4" opacity=".7"/>
    <ellipse cx="27" cy="7" rx="25" ry="6" fill="url(#ct)" stroke="#8a93a8" stroke-width=".8"/>
    <ellipse cx="27" cy="7" rx="18" ry="4" fill="none" stroke="#a9b1c2" stroke-width=".6"/>
  </svg>`;
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}
