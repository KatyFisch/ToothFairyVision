/*
 * Condyle labeller: the page logic.
 *
 * The big picture
 * ---------------
 * - On start the page asks the server for the queue and the labels so far (/api/state).
 * - One X-ray is shown at a time on a <canvas>. "view" says how the image is placed on
 *   the canvas (zoom factor + offset), so a click on the screen can be turned back into
 *   pixel coordinates of the ORIGINAL image. Only original-image coordinates are stored.
 * - The points you click go into "draft" (the label being edited). "Save & next" sends
 *   the draft to the server (PUT /api/labels/<image>), which checks it and writes the file.
 *
 * Nothing is saved until you press Save & next (or Enter).
 */

"use strict";

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------

// Colours per landmark (same as --right / --left in labeler.css).
const COLORS = { condyle_right: "#ff7a59", condyle_left: "#7ad97a" };

// Where each condyle usually is, as fractions of the image width/height
// [x0, y0, x1, y1]. Used to zoom straight to the right area. The condyles sit in
// the upper corners of the jaw; these boxes are generous so the knob is always inside.
const ZOOM_REGIONS = {
  condyle_right: [0.0, 0.15, 0.32, 0.75],  // image left
  condyle_left: [0.68, 0.15, 1.0, 0.75],   // image right
};

// A mouse press that moves less than this (screen pixels) counts as a click, more as a drag.
const DRAG_THRESHOLD = 4;

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

const state = {
  landmarks: [],     // [{id, title}, ...] from the server
  queue: [],         // [{image, split}, ...] in labelling order
  labels: {},        // saved labels: {"OPG_0012.jpg": {...}, ...}
  repeat: false,     // true in round 2
  index: 0,          // position in the queue
  image: null,       // the loaded HTMLImageElement
  draft: null,       // the label being edited (same shape as a saved label)
  dirty: false,      // true if the draft has changes that are not saved
  selected: null,    // id of the landmark that the next click sets
  startTime: 0,      // when this image was opened (to measure labelling time)
  view: { scale: 1, x: 0, y: 0 },  // screen = image * scale + (x, y)
  filters: { brightness: 100, contrast: 100, invert: false },
};

const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const ctx = canvas.getContext("2d");

// ---------------------------------------------------------------------------
// Talking to the server
// ---------------------------------------------------------------------------

async function api(method, url, body) {
  const response = await fetch(url, {
    method,
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `${response.status} ${response.statusText}`);
  return data;
}

// ---------------------------------------------------------------------------
// Drafts: the label you are editing
// ---------------------------------------------------------------------------

/**
 * The draft for an image: a copy of its saved label, or empty points if it has none.
 * In round 2 the server only sends round-2 labels, so round-1 points never show up here.
 */
function makeDraft(imageName) {
  const saved = state.labels[imageName];
  const draft = { unusable: false };
  for (const lm of state.landmarks) draft[lm.id] = null;  // null = not set yet
  if (saved) {
    draft.unusable = !!saved.unusable;
    for (const lm of state.landmarks) draft[lm.id] = { ...saved[lm.id] };
  }
  return draft;
}

/** Complete = every point is either clicked or marked "not visible" (or the image is unusable). */
function draftComplete(draft) {
  return draft.unusable || state.landmarks.every((lm) => draft[lm.id] !== null);
}

function firstMissingLandmark(draft) {
  const missing = state.landmarks.find((lm) => draft[lm.id] === null);
  return missing ? missing.id : null;
}

// ---------------------------------------------------------------------------
// Coordinates: screen <-> original image
// ---------------------------------------------------------------------------

function screenToImage(sx, sy) {
  return { x: (sx - state.view.x) / state.view.scale, y: (sy - state.view.y) / state.view.scale };
}

/** Zoom so that the image rectangle [x0, y0, x1, y1] (in image pixels) fills the canvas. */
function fitRect(x0, y0, x1, y1) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const scale = Math.min(w / (x1 - x0), h / (y1 - y0));
  state.view.scale = scale;
  // centre the rectangle on the canvas
  state.view.x = w / 2 - ((x0 + x1) / 2) * scale;
  state.view.y = h / 2 - ((y0 + y1) / 2) * scale;
  draw();
}

function zoomAll() {
  if (state.image) fitRect(0, 0, state.image.naturalWidth, state.image.naturalHeight);
}

function zoomToLandmark(id) {
  if (!state.image) return;
  const [fx0, fy0, fx1, fy1] = ZOOM_REGIONS[id];
  const W = state.image.naturalWidth, H = state.image.naturalHeight;
  fitRect(fx0 * W, fy0 * H, fx1 * W, fy1 * H);
}

/** Zoom by "factor" around the screen point (sx, sy), so that point stays under the mouse. */
function zoomAt(sx, sy, factor) {
  const before = screenToImage(sx, sy);
  state.view.scale = Math.min(Math.max(state.view.scale * factor, 0.05), 20);
  state.view.x = sx - before.x * state.view.scale;
  state.view.y = sy - before.y * state.view.scale;
  draw();
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

/** Keep the canvas's pixel size equal to its size on screen (sharp on high-DPI screens). */
function resizeCanvas() {
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(canvas.clientWidth * ratio);
  canvas.height = Math.round(canvas.clientHeight * ratio);
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);  // from here on we draw in CSS pixels
}

function draw() {
  // Safety net: if the canvas's pixel size no longer matches its size on screen (the
  // layout changed), fix it first. Otherwise the drawing would be stretched and the
  // points would no longer sit under the mouse.
  const ratio = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(canvas.clientWidth * ratio) ||
      canvas.height !== Math.round(canvas.clientHeight * ratio)) resizeCanvas();

  const w = canvas.clientWidth, h = canvas.clientHeight;
  ctx.clearRect(0, 0, w, h);
  if (!state.image) return;

  // 1. The X-ray, with brightness / contrast / invert applied by the browser.
  const f = state.filters;
  ctx.filter = `brightness(${f.brightness}%) contrast(${f.contrast}%) invert(${f.invert ? 1 : 0})`;
  ctx.imageSmoothingEnabled = state.view.scale < 2;  // when zoomed far in, show real pixels
  const v = state.view;
  ctx.drawImage(state.image, v.x, v.y, state.image.naturalWidth * v.scale, state.image.naturalHeight * v.scale);
  ctx.filter = "none";

  // 2. The points. They keep the same size on screen at any zoom.
  if (!state.draft) return;
  for (const lm of state.landmarks) {
    const p = state.draft[lm.id];
    if (!p || !p.visible) continue;
    const sx = p.x * v.scale + v.x, sy = p.y * v.scale + v.y;
    drawMarker(sx, sy, COLORS[lm.id], lm.id === state.selected, lm.id === "condyle_right" ? "R" : "L");
  }

  // 3. An unusable image gets a red frame so it is obvious.
  if (state.draft.unusable) {
    ctx.strokeStyle = "#e05555";
    ctx.lineWidth = 6;
    ctx.strokeRect(3, 3, w - 6, h - 6);
  }
}

/** A crosshair with a gap in the middle, so the exact pixel you clicked stays visible. */
function drawMarker(x, y, color, selected, text) {
  const r = selected ? 14 : 11;
  ctx.lineWidth = 2;
  for (const [stroke, width] of [["rgba(0,0,0,0.8)", 4], [color, 2]]) {  // dark outline, then colour
    ctx.strokeStyle = stroke;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, 2 * Math.PI);
    ctx.moveTo(x - r - 6, y); ctx.lineTo(x - 4, y);
    ctx.moveTo(x + 4, y); ctx.lineTo(x + r + 6, y);
    ctx.moveTo(x, y - r - 6); ctx.lineTo(x, y - 4);
    ctx.moveTo(x, y + 4); ctx.lineTo(x, y + r + 6);
    ctx.stroke();
  }
  ctx.font = "bold 14px system-ui, sans-serif";
  ctx.lineWidth = 3;
  ctx.strokeStyle = "rgba(0,0,0,0.8)";
  ctx.strokeText(text, x + r + 4, y - r - 2);
  ctx.fillStyle = color;
  ctx.fillText(text, x + r + 4, y - r - 2);
}

// ---------------------------------------------------------------------------
// Sidebar and top bar
// ---------------------------------------------------------------------------

function renderSidebar() {
  const list = $("landmark-list");
  list.innerHTML = "";
  state.landmarks.forEach((lm, i) => {
    const p = state.draft ? state.draft[lm.id] : null;
    const li = document.createElement("li");
    if (lm.id === state.selected) li.classList.add("selected");
    let text = "not set", cls = "";
    if (p && p.visible) { text = `${Math.round(p.x)}, ${Math.round(p.y)}`; cls = "placed"; }
    else if (p && !p.visible) { text = "not visible"; cls = "placed"; }
    li.innerHTML = `<span class="dot" style="background:${COLORS[lm.id]}"></span>
      <kbd>${i + 1}</kbd> ${lm.title} <span class="state ${cls}">${text}</span>`;
    li.addEventListener("click", () => selectLandmark(lm.id, true));
    list.appendChild(li);
  });
  $("chk-unusable").checked = !!(state.draft && state.draft.unusable);
}

function renderTopbar() {
  const item = state.queue[state.index];
  const saved = state.labels[item.image];
  $("image-name").textContent = `${state.index + 1} / ${state.queue.length} · ${item.image}`;
  $("image-split").textContent = item.split;
  const status = $("image-status");
  status.className = "status-badge" + (saved ? (saved.unusable ? " unusable" : " done") : "");
  status.textContent = saved ? (saved.unusable ? "unusable" : "labelled") : "new";

  const done = state.queue.filter((q) => state.labels[q.image]).length;
  $("progress-fill").style.width = `${(100 * done) / state.queue.length}%`;
  // Per split, because the splits are what matter for training (e.g. "train 37/200").
  const perSplit = {};
  for (const q of state.queue) {
    perSplit[q.split] = perSplit[q.split] || [0, 0];
    perSplit[q.split][1] += 1;
    if (state.labels[q.image]) perSplit[q.split][0] += 1;
  }
  const splitText = Object.entries(perSplit).map(([s, [d, t]]) => `${s} ${d}/${t}`).join(" · ");
  $("progress-text").textContent = `${done} / ${state.queue.length} labelled (${splitText})`;
  $("jump").value = state.index + 1;
}

/** A short yellow message on top of the image, e.g. for a point on the "wrong" side. */
let warningTimer = null;
function showWarning(text, ms = 4000) {
  const box = $("warning");
  box.textContent = text;
  box.hidden = false;
  clearTimeout(warningTimer);
  warningTimer = setTimeout(() => { box.hidden = true; }, ms);
}

// ---------------------------------------------------------------------------
// Actions
// ---------------------------------------------------------------------------

function selectLandmark(id, zoom) {
  state.selected = id;
  if (zoom && id && $("chk-autozoom").checked) zoomToLandmark(id);
  renderSidebar();
  draw();
}

/** After a point is set: go to the next point that is still missing (and zoom there). */
function advanceToNextMissing() {
  const next = firstMissingLandmark(state.draft);
  if (next) selectLandmark(next, true);
  else { renderSidebar(); draw(); }
}

function setPoint(imageX, imageY) {
  if (!state.selected || !state.image) return;
  const W = state.image.naturalWidth, H = state.image.naturalHeight;
  if (imageX < 0 || imageY < 0 || imageX > W || imageY > H) return;  // click next to the image

  // Sanity check: the patient's right condyle is on the image LEFT, and vice versa.
  if (state.selected === "condyle_right" && imageX > W / 2) showWarning("Right condyle is on the image LEFT. Sure?");
  if (state.selected === "condyle_left" && imageX < W / 2) showWarning("Left condyle is on the image RIGHT. Sure?");

  state.draft[state.selected] = { x: imageX, y: imageY, visible: true };
  state.dirty = true;
  advanceToNextMissing();
}

function markNotVisible() {
  if (!state.selected) return;
  state.draft[state.selected] = { x: null, y: null, visible: false };
  state.dirty = true;
  advanceToNextMissing();
}

function clearPoint() {
  if (!state.selected) return;
  state.draft[state.selected] = null;
  state.dirty = true;
  renderSidebar();
  draw();
}

function toggleUnusable() {
  state.draft.unusable = !state.draft.unusable;
  state.dirty = true;
  renderSidebar();
  draw();
}

async function saveAndNext() {
  const item = state.queue[state.index];
  if (!draftComplete(state.draft)) {
    showWarning("Set every point, or mark it Not visible (N), before saving.");
    return;
  }
  // Points not set on an unusable image are stored as "not visible".
  const body = { unusable: state.draft.unusable, seconds: (performance.now() - state.startTime) / 1000 };
  for (const lm of state.landmarks) body[lm.id] = state.draft[lm.id] || { x: null, y: null, visible: false };
  try {
    const result = await api("PUT", `/api/labels/${encodeURIComponent(item.image)}`, body);
    state.labels[item.image] = result.saved;
    state.dirty = false;
    goTo(state.index + 1);
  } catch (error) {
    showWarning(`Not saved: ${error.message}`, 8000);
  }
}

/** Open queue position i. Asks first if the current image has unsaved changes. */
async function goTo(i) {
  if (i < 0 || i >= state.queue.length) {
    if (i >= state.queue.length) showWarning("That was the last image of the queue. 🎉");
    return;
  }
  if (state.dirty && !confirm("This image has unsaved changes. Leave without saving?")) return;
  state.index = i;
  state.dirty = false;
  await loadImage();
}

function firstUnlabeledIndex() {
  const i = state.queue.findIndex((q) => !state.labels[q.image]);
  return i === -1 ? state.queue.length - 1 : i;
}

async function loadImage() {
  const item = state.queue[state.index];
  state.draft = makeDraft(item.image);
  renderTopbar();
  renderSidebar();
  $("loading").hidden = false;

  const image = new Image();
  image.src = `/api/image/${encodeURIComponent(item.image)}`;
  try {
    await image.decode();  // waits until the image is loaded and ready to draw
  } catch {
    $("loading").textContent = `Could not load ${item.image}`;
    return;
  }
  // The user may have clicked on to another image while this one was loading.
  if (state.queue[state.index].image !== item.image) return;
  $("loading").hidden = true;
  state.image = image;
  state.startTime = performance.now();

  // Start with the first missing point (zoomed in), or show the whole image if all are set.
  const missing = firstMissingLandmark(state.draft);
  if (missing && $("chk-autozoom").checked) selectLandmark(missing, true);
  else { zoomAll(); selectLandmark(missing || state.landmarks[0].id, false); }
}

// ---------------------------------------------------------------------------
// Mouse: click = set point, drag = pan, wheel = zoom
// ---------------------------------------------------------------------------

let press = null;  // {x, y, viewX, viewY, moved} while a mouse button is held

canvas.addEventListener("mousedown", (e) => {
  press = { x: e.offsetX, y: e.offsetY, viewX: state.view.x, viewY: state.view.y, moved: false };
});

window.addEventListener("mousemove", (e) => {
  if (!press) return;
  const rect = canvas.getBoundingClientRect();
  const dx = e.clientX - rect.left - press.x, dy = e.clientY - rect.top - press.y;
  if (!press.moved && Math.hypot(dx, dy) > DRAG_THRESHOLD) {
    press.moved = true;
    canvas.classList.add("dragging");
  }
  if (press.moved) {
    state.view.x = press.viewX + dx;
    state.view.y = press.viewY + dy;
    draw();
  }
});

window.addEventListener("mouseup", (e) => {
  if (!press) return;
  const wasClick = !press.moved && e.target === canvas && e.button === 0;
  canvas.classList.remove("dragging");
  if (wasClick) {
    const p = screenToImage(e.offsetX, e.offsetY);
    setPoint(p.x, p.y);
  }
  press = null;
});

canvas.addEventListener("wheel", (e) => {
  e.preventDefault();  // otherwise the page would scroll
  zoomAt(e.offsetX, e.offsetY, e.deltaY < 0 ? 1.2 : 1 / 1.2);
}, { passive: false });

// ---------------------------------------------------------------------------
// Keyboard shortcuts
// ---------------------------------------------------------------------------

window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" && e.target.type !== "checkbox" && e.target.type !== "range") return;
  const key = e.key.toLowerCase();
  const n = parseInt(e.key, 10);
  if (n >= 1 && n <= state.landmarks.length) selectLandmark(state.landmarks[n - 1].id, true);
  else if (key === "enter") saveAndNext();
  else if (key === "arrowright") goTo(state.index + 1);
  else if (key === "arrowleft") goTo(state.index - 1);
  else if (key === "n") markNotVisible();
  else if (key === "delete" || key === "backspace") clearPoint();
  else if (key === "x") toggleUnusable();
  else if (key === "q") zoomToLandmark("condyle_right");
  else if (key === "e") zoomToLandmark("condyle_left");
  else if (key === "w") zoomAll();
  else if (key === "u") goTo(firstUnlabeledIndex());
  else if (key === "i") { $("chk-invert").checked = !$("chk-invert").checked; setFilters(); }
  else return;
  e.preventDefault();
});

// ---------------------------------------------------------------------------
// Buttons and sliders
// ---------------------------------------------------------------------------

function setFilters() {
  state.filters.brightness = +$("brightness").value;
  state.filters.contrast = +$("contrast").value;
  state.filters.invert = $("chk-invert").checked;
  draw();
}

$("btn-prev").onclick = () => goTo(state.index - 1);
$("btn-next").onclick = () => goTo(state.index + 1);
$("btn-next-unlabeled").onclick = () => goTo(firstUnlabeledIndex());
$("jump").onchange = () => goTo(+$("jump").value - 1);
$("btn-save").onclick = saveAndNext;
$("btn-not-visible").onclick = markNotVisible;
$("btn-clear-point").onclick = clearPoint;
$("chk-unusable").onchange = toggleUnusable;
$("btn-zoom-right").onclick = () => zoomToLandmark("condyle_right");
$("btn-zoom-left").onclick = () => zoomToLandmark("condyle_left");
$("btn-zoom-all").onclick = zoomAll;
$("brightness").oninput = setFilters;
$("contrast").oninput = setFilters;
$("chk-invert").onchange = setFilters;
$("btn-reset-view").onclick = () => {
  $("brightness").value = 100; $("contrast").value = 100; $("chk-invert").checked = false;
  setFilters();
};
// Buttons keep keyboard focus after a click; blur them so Enter does not "click" them again.
document.querySelectorAll("button").forEach((b) => b.addEventListener("mouseup", () => b.blur()));

// Resize the canvas whenever its box changes size: on window resizes, but also when the top
// bar wraps onto a second line. If the canvas's pixel size and its size on screen ever
// disagreed, the drawing would be stretched and clicks would land in the wrong place.
new ResizeObserver(() => { resizeCanvas(); draw(); }).observe(canvas);
window.addEventListener("beforeunload", (e) => { if (state.dirty) e.preventDefault(); });

// ---------------------------------------------------------------------------
// Start
// ---------------------------------------------------------------------------

async function start() {
  resizeCanvas();
  const data = await api("GET", "/api/state");
  state.landmarks = data.landmarks;
  state.queue = data.queue;
  state.labels = data.labels;
  state.repeat = data.repeat;
  $("round-banner").hidden = !state.repeat;
  $("label-file").textContent = data.label_file;
  if (state.repeat) {
    // Round 2 never shows round-1 points; labels made in this round can still be edited.
    document.title = "Round 2 · " + document.title;
  }
  state.index = firstUnlabeledIndex();
  await loadImage();
}

start().catch((error) => {
  $("loading").textContent = `Could not start: ${error.message}`;
});
