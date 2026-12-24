"use strict";

const element = (id) => document.getElementById(id);
const canvas = element("canvas");
const stage = element("stage");
const context = canvas.getContext("2d");
const colors = ["#9ae7bd", "#99d5ff", "#ffce86", "#f8a5c7", "#ccaaff", "#f4ed8e"];
const modes = document.querySelectorAll("[data-mode][aria-pressed]");
const resizeCorners = ["Top left", "Top right", "Bottom left", "Bottom right"];
const nextCorner = [1, 3, 0, 2];
const arrowSteps = {
  arrowleft: [-1, 0], arrowright: [1, 0], arrowup: [0, -1], arrowdown: [0, 1],
};
const view = {scale: 1, fit: 1, x: 0, y: 0, fitted: true};
let frames = [];
let classes = [];
let index = -1;
let image;
let detail;
let objects = [];
let selected = -1;
let negativeIntent = false;
let mode = "select";
let drag;
let drawCursor;
let drawAnchor;
let resizeCorner = 3;
let saving = false;
let loadVersion = 0;
let newClass = "";

async function request(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

function dirty() {
  return Boolean(detail && (negativeIntent || JSON.stringify(detail.objects) !== JSON.stringify(objects)));
}

function tell(message, state = "") {
  const notice = element("notice");
  notice.textContent = message;
  notice.dataset.state = state;
}

function fillSelect(select, entries, selectedValue) {
  if (select.options.length !== entries.length || entries.some(([value, title], index) =>
    select.options[index].value !== String(value) || select.options[index].text !== title)) {
    select.replaceChildren(...entries.map(([value, title]) => new Option(title, value)));
  }
  select.value = selectedValue;
}

function renderSelectors() {
  if (index < 0) return;
  const {dataset, sequence} = frames[index];
  const datasets = [...new Set(frames.map((frame) => frame.dataset))];
  const inDataset = frames.filter((frame) => frame.dataset === dataset);
  const sequences = [...new Set(inDataset.map((frame) => frame.sequence))];
  const frameOptions = frames.flatMap((frame, position) =>
    frame.dataset === dataset && frame.sequence === sequence
      ? [[position, (frame.reviewed ? "✓ " : "") + "frame" + frame.number]]
      : [],
  );
  fillSelect(element("dataset"), datasets.map((name) => [name, name]), dataset);
  fillSelect(element("sequence"), sequences.map((name) => [name, name]), sequence);
  fillSelect(element("frame"), frameOptions, index);
}

function nextUnreviewed() {
  for (let offset = 1; offset < frames.length; offset += 1) {
    const candidate = (index + offset) % frames.length;
    if (!frames[candidate].reviewed) return candidate;
  }
  return -1;
}

function colorFor(name) {
  return colors[Math.max(0, classes.indexOf(name)) % colors.length];
}

function renderControls() {
  const hasImage = Boolean(image && detail && !saving);
  for (const id of ["dataset", "sequence", "frame"]) element(id).disabled = index < 0 || saving;
  element("previous").disabled = index <= 0 || saving;
  element("next").disabled = index < 0 || index >= frames.length - 1 || saving;
  element("next-unreviewed").disabled = index < 0 || nextUnreviewed() < 0 || saving;
  element("save").disabled = !hasImage || Boolean(drawAnchor) || !dirty();
  element("review").disabled = !hasImage || Boolean(drawAnchor) ||
    (detail.reviewed && !dirty()) || (detail.status === "invalid" && !dirty());
  element("reload").disabled = index < 0 || saving;
  element("negative").disabled = !hasImage || (!dirty() && detail.status === "negative");
  element("delete-box").disabled = !hasImage || selected < 0;
  element("box-class").disabled = !hasImage;
  for (const button of modes) button.disabled = !hasImage || (button.dataset.mode === "resize" && selected < 0);
  for (const id of ["zoom-out", "fit", "zoom-in"]) element(id).disabled = !hasImage;

  const status = element("label-status");
  if (detail) {
    const states = {
      positive: "Labeled image",
      negative: "Confirmed negative",
      missing: "No annotation file",
      invalid: "Label needs repair",
    };
    status.dataset.state = dirty() ? "dirty" : detail.status;
    status.textContent = (dirty() ? "Unsaved edits" : states[detail.status]) +
      (detail.reviewed && !dirty() ? " · Reviewed" : "");
  } else {
    status.textContent = "";
    status.dataset.state = "";
  }

  const selectedClass = selected < 0 ? newClass : objects[selected].class;
  const available = classes.includes(selectedClass) ? classes : [...classes, selectedClass];
  element("box-class").previousElementSibling.textContent = selected < 0 ? "Class for new boxes" : "Selected box class";
  fillSelect(element("box-class"), available.map((name) => [name, name]), selectedClass);
  const list = element("objects");
  const focusedObject = Array.from(list.children).indexOf(document.activeElement);
  list.replaceChildren(...objects.map((box, number) => {
    const button = document.createElement("button");
    const identification = document.createElement("span");
    const size = document.createElement("span");
    const dimensions = image
      ? [box.bbox[2] * image.naturalWidth, box.bbox[3] * image.naturalHeight]
      : [0, 0];
    identification.textContent = (number + 1) + "  " + box.class;
    identification.style.color = colorFor(box.class);
    size.textContent = dimensions.map((dimension) => Math.round(dimension)).join(" × ") + " px";
    size.className = "object-meta";
    button.type = "button";
    button.className = "object";
    button.disabled = !hasImage;
    button.setAttribute("aria-pressed", String(selected === number));
    button.append(identification, size);
    button.addEventListener("click", () => {
      selected = number;
      setMode("select");
      revealSelection();
      renderEditor();
    });
    return button;
  }));
  if (focusedObject >= 0) {
    const replacement = list.children[focusedObject];
    if (replacement && !replacement.disabled) replacement.focus({preventScroll: true});
    else focusImage();
  }
  const count = frames.filter((frame) => frame.reviewed).length;
  const progressText = count.toLocaleString() + " of " + frames.length.toLocaleString() +
    " reviewed" + (index < 0 ? "" : "  ·  Image " + (index + 1).toLocaleString());
  if (element("progress").textContent !== progressText) element("progress").textContent = progressText;
}

function focusImage() {
  stage.focus({preventScroll: true});
}

function announceKeyboardStatus() {
  const status = element("keyboard-status");
  if (!status) return;
  const box = selected < 0 ? "" : "Box " + (selected + 1) + ", " + objects[selected].class;
  let message = "";
  if (image) {
    if (mode === "draw") {
      message = drawAnchor ? "Draw box. Arrow keys set the opposite corner. Enter finishes." :
        "Draw box. Arrow keys position the crosshair. Enter anchors.";
    } else if (mode === "resize") {
      message = box + ". " + resizeCorners[resizeCorner] + " corner. R cycles corners.";
    } else if (mode === "pan") {
      message = "Pan image with the arrow keys.";
    } else {
      message = box ? box + ". Arrow keys move the box." : "Select mode. J and K cycle through boxes.";
    }
  }
  if (status.textContent !== message) status.textContent = message;
}

function renderEditor() {
  renderControls();
  announceKeyboardStatus();
  draw();
}

function setMode(value) {
  if (value === "resize" && selected < 0) return;
  if (value !== "draw" || mode !== "draw") {
    drawAnchor = undefined;
    drawCursor = undefined;
  }
  mode = value;
  stage.dataset.mode = mode;
  for (const button of modes) button.setAttribute("aria-pressed", String(button.dataset.mode === mode));
  if (image && mode === "draw") {
    selected = -1;
    if (!drawCursor) {
      const [x, y] = normalize([stage.clientWidth / 2, stage.clientHeight / 2]);
      drawCursor = [snapPixel(x, image.naturalWidth), snapPixel(y, image.naturalHeight)];
    }
    revealPoint(drawCursor);
  }
}

async function loadFrame(position, ask = true) {
  if (position < 0 || position >= frames.length || saving) return;
  if (ask && (dirty() || drawAnchor) && !confirm("Discard unsaved label edits?")) {
    renderSelectors();
    return;
  }
  const version = ++loadVersion;
  const frame = frames[position];
  index = position;
  image = undefined;
  detail = undefined;
  objects = [];
  selected = -1;
  negativeIntent = false;
  drag = undefined;
  stage.classList.remove("dragging");
  tell("");
  setMode("select");
  element("filename").textContent = frame.path.replace("test/images/", "");
  element("dimensions").textContent = "";
  element("stage-message").textContent = "Loading image…";
  element("stage-message").hidden = false;
  renderSelectors();
  renderEditor();
  try {
    const loaded = new Image();
    loaded.src = "/api/images/" + index;
    const [label] = await Promise.all([request("/api/frames/" + index), loaded.decode()]);
    if (version !== loadVersion) return;
    detail = label;
    objects = structuredClone(label.objects);
    frame.reviewed = detail.reviewed;
    image = loaded;
    element("dimensions").textContent = image.naturalWidth + " × " + image.naturalHeight + " px";
    element("stage-message").hidden = true;
    if (label.error) tell(label.error + ". Redraw the boxes or confirm no objects to repair the label.", "error");
    fitImage();
    renderSelectors();
    renderEditor();
  } catch (error) {
    if (version !== loadVersion) return;
    element("stage-message").textContent = "Could not load this frame";
    tell(error.message, "error");
    renderEditor();
  }
}

async function save({allowUnchanged = false} = {}) {
  if (!image || !detail || saving || drag) return;
  if (drawAnchor) {
    tell("Finish or cancel the current box before saving.", "error");
    return;
  }
  if (element(allowUnchanged ? "review" : "save").disabled) return;
  const previousFocus = document.activeElement;
  const changed = dirty();
  const payload = {path: frames[index].path, revision: detail.revision, review: true};
  if (changed) payload.objects = objects;
  saving = true;
  tell(changed ? "Saving label…" : "Recording review…");
  renderControls();
  try {
    const label = await request("/api/frames/" + index, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload),
    });
    detail = label;
    objects = structuredClone(label.objects);
    if (selected >= objects.length) selected = -1;
    negativeIntent = false;
    frames[index].reviewed = label.reviewed;
    renderSelectors();
    tell(changed ? "Label saved and marked reviewed." : "Review recorded.", "success");
  } catch (error) {
    tell(error.message, "error");
  } finally {
    saving = false;
    renderEditor();
    if (document.activeElement === document.body && previousFocus !== document.body) {
      if (previousFocus.isConnected && !previousFocus.disabled) previousFocus.focus({preventScroll: true});
      else focusImage();
    }
  }
}

function fitImage() {
  if (!image) return;
  view.fit = Math.max(0.001, Math.min((stage.clientWidth - 24) / image.naturalWidth,
    (stage.clientHeight - 24) / image.naturalHeight));
  view.scale = view.fit;
  view.x = (stage.clientWidth - image.naturalWidth * view.scale) / 2;
  view.y = (stage.clientHeight - image.naturalHeight * view.scale) / 2;
  view.fitted = true;
  draw();
}

function zoomAt(factor, x = stage.clientWidth / 2, y = stage.clientHeight / 2) {
  if (!image) return;
  const scale = Math.min(Math.max(32, view.fit), Math.max(view.fit / 4, view.scale * factor));
  const ratio = scale / view.scale;
  view.x = x - (x - view.x) * ratio;
  view.y = y - (y - view.y) * ratio;
  view.scale = scale;
  view.fitted = false;
  draw();
}

function bounds(box) {
  const [cx, cy, width, height] = box;
  return [cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2];
}

function boxFromBounds([left, top, right, bottom]) {
  return [(left + right) / 2, (top + bottom) / 2, right - left, bottom - top];
}

function rectangle([x, y], [otherX, otherY]) {
  return [Math.min(x, otherX), Math.min(y, otherY), Math.max(x, otherX), Math.max(y, otherY)];
}

function moveBounds([left, top, right, bottom], dx, dy) {
  const shiftX = inside(dx, -left, 1 - right);
  const shiftY = inside(dy, -top, 1 - bottom);
  return [left + shiftX, top + shiftY, right + shiftX, bottom + shiftY];
}

function resizeBounds(current, corner, dx, dy) {
  const [left, top, right, bottom] = current;
  const width = Math.min(right - left, 1 / image.naturalWidth);
  const height = Math.min(bottom - top, 1 / image.naturalHeight);
  const rightSide = corner % 2 === 1;
  const bottomSide = corner >= 2;
  const [startX, startY] = handlePositions(current)[corner];
  return [
    rightSide ? left : inside(startX + dx, 0, right - width),
    bottomSide ? top : inside(startY + dy, 0, bottom - height),
    rightSide ? inside(startX + dx, left + width, 1) : right,
    bottomSide ? inside(startY + dy, top + height, 1) : bottom,
  ];
}

function commitBounds(boxBounds) {
  const previous = bounds(objects[selected].bbox);
  if (boxBounds.some((value, position) => Math.abs(value - previous[position]) > 1e-12)) {
    objects[selected].bbox = boxFromBounds(boxBounds);
  }
}

function addBox(boxBounds) {
  const bbox = boxFromBounds(boxBounds);
  if (bbox[2] * image.naturalWidth < 1 - 1e-9 || bbox[3] * image.naturalHeight < 1 - 1e-9) return false;
  objects.push({class: newClass, bbox});
  negativeIntent = false;
  selected = objects.length - 1;
  setMode("select");
  return true;
}

function pixels([left, top, right, bottom]) {
  const width = image.naturalWidth * view.scale;
  const height = image.naturalHeight * view.scale;
  return [view.x + left * width, view.y + top * height, view.x + right * width, view.y + bottom * height];
}

function handlePositions([left, top, right, bottom]) {
  return [[left, top], [right, top], [left, bottom], [right, bottom]];
}

function snapPixel(value, size) {
  return Math.round(inside(value, 0, 1) * size) / size;
}

function revealBounds(boxBounds) {
  const [left, top, right, bottom] = pixels(boxBounds);
  const shift = (start, end, size) => {
    const margin = Math.min(20, size / 4);
    if (end - start > size - 2 * margin) {
      const center = (start + end) / 2;
      return inside(center, margin, size - margin) - center;
    }
    if (start < margin) return margin - start;
    if (end > size - margin) return size - margin - end;
    return 0;
  };
  const x = shift(left, right, stage.clientWidth);
  const y = shift(top, bottom, stage.clientHeight);
  if (x || y) {
    view.x += x;
    view.y += y;
    view.fitted = false;
  }
}

function revealPoint([x, y]) {
  revealBounds([x, y, x, y]);
}

function revealSelection() {
  if (!image || selected < 0) return;
  const boxBounds = bounds(objects[selected].bbox);
  revealBounds(boxBounds);
  if (mode === "resize") revealPoint(handlePositions(boxBounds)[resizeCorner]);
}

function drawBox(boxBounds, color, caption, active) {
  const [left, top, right, bottom] = pixels(boxBounds);
  context.strokeStyle = "#111720";
  context.lineWidth = active ? 4 : 3;
  context.strokeRect(left, top, right - left, bottom - top);
  context.strokeStyle = color;
  context.lineWidth = active ? 2 : 1.2;
  context.strokeRect(left, top, right - left, bottom - top);
  if (caption) {
    context.font = "12px system-ui";
    const captionY = Math.max(0, top - 18);
    context.fillStyle = "#161c23";
    context.fillRect(left, captionY, context.measureText(caption).width + 8, 18);
    context.fillStyle = color;
    context.fillText(caption, left + 4, captionY + 13);
  }
  if (active && right - left >= 14 && bottom - top >= 14) {
    context.fillStyle = color;
    for (const [x, y] of handlePositions([left, top, right, bottom])) context.fillRect(x - 3, y - 3, 6, 6);
  }
}

function drawCorner(boxBounds) {
  const [x, y] = handlePositions(pixels(boxBounds))[resizeCorner];
  context.beginPath();
  context.moveTo(x, y - 7);
  context.lineTo(x + 7, y);
  context.lineTo(x, y + 7);
  context.lineTo(x - 7, y);
  context.closePath();
  context.fillStyle = "#ffce86";
  context.strokeStyle = "#111720";
  context.lineWidth = 2;
  context.fill();
  context.stroke();
}

function drawCrosshair() {
  const [x, y] = pixels([...drawCursor, ...drawCursor]);
  if (drawAnchor) {
    drawBox(rectangle(drawCursor, drawAnchor), colorFor(newClass), "", false);
    const [anchorX, anchorY] = pixels([...drawAnchor, ...drawAnchor]);
    context.fillStyle = colorFor(newClass);
    context.fillRect(anchorX - 3, anchorY - 3, 6, 6);
  }
  context.beginPath();
  context.moveTo(x - 11, y);
  context.lineTo(x + 11, y);
  context.moveTo(x, y - 11);
  context.lineTo(x, y + 11);
  context.lineWidth = 4;
  context.strokeStyle = "#111720";
  context.stroke();
  context.lineWidth = 1.5;
  context.strokeStyle = "#ffffff";
  context.stroke();
}

function draw() {
  const width = stage.clientWidth;
  const height = stage.clientHeight;
  const density = window.devicePixelRatio || 1;
  const pixelWidth = Math.round(width * density);
  const pixelHeight = Math.round(height * density);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  context.setTransform(density, 0, 0, density, 0, 0);
  context.clearRect(0, 0, width, height);
  element("zoom").textContent = image ? Math.round(view.scale * 100) + "%" : "";
  if (!image) return;
  context.imageSmoothingEnabled = view.scale <= 1;
  context.drawImage(image, view.x, view.y, image.naturalWidth * view.scale, image.naturalHeight * view.scale);
  objects.forEach((object, number) => {
    if (number !== selected) drawBox(bounds(object.bbox), colorFor(object.class), String(number + 1), false);
  });
  if (selected >= 0) {
    const object = objects[selected];
    const boxBounds = drag?.preview || bounds(object.bbox);
    drawBox(boxBounds, colorFor(object.class), (selected + 1) + " " + object.class, true);
    if (mode === "resize") drawCorner(boxBounds);
  }
  if (drag?.kind === "draw" && drag.preview) drawBox(drag.preview, colorFor(newClass), "", false);
  if (mode === "draw" && drawCursor && !drag) drawCrosshair();
}

function pointer(event) {
  const rect = canvas.getBoundingClientRect();
  return [event.clientX - rect.left, event.clientY - rect.top];
}

function normalize([x, y]) {
  return [(x - view.x) / (image.naturalWidth * view.scale), (y - view.y) / (image.naturalHeight * view.scale)];
}

function inside(value, low, high) {
  return Math.max(low, Math.min(high, value));
}

function inBounds([x, y], [left, top, right, bottom]) {
  return x >= left && x <= right && y >= top && y <= bottom;
}

canvas.addEventListener("pointerdown", (event) => {
  if (!image || saving || drag || ![0, 1].includes(event.button)) return;
  focusImage();
  const screen = pointer(event);
  const origin = normalize(screen);
  const [x, y] = screen;
  if (event.button === 1 || mode === "pan") {
    drag = {kind: "pan", screen, x: view.x, y: view.y};
    stage.classList.add("dragging");
  } else if (mode === "draw") {
    if (!inBounds(origin, [0, 0, 1, 1])) return;
    drawAnchor = undefined;
    drawCursor = [snapPixel(origin[0], image.naturalWidth), snapPixel(origin[1], image.naturalHeight)];
    drag = {kind: "draw", origin};
  } else {
    const current = selected >= 0 ? bounds(objects[selected].bbox) : undefined;
    if (current) {
      const [left, top, right, bottom] = pixels(current);
      if (right - left >= 14 && bottom - top >= 14) {
        const handle = handlePositions([left, top, right, bottom]).findIndex(([a, b]) =>
          Math.abs(x - a) <= 7 && Math.abs(y - b) <= 7);
        if (handle >= 0) {
          if (mode === "resize") resizeCorner = handle;
          drag = {kind: "resize", current, handle, origin};
        }
      }
    }
    if (!drag) {
      const overSelected = current && inBounds(screen, pixels(current));
      if (!overSelected) {
        selected = objects.findLastIndex((object) => {
          const [left, top, right, bottom] = pixels(bounds(object.bbox));
          return inBounds(screen, [left - 3, top - 3, right + 3, bottom + 3]);
        });
        resizeCorner = 3;
        if (selected < 0 && mode === "resize") setMode("select");
      }
      if (selected >= 0) drag = {kind: "move", current: bounds(objects[selected].bbox), origin};
    }
  }
  if (drag) {
    event.preventDefault();
    drag.pointer = event.pointerId;
    canvas.setPointerCapture(event.pointerId);
  }
  renderEditor();
});

canvas.addEventListener("pointermove", (event) => {
  if (!drag || drag.pointer !== event.pointerId) return;
  const screen = pointer(event);
  if (drag.kind === "pan") {
    view.x = drag.x + screen[0] - drag.screen[0];
    view.y = drag.y + screen[1] - drag.screen[1];
    view.fitted = false;
  } else {
    const [x, y] = normalize(screen);
    const [startX, startY] = drag.origin;
    if (drag.kind === "draw") {
      drag.preview = rectangle(drag.origin, [inside(x, 0, 1), inside(y, 0, 1)]);
    } else if (drag.kind === "move") {
      drag.preview = moveBounds(drag.current, x - startX, y - startY);
    } else {
      drag.preview = resizeBounds(drag.current, drag.handle, x - startX, y - startY);
    }
  }
  draw();
});

function finishDrag(event, commit) {
  if (!drag || drag.pointer !== event.pointerId) return;
  const action = drag;
  drag = undefined;
  stage.classList.remove("dragging");
  if (commit && action.preview) {
    if (action.kind === "draw") {
      addBox(action.preview);
    } else {
      commitBounds(action.preview);
    }
  }
  renderEditor();
}

canvas.addEventListener("pointerup", (event) => finishDrag(event, true));
canvas.addEventListener("pointercancel", (event) => finishDrag(event, false));
canvas.addEventListener("lostpointercapture", (event) => finishDrag(event, false));
canvas.addEventListener("wheel", (event) => {
  if (!image || drag || saving) return;
  event.preventDefault();
  const [x, y] = pointer(event);
  zoomAt(event.deltaY < 0 ? 1.18 : 1 / 1.18, x, y);
}, {passive: false});
new ResizeObserver(() => view.fitted ? fitImage() : draw()).observe(stage);

function deleteSelected() {
  if (selected < 0 || saving) return;
  objects.splice(selected, 1);
  selected = -1;
  if (mode === "resize") setMode("select");
  renderEditor();
}

function choiceMode(value) {
  if (!image || saving || (value === "resize" && selected < 0)) return;
  if (value === "resize") resizeCorner = mode === "resize" ? nextCorner[resizeCorner] : 3;
  setMode(value);
  if (value === "resize" || value === "select") revealSelection();
  focusImage();
  renderEditor();
}

function cycleBox(step) {
  if (!image) return;
  focusImage();
  if (!objects.length) {
    tell("This image has no boxes to select.");
    return;
  }
  selected = selected < 0 ? (step > 0 ? 0 : objects.length - 1) :
    (selected + step + objects.length) % objects.length;
  if (mode === "resize") resizeCorner = 3;
  else setMode("select");
  revealSelection();
  renderEditor();
}

function keyboardDraw() {
  if (!drawAnchor) {
    drawAnchor = [...drawCursor];
    tell("");
  } else if (addBox(rectangle(drawAnchor, drawCursor))) {
    tell("Box added. Save to keep it.", "success");
    revealSelection();
  } else {
    tell("Move the crosshair so the box is at least one image pixel wide and tall.", "error");
  }
  renderEditor();
}

function navigate(position) {
  if (position < 0 || position >= frames.length) return;
  focusImage();
  loadFrame(position);
}

function arrowAction([horizontal, vertical], largerStep) {
  if (!image) return false;
  const step = largerStep ? 10 : 1;
  const dx = horizontal * step / image.naturalWidth;
  const dy = vertical * step / image.naturalHeight;
  if (mode === "draw") {
    drawCursor = [
      snapPixel(drawCursor[0] + dx, image.naturalWidth),
      snapPixel(drawCursor[1] + dy, image.naturalHeight),
    ];
    revealPoint(drawCursor);
    draw();
  } else if (mode === "pan") {
    const stride = largerStep ? 120 : 40;
    const visibleEdge = 20;
    view.x = inside(view.x - horizontal * stride, visibleEdge - image.naturalWidth * view.scale,
      stage.clientWidth - visibleEdge);
    view.y = inside(view.y - vertical * stride, visibleEdge - image.naturalHeight * view.scale,
      stage.clientHeight - visibleEdge);
    view.fitted = false;
    draw();
  } else if (selected >= 0) {
    const current = bounds(objects[selected].bbox);
    commitBounds(mode === "resize" ? resizeBounds(current, resizeCorner, dx, dy) : moveBounds(current, dx, dy));
    revealSelection();
    renderEditor();
  } else if (horizontal) {
    navigate(index + horizontal);
  } else {
    return false;
  }
  return true;
}

function cancelEditing() {
  if (!image) return;
  if (mode === "select") {
    selected = -1;
  } else {
    if (drawAnchor) tell("Drawing canceled.");
    setMode("select");
  }
  focusImage();
  renderEditor();
}

function zoomFromKeyboard(factor) {
  if (!image) return;
  focusImage();
  const editingPoint = mode === "draw" ? drawCursor :
    mode === "resize" ? handlePositions(bounds(objects[selected].bbox))[resizeCorner] :
      mode === "select" && selected >= 0 ? objects[selected].bbox.slice(0, 2) : undefined;
  if (editingPoint) {
    revealPoint(editingPoint);
    const [x, y] = pixels([...editingPoint, ...editingPoint]);
    zoomAt(factor, x, y);
  } else {
    zoomAt(factor);
  }
}

for (const button of modes) button.addEventListener("click", () => choiceMode(button.dataset.mode));
element("previous").addEventListener("click", () => loadFrame(index - 1));
element("next").addEventListener("click", () => loadFrame(index + 1));
element("next-unreviewed").addEventListener("click", () => loadFrame(nextUnreviewed()));
element("zoom-in").addEventListener("click", () => zoomAt(1.4));
element("zoom-out").addEventListener("click", () => zoomAt(1 / 1.4));
element("fit").addEventListener("click", fitImage);
element("dataset").addEventListener("change", (event) =>
  loadFrame(frames.findIndex((frame) => frame.dataset === event.target.value)));
element("sequence").addEventListener("change", (event) =>
  loadFrame(frames.findIndex((frame) => frame.dataset === frames[index].dataset && frame.sequence === event.target.value)));
element("frame").addEventListener("change", (event) => loadFrame(Number(event.target.value)));
element("reload").addEventListener("click", () => loadFrame(index));
element("save").addEventListener("click", () => save());
element("review").addEventListener("click", () => save({allowUnchanged: true}));
element("delete-box").addEventListener("click", deleteSelected);
element("negative").addEventListener("click", () => {
  const message = drawAnchor ? "Discard the drawing and remove every box from this image?" :
    "Remove every box from this image?";
  if ((objects.length || drawAnchor) && !confirm(message)) return;
  objects = [];
  selected = -1;
  negativeIntent = true;
  setMode("select");
  renderEditor();
});
element("box-class").addEventListener("change", (event) => {
  const name = event.target.value;
  if (selected >= 0) objects[selected].class = name;
  if (classes.includes(name)) newClass = name;
  renderEditor();
});

const help = element("keyboard-help");
let helpOpener;

function showHelp() {
  if (help.open) return;
  helpOpener = document.activeElement;
  help.showModal();
}

element("open-keyboard-help").addEventListener("click", showHelp);
element("close-keyboard-help").addEventListener("click", () => help.close());
help.addEventListener("close", () => {
  const opener = helpOpener;
  helpOpener = undefined;
  if (opener?.isConnected && !opener.disabled) opener.focus({preventScroll: true});
  else element("open-keyboard-help").focus({preventScroll: true});
});

function markReviewedFromKeyboard() {
  if (image) focusImage();
  save({allowUnchanged: true});
}

const shortcuts = {
  "[": () => navigate(index - 1),
  "]": () => navigate(index + 1),
  u: () => {
    const next = nextUnreviewed();
    if (next >= 0) navigate(next);
    else tell("No other unreviewed images.");
  },
  j: () => cycleBox(1),
  k: () => cycleBox(-1),
  v: () => choiceMode("select"),
  r: () => choiceMode("resize"),
  b: () => choiceMode("draw"),
  h: () => choiceMode("pan"),
  c: () => element("box-class").focus({preventScroll: true}),
  delete: () => { focusImage(); deleteSelected(); },
  backspace: () => { focusImage(); deleteSelected(); },
  n: () => { if (image) focusImage(); element("negative").click(); },
  s: markReviewedFromKeyboard,
  m: markReviewedFromKeyboard,
  l: () => navigate(index),
  "0": () => { if (image) focusImage(); fitImage(); },
  "+": () => zoomFromKeyboard(1.4),
  "=": () => zoomFromKeyboard(1.4),
  "-": () => zoomFromKeyboard(1 / 1.4),
  "?": showHelp,
};

window.addEventListener("keydown", (event) => {
  if (event.defaultPrevented || event.isComposing || help.open) return;
  const key = event.key.toLowerCase();
  if ((event.metaKey || event.ctrlKey) && !event.altKey && key === "s") {
    event.preventDefault();
    if (!event.repeat) save();
    return;
  }
  const target = event.target;
  const nativeInput = target.isContentEditable || target.closest?.("input, select, textarea");
  if (event.altKey || event.metaKey || event.ctrlKey || nativeInput || saving) return;
  if (key === "escape" && drag) {
    event.preventDefault();
    finishDrag({pointerId: drag.pointer}, false);
    return;
  }
  if (drag) return;
  if (Object.hasOwn(arrowSteps, key) && !target.closest?.("button, a")) {
    if (arrowAction(arrowSteps[key], event.shiftKey)) event.preventDefault();
  } else if (key === "enter" && target === stage && mode === "draw" && drawCursor) {
    event.preventDefault();
    if (!event.repeat) keyboardDraw();
  } else if (key === "escape" && target === stage) {
    event.preventDefault();
    if (!event.repeat) cancelEditing();
  } else if (Object.hasOwn(shortcuts, key)) {
    event.preventDefault();
    if (!event.repeat) shortcuts[key]();
  }
});
window.addEventListener("beforeunload", (event) => {
  if (dirty() || drawAnchor) event.preventDefault();
});

async function start() {
  try {
    const catalog = await request("/api/catalog");
    frames = catalog.frames;
    classes = catalog.classes;
    newClass = classes[0];
    const unreviewed = frames.findIndex((frame) => !frame.reviewed);
    await loadFrame(unreviewed < 0 ? 0 : unreviewed);
  } catch (error) {
    element("progress").textContent = "Test images unavailable";
    element("stage-message").textContent = "Could not open the test set";
    tell(error.message, "error");
  }
}

start();
