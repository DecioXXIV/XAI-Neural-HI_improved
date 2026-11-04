(function () {
  "use strict";

  const config = window.XAI_INTERACTIVE_DATA;
  const canvas = document.getElementById("pageCanvas");
  const ctx = canvas.getContext("2d");
  const panelTitle = document.getElementById("panelTitle");
  const hudSegmentId = document.getElementById("segmentId");
  const hudSegmentScore = document.getElementById("segmentScore");
  const hudSegmentSign = document.getElementById("segmentSign");
  const hudSegmentRank = document.getElementById("segmentRank");
  const thresholdSlider = document.getElementById("thresholdSlider");
  const thresholdValue = document.getElementById("thresholdValue");
  const dimSlider = document.getElementById("dimSlider");
  const dimValue = document.getElementById("dimValue");
  const tooltip = document.getElementById("tooltip");
  const errorBox = document.getElementById("error");

  if (!config) {
    showError("Missing XAI interactive data.");
    return;
  }

  const pageName = config.pageName;
  const pageImageSrc = config.pageImageSrc;
  const segmentMapSrc = config.segmentMapSrc;
  const segmentMapEncoding = config.segmentMapEncoding;
  const scores = config.scores || {};

  let pageImage = null;
  let idImageData = null;
  let overlayCanvas = null;
  let highlight = null;
  let currentSegmentId = null;
  let highlightedSegmentId = null;
  let pinnedSegmentId = null;
  let segmentBounds = new Map();
  const highlightCache = new Map();
  let highlightCacheBytes = 0;
  const maxHighlightCacheBytes = 32 * 1024 * 1024;
  let zoom = 1;
  let panX = 0;
  let panY = 0;
  let pointerDown = false;
  let dragMoved = false;
  let dragStartX = 0;
  let dragStartY = 0;
  let startPanX = 0;
  let startPanY = 0;

  const rankedSegments = Object.entries(scores)
    .map(([id, score]) => ({ id: Number(id), score: Number(score) }))
    .filter((item) => Number.isFinite(item.id) && Number.isFinite(item.score))
    .sort((a, b) => b.score - a.score);
  const rankBySegment = new Map(rankedSegments.map((item, index) => [item.id, index + 1]));

  panelTitle.textContent = pageName;

  function showError(message) {
    errorBox.style.display = "block";
    errorBox.textContent = message;
  }

  function loadImage(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("Unable to load image: " + src));
      img.src = src;
    });
  }

  function clamp(value, min, max) {
    return Math.max(min, Math.min(max, value));
  }

  function threshold() {
    return Number(thresholdSlider.value);
  }

  function dimAlpha() {
    return Number(dimSlider.value);
  }

  function getScore(segmentId) {
    const key = String(segmentId);
    if (!Object.prototype.hasOwnProperty.call(scores, key)) return null;
    const value = Number(scores[key]);
    return Number.isFinite(value) ? value : null;
  }

  function formatScore(score) {
    return score === null ? "n/a" : score.toFixed(4);
  }

  function scoreSign(score) {
    if (score === null) return "-";
    if (Math.abs(score) < threshold()) return "filtered";
    return score === 0 ? "neutral" : score > 0 ? "positive" : "negative";
  }

  function scoreToColor(score) {
    if (score === null) return [210, 210, 210];
    const value = clamp(score, -1, 1);
    if (value >= 0) {
      const redBlue = Math.round(255 * (1 - value));
      return [redBlue, Math.round(255 - 127 * value), redBlue];
    }
    const greenBlue = Math.round(255 * (1 + value));
    return [255, greenBlue, greenBlue];
  }

  function rgba(color, alpha) {
    return "rgba(" + color[0] + "," + color[1] + "," + color[2] + "," + alpha + ")";
  }

  function decodeSegmentId(data, offset) {
    const color = (data[offset] << 16) | (data[offset + 1] << 8) | data[offset + 2];
    return Math.imul(color - segmentMapEncoding.offset, segmentMapEncoding.inverseMultiplier) & 0xFFFFFF;
  }

  function eventToImagePoint(event) {
    const rect = canvas.getBoundingClientRect();
    const x = Math.floor((event.clientX - rect.left) * canvas.width / rect.width);
    const y = Math.floor((event.clientY - rect.top) * canvas.height / rect.height);
    if (x < 0 || y < 0 || x >= canvas.width || y >= canvas.height) return null;
    return { x, y };
  }

  function canvasToImagePoint(point) {
    const x = Math.floor((point.x - panX) / zoom);
    const y = Math.floor((point.y - panY) / zoom);
    if (x < 0 || y < 0 || x >= canvas.width || y >= canvas.height) return null;
    return { x, y };
  }

  function segmentAtEvent(event) {
    const canvasPoint = eventToImagePoint(event);
    if (canvasPoint === null) return null;
    const imagePoint = canvasToImagePoint(canvasPoint);
    if (imagePoint === null) return null;
    const offset = (imagePoint.y * canvas.width + imagePoint.x) * 4;
    const segmentId = decodeSegmentId(idImageData.data, offset);
    return isBackgroundSegment(segmentId) || getScore(segmentId) === null ? null : segmentId;
  }

  function isBackgroundSegment(segmentId) {
    return config.segType === "ink_based" && segmentId === 0;
  }

  function computeSegmentBounds() {
    segmentBounds = new Map();
    const source = idImageData.data;
    for (let pixel = 0, offset = 0; offset < source.length; pixel++, offset += 4) {
      const segmentId = decodeSegmentId(source, offset);
      const x = pixel % canvas.width;
      const y = Math.floor(pixel / canvas.width);
      const bounds = segmentBounds.get(segmentId);
      if (bounds) {
        bounds.left = Math.min(bounds.left, x);
        bounds.right = Math.max(bounds.right, x);
        bounds.top = Math.min(bounds.top, y);
        bounds.bottom = Math.max(bounds.bottom, y);
      } else {
        segmentBounds.set(segmentId, { left: x, right: x, top: y, bottom: y });
      }
    }
  }

  function buildFullOverlay() {
    overlayCanvas = document.createElement("canvas");
    overlayCanvas.width = canvas.width;
    overlayCanvas.height = canvas.height;
    const overlayCtx = overlayCanvas.getContext("2d");
    const overlay = overlayCtx.createImageData(canvas.width, canvas.height);
    const source = idImageData.data;
    const target = overlay.data;

    for (let i = 0; i < source.length; i += 4) {
      const segmentId = decodeSegmentId(source, i);
      const score = getScore(segmentId);
      if (!shouldDrawSegment(segmentId, score)) continue;
      const color = scoreToColor(score);
      target[i] = color[0];
      target[i + 1] = color[1];
      target[i + 2] = color[2];
      target[i + 3] = 105;
    }

    overlayCtx.putImageData(overlay, 0, 0);
  }

  function shouldDrawSegment(segmentId, score = getScore(segmentId)) {
    return score !== null && !isBackgroundSegment(segmentId) && Math.abs(score) >= threshold();
  }

  function cacheHighlight(segmentId, value) {
    highlightCache.set(segmentId, value);
    highlightCacheBytes += value.canvas.width * value.canvas.height * 4;
    while (highlightCache.size > 32 || (highlightCacheBytes > maxHighlightCacheBytes && highlightCache.size > 1)) {
      const oldestKey = highlightCache.keys().next().value;
      const oldest = highlightCache.get(oldestKey);
      highlightCacheBytes -= oldest.canvas.width * oldest.canvas.height * 4;
      highlightCache.delete(oldestKey);
    }
  }

  function ensureHighlight(segmentId) {
    if (highlightedSegmentId === segmentId && highlight) return;
    if (highlightCache.has(segmentId)) {
      highlight = highlightCache.get(segmentId);
      highlightedSegmentId = segmentId;
      return;
    }

    const bounds = segmentBounds.get(segmentId);
    const left = Math.max(0, bounds.left - 1);
    const top = Math.max(0, bounds.top - 1);
    const width = Math.min(canvas.width - 1, bounds.right + 1) - left + 1;
    const height = Math.min(canvas.height - 1, bounds.bottom + 1) - top + 1;
    const maskCanvas = document.createElement("canvas");
    maskCanvas.width = width;
    maskCanvas.height = height;
    const maskCtx = maskCanvas.getContext("2d");
    const maskImage = maskCtx.createImageData(width, height);
    const outlineCanvas = document.createElement("canvas");
    outlineCanvas.width = width;
    outlineCanvas.height = height;
    const outlineCtx = outlineCanvas.getContext("2d");
    const outlineImage = outlineCtx.createImageData(width, height);
    const mask = new Uint8Array(width * height);
    const source = idImageData.data;
    const color = scoreToColor(getScore(segmentId));

    // Build the spotlight only inside this segment's bounding box.
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const pixel = y * width + x;
        const sourceOffset = ((top + y) * canvas.width + left + x) * 4;
        if (decodeSegmentId(source, sourceOffset) !== segmentId) continue;
        mask[pixel] = 1;
        const offset = pixel * 4;
        maskImage.data[offset] = 255;
        maskImage.data[offset + 1] = 255;
        maskImage.data[offset + 2] = 255;
        maskImage.data[offset + 3] = 255;
      }
    }

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const pixel = y * width + x;
        if (mask[pixel] !== 0) continue;
        const nearSelected =
          (x > 0 && mask[pixel - 1] === 1) ||
          (x < width - 1 && mask[pixel + 1] === 1) ||
          (y > 0 && mask[pixel - width] === 1) ||
          (y < height - 1 && mask[pixel + width] === 1);
        if (nearSelected) {
          const offset = pixel * 4;
          outlineImage.data[offset] = color[0];
          outlineImage.data[offset + 1] = color[1];
          outlineImage.data[offset + 2] = color[2];
          outlineImage.data[offset + 3] = 230;
        }
      }
    }

    maskCtx.putImageData(maskImage, 0, 0);
    outlineCtx.putImageData(outlineImage, 0, 0);
    const segmentCanvas = document.createElement("canvas");
    segmentCanvas.width = width;
    segmentCanvas.height = height;
    const segmentCtx = segmentCanvas.getContext("2d");
    segmentCtx.drawImage(pageImage, left, top, width, height, 0, 0, width, height);
    segmentCtx.globalCompositeOperation = "destination-in";
    segmentCtx.drawImage(maskCanvas, 0, 0);
    segmentCtx.globalCompositeOperation = "source-atop";
    segmentCtx.fillStyle = rgba(color, 0.24);
    segmentCtx.fillRect(0, 0, width, height);
    segmentCtx.globalCompositeOperation = "source-over";
    segmentCtx.drawImage(outlineCanvas, 0, 0);

    highlight = { canvas: segmentCanvas, left, top };
    highlightedSegmentId = segmentId;
    cacheHighlight(segmentId, highlight);
  }

  function resetCanvasTransform() {
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalAlpha = 1;
    ctx.filter = "none";
  }

  function render() {
    resetCanvasTransform();
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    ctx.save();
    ctx.setTransform(zoom, 0, 0, zoom, panX, panY);

    if (currentSegmentId === null) {
      ctx.globalAlpha = 1;
      ctx.filter = "none";
      ctx.drawImage(pageImage, 0, 0);
      if (overlayCanvas) {
        ctx.drawImage(overlayCanvas, 0, 0);
      }
    } else {
      ctx.globalAlpha = dimAlpha();
      ctx.filter = "grayscale(1) contrast(0.82) brightness(1.08)";
      ctx.drawImage(pageImage, 0, 0);
      ctx.globalAlpha = 1;
      ctx.filter = "none";
      if (overlayCanvas) {
        ctx.drawImage(overlayCanvas, 0, 0);
      }
      if (shouldDrawSegment(currentSegmentId)) {
        ensureHighlight(currentSegmentId);
        ctx.drawImage(highlight.canvas, highlight.left, highlight.top);
      }
    }

    ctx.restore();
    resetCanvasTransform();
  }

  function renderDefault() {
    currentSegmentId = null;
    render();
  }

  function renderSelected(segmentId) {
    currentSegmentId = segmentId;
    render();
  }

  function clampPan() {
    if (zoom <= 1) {
      zoom = 1;
      panX = 0;
      panY = 0;
      return;
    }
    panX = clamp(panX, canvas.width - canvas.width * zoom, 0);
    panY = clamp(panY, canvas.height - canvas.height * zoom, 0);
  }

  function updateInfo(segmentId, event) {
    const score = getScore(segmentId);
    const rank = rankBySegment.get(segmentId);
    hudSegmentId.textContent = String(segmentId);
    hudSegmentScore.textContent = formatScore(score);
    hudSegmentSign.textContent = scoreSign(score);
    hudSegmentRank.textContent = rank ? rank + "/" + rankedSegments.length : "-";

    tooltip.style.display = "block";
    tooltip.style.left = event.clientX + "px";
    tooltip.style.top = event.clientY + "px";
    tooltip.innerHTML = "ID " + segmentId + " | " + formatScore(score);
  }

  function clearInfo() {
    hudSegmentId.textContent = "-";
    hudSegmentScore.textContent = "-";
    hudSegmentSign.textContent = "-";
    hudSegmentRank.textContent = "-";
    tooltip.style.display = "none";
  }

  function clearSelection() {
    if (pinnedSegmentId !== null) return;
    currentSegmentId = null;
    clearInfo();
    renderDefault();
  }

  function selectSegment(segmentId, event) {
    if (segmentId === null) {
      clearSelection();
      return;
    }
    updateInfo(segmentId, event);
    if (shouldDrawSegment(segmentId)) {
      renderSelected(segmentId);
    } else {
      currentSegmentId = null;
      render();
    }
  }

  function handleMove(event) {
    if (pointerDown) {
      const dx = event.clientX - dragStartX;
      const dy = event.clientY - dragStartY;
      if (zoom > 1 && (Math.abs(dx) > 2 || Math.abs(dy) > 2)) {
        dragMoved = true;
        panX = startPanX + dx * canvas.width / canvas.getBoundingClientRect().width;
        panY = startPanY + dy * canvas.height / canvas.getBoundingClientRect().height;
        clampPan();
        render();
      }
      return;
    }

    if (pinnedSegmentId !== null) {
      tooltip.style.display = "none";
      return;
    }

    const segmentId = segmentAtEvent(event);
    if (segmentId !== currentSegmentId) {
      selectSegment(segmentId, event);
    } else if (segmentId !== null) {
      updateInfo(segmentId, event);
    }
  }

  function handleClick(event) {
    if (dragMoved) return;
    const segmentId = segmentAtEvent(event);
    if (segmentId === null || !shouldDrawSegment(segmentId)) {
      pinnedSegmentId = null;
      clearSelection();
      return;
    }
    if (pinnedSegmentId === segmentId) {
      pinnedSegmentId = null;
      clearSelection();
    } else {
      pinnedSegmentId = segmentId;
      selectSegment(segmentId, event);
    }
  }

  function handleWheel(event) {
    event.preventDefault();
    const point = eventToImagePoint(event);
    if (point === null) return;
    const imageX = (point.x - panX) / zoom;
    const imageY = (point.y - panY) / zoom;
    const factor = event.deltaY < 0 ? 1.18 : 0.84;
    zoom = clamp(zoom * factor, 1, 8);
    panX = point.x - imageX * zoom;
    panY = point.y - imageY * zoom;
    clampPan();
    render();
  }

  function resetView(event = null) {
    if (event !== null) event.preventDefault();
    zoom = 1;
    panX = 0;
    panY = 0;
    pinnedSegmentId = null;
    currentSegmentId = null;
    highlightedSegmentId = null;
    highlight = null;
    pointerDown = false;
    dragMoved = false;
    clearInfo();
    render();
  }

  function preparePageCanvas(source, segmentMap) {
    const width = source.naturalWidth;
    const height = source.naturalHeight;
    const padding = config.pagePadding;
    const originalSize = config.pageImageSize;
    if (width !== originalSize.width || height !== originalSize.height) {
      throw new Error("Source page dimensions differ from the explanation input.");
    }
    if (!Number.isInteger(padding.right) || !Number.isInteger(padding.bottom) || padding.right < 0 || padding.bottom < 0 ||
        width + padding.right !== segmentMap.naturalWidth || height + padding.bottom !== segmentMap.naturalHeight) {
      throw new Error("Padded page and segment id map have different dimensions.");
    }

    const page = document.createElement("canvas");
    page.width = segmentMap.naturalWidth;
    page.height = segmentMap.naturalHeight;
    const pageCtx = page.getContext("2d");
    pageCtx.imageSmoothingEnabled = false;
    pageCtx.drawImage(source, 0, 0);
    if (padding.right > 0) {
      pageCtx.drawImage(source, width - 1, 0, 1, height, width, 0, padding.right, height);
    }
    if (padding.bottom > 0) {
      pageCtx.drawImage(source, 0, height - 1, width, 1, 0, height, width, padding.bottom);
    }
    if (padding.right > 0 && padding.bottom > 0) {
      pageCtx.drawImage(source, width - 1, height - 1, 1, 1, width, height, padding.right, padding.bottom);
    }
    return page;
  }

  function loadCanvases(loadedPageImage, loadedSegmentMap) {
    pageImage = preparePageCanvas(loadedPageImage, loadedSegmentMap);
    canvas.width = pageImage.width;
    canvas.height = pageImage.height;

    const idCanvas = document.createElement("canvas");
    idCanvas.width = loadedSegmentMap.naturalWidth;
    idCanvas.height = loadedSegmentMap.naturalHeight;
    const idCtx = idCanvas.getContext("2d");
    idCtx.drawImage(loadedSegmentMap, 0, 0);
    idImageData = idCtx.getImageData(0, 0, idCanvas.width, idCanvas.height);

    computeSegmentBounds();
    buildFullOverlay();
    render();
  }

  function attachEvents() {
    canvas.addEventListener("mousemove", handleMove);
    canvas.addEventListener("mouseleave", clearSelection);
    canvas.addEventListener("click", handleClick);
    canvas.addEventListener("wheel", handleWheel, { passive: false });
    canvas.addEventListener("mousedown", (event) => {
      pointerDown = true;
      dragMoved = false;
      dragStartX = event.clientX;
      dragStartY = event.clientY;
      startPanX = panX;
      startPanY = panY;
    });
    window.addEventListener("mouseup", () => {
      pointerDown = false;
    });
    window.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        resetView();
      }
    });
    thresholdSlider.addEventListener("input", () => {
      thresholdValue.textContent = Number(thresholdSlider.value).toFixed(2);
      highlightCache.clear();
      highlightCacheBytes = 0;
      highlightedSegmentId = null;
      highlight = null;
      if (currentSegmentId !== null && !shouldDrawSegment(currentSegmentId)) {
        currentSegmentId = null;
        pinnedSegmentId = null;
        clearInfo();
      }
      buildFullOverlay();
      render();
    });
    dimSlider.addEventListener("input", () => {
      dimValue.textContent = Number(dimSlider.value).toFixed(2);
      render();
    });
  }

  Promise.all([loadImage(pageImageSrc), loadImage(segmentMapSrc)])
    .then(([loadedPageImage, loadedSegmentMap]) => {
      loadCanvases(loadedPageImage, loadedSegmentMap);
      attachEvents();
    })
    .catch((error) => showError(error.message));
})();
