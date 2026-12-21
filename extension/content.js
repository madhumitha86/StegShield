(() => {
  // Prevent duplicate message listeners when injected programmatically via chrome.scripting.
  if (globalThis.__STEGSHIELD_CONTENT_LOADED__) {
    return;
  }
  globalThis.__STEGSHIELD_CONTENT_LOADED__ = true;

  const MIN_DIMENSION = 256;
  const MAX_IMAGES = 12;
  const MAX_INLINE_BYTES = 18 * 1024 * 1024; // 18 MB IPC guard

  const MIME_TO_EXT = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
    "image/bmp": "bmp",
    "image/gif": "gif",
    "image/tiff": "tiff",
    "image/avif": "avif",
  };

  function isElementVisible(el) {
    if (!el || !el.isConnected) return false;
    const style = window.getComputedStyle(el);
    if (
      style.display === "none" ||
      style.visibility === "hidden" ||
      style.visibility === "collapse" ||
      parseFloat(style.opacity) === 0
    ) {
      return false;
    }
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  }

  function isInViewport(rect) {
    const vw = window.innerWidth || document.documentElement.clientWidth;
    const vh = window.innerHeight || document.documentElement.clientHeight;
    return rect.bottom > 0 && rect.right > 0 && rect.top < vh && rect.left < vw;
  }

  function isSvgUrl(url) {
    if (!url) return false;
    if (url.startsWith("data:image/svg+xml")) return true;
    try {
      const parsed = new URL(url, window.location.href);
      return parsed.pathname.toLowerCase().endsWith(".svg");
    } catch {
      return false;
    }
  }

  function parseDataUrlMeta(dataUrl) {
    const match = /^data:([^;,]+)?(;base64)?,/i.exec(dataUrl);
    const mimeType = (match && match[1] ? match[1] : "image/png").toLowerCase();
    const isBase64 = Boolean(match && match[2]);
    const commaIdx = dataUrl.indexOf(",");
    const payload = commaIdx >= 0 ? dataUrl.slice(commaIdx + 1) : "";
    const byteSize = isBase64
      ? Math.floor((payload.length * 3) / 4) - (payload.endsWith("==") ? 2 : payload.endsWith("=") ? 1 : 0)
      : payload.length;
    return { mimeType, byteSize };
  }

  function blobToDataUrl(blob) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onloadend = () => {
        if (typeof reader.result === "string") {
          resolve(reader.result);
        } else {
          reject(new Error("Failed to encode image bytes as data URL."));
        }
      };
      reader.onerror = () => reject(reader.error || new Error("FileReader error."));
      reader.readAsDataURL(blob);
    });
  }

  function inferFilename(srcUrl, mimeType, fallbackStem) {
    const ext = MIME_TO_EXT[(mimeType || "").toLowerCase()] || "png";
    if (srcUrl && (srcUrl.startsWith("http://") || srcUrl.startsWith("https://"))) {
      try {
        const pathname = new URL(srcUrl).pathname;
        const segment = pathname.split("/").filter(Boolean).pop();
        if (segment && /\.[a-z0-9]{2,5}$/i.test(segment)) {
          return segment.slice(0, 120);
        }
      } catch {
        // Fall through to generated filename.
      }
    }
    return `${fallbackStem || "image"}.${ext}`;
  }

  async function fetchExactBytesDataUrl(url, fetchOptions = {}) {
    const response = await fetch(url, fetchOptions);
    if (!response.ok) {
      throw new Error(`HTTP ${response.status} fetching image`);
    }
    const blob = await response.blob();
    if (!blob || blob.size === 0) {
      throw new Error("Fetched image blob is empty");
    }
    if (blob.size > MAX_INLINE_BYTES) {
      throw new Error(`Image exceeds ${Math.round(MAX_INLINE_BYTES / (1024 * 1024))} MB transfer limit`);
    }
    const mimeType = blob.type || "application/octet-stream";
    const dataUrl = await blobToDataUrl(blob);
    return {
      dataUrl,
      mimeType,
      byteSize: blob.size,
      exactBytes: true,
    };
  }

  function captureImgElementViaCanvas(imgEl) {
    const width = imgEl.naturalWidth || imgEl.width;
    const height = imgEl.naturalHeight || imgEl.height;
    if (!width || !height) {
      throw new Error("Image element has zero dimensions.");
    }
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      throw new Error("Unable to initialize 2D canvas context.");
    }
    ctx.drawImage(imgEl, 0, 0, width, height);
    const dataUrl = canvas.toDataURL("image/png");
    const { byteSize } = parseDataUrlMeta(dataUrl);
    return {
      dataUrl,
      mimeType: "image/png",
      byteSize,
      width,
      height,
      exactBytes: false,
    };
  }

  function getImageDimensionsFromBlobUrl(dataUrl) {
    return new Promise((resolve) => {
      const probe = new Image();
      probe.onload = () => resolve({ width: probe.naturalWidth, height: probe.naturalHeight });
      probe.onerror = () => resolve({ width: 0, height: 0 });
      probe.src = dataUrl;
    });
  }

  function extractBlobUrlsFromCssBackgrounds() {
    const candidates = [];
    const seen = new Set();
    const nodes = document.querySelectorAll('[style*="blob:"]');
    for (const el of nodes) {
      if (!isElementVisible(el)) continue;
      const bg = window.getComputedStyle(el).backgroundImage || el.style.backgroundImage || "";
      const match = /url\(["']?(blob:[^"')]+)["']?\)/i.exec(bg);
      if (!match || !match[1]) continue;
      const blobUrl = match[1];
      if (seen.has(blobUrl)) continue;
      seen.add(blobUrl);
      const rect = el.getBoundingClientRect();
      candidates.push({ el, blobUrl, rect });
    }
    return candidates;
  }

  async function extractPageImages() {
    const candidates = [];
    const seenKeys = new Set();

    // 1. Collect visible <img> elements (standard URLs, blob: previews, data: URIs).
    const imgs = document.querySelectorAll("img");
    for (const img of imgs) {
      if (!img.complete) continue;
      if (!isElementVisible(img)) continue;

      const src = img.currentSrc || img.src || "";
      if (!src || isSvgUrl(src)) continue;

      const naturalWidth = img.naturalWidth || 0;
      const naturalHeight = img.naturalHeight || 0;
      if (naturalWidth < MIN_DIMENSION || naturalHeight < MIN_DIMENSION) continue;

      if (seenKeys.has(src)) continue;
      seenKeys.add(src);

      const rect = img.getBoundingClientRect();
      const isBlob = src.startsWith("blob:");
      const isData = src.startsWith("data:");

      candidates.push({
        kind: isBlob ? "blob" : isData ? "data" : "img",
        el: img,
        src,
        width: naturalWidth,
        height: naturalHeight,
        displayWidth: Math.round(rect.width),
        displayHeight: Math.round(rect.height),
        alt: (img.alt || "").trim().slice(0, 120),
        inViewport: isInViewport(rect),
        area: naturalWidth * naturalHeight,
      });
    }

    // 2. Collect visible CSS background-image blob: previews (WhatsApp Web / webmail overlays).
    const cssBlobs = extractBlobUrlsFromCssBackgrounds();
    for (const entry of cssBlobs) {
      if (seenKeys.has(entry.blobUrl)) continue;
      seenKeys.add(entry.blobUrl);
      candidates.push({
        kind: "css_blob",
        el: entry.el,
        src: entry.blobUrl,
        width: Math.round(entry.rect.width),
        height: Math.round(entry.rect.height),
        displayWidth: Math.round(entry.rect.width),
        displayHeight: Math.round(entry.rect.height),
        alt: (entry.el.getAttribute("aria-label") || "Blob preview").trim().slice(0, 120),
        inViewport: isInViewport(entry.rect),
        area: Math.round(entry.rect.width * entry.rect.height),
      });
    }

    // 3. Collect visible <canvas> elements (>= 256x256).
    const canvases = document.querySelectorAll("canvas");
    let canvasIndex = 0;
    for (const canvas of canvases) {
      if (!isElementVisible(canvas)) continue;
      const width = canvas.width || 0;
      const height = canvas.height || 0;
      if (width < MIN_DIMENSION || height < MIN_DIMENSION) continue;

      canvasIndex += 1;
      const rect = canvas.getBoundingClientRect();
      candidates.push({
        kind: "canvas",
        el: canvas,
        src: `canvas://element-${canvasIndex}`,
        width,
        height,
        displayWidth: Math.round(rect.width),
        displayHeight: Math.round(rect.height),
        alt: (canvas.getAttribute("aria-label") || canvas.id || `Canvas #${canvasIndex}`).trim().slice(0, 120),
        inViewport: isInViewport(rect),
        area: width * height,
      });
    }

    // Prioritize blob previews and visible in-viewport images, then larger images.
    candidates.sort((a, b) => {
      const aBlob = a.kind === "blob" || a.kind === "css_blob" ? 1 : 0;
      const bBlob = b.kind === "blob" || b.kind === "css_blob" ? 1 : 0;
      if (aBlob !== bBlob) return bBlob - aBlob;
      if (a.inViewport !== b.inViewport) return a.inViewport ? -1 : 1;
      return b.area - a.area;
    });

    const extracted = [];
    for (const item of candidates) {
      if (extracted.length >= MAX_IMAGES) break;

      if (item.kind === "blob" || item.kind === "css_blob") {
        try {
          // Preserve exact bytes by fetching the blob: URL directly in the page's origin.
          const exact = await fetchExactBytesDataUrl(item.src);
          let width = item.width;
          let height = item.height;
          if (item.kind === "css_blob") {
            const dims = await getImageDimensionsFromBlobUrl(exact.dataUrl);
            if (dims.width > 0 && dims.height > 0) {
              width = dims.width;
              height = dims.height;
            }
            if (width < MIN_DIMENSION || height < MIN_DIMENSION) {
              continue;
            }
          }
          extracted.push({
            id: `img-${extracted.length + 1}`,
            src: item.src,
            previewUrl: exact.dataUrl,
            dataUrl: exact.dataUrl,
            mimeType: exact.mimeType,
            byteSize: exact.byteSize,
            exactBytes: true,
            sourceType: "blob_preview",
            kind: "blob",
            width,
            height,
            alt: item.alt || "Blob Preview",
            filename: inferFilename(item.src, exact.mimeType, `blob-preview-${extracted.length + 1}`),
          });
        } catch {
          // Fallback to canvas snapshot only if the blob URL was already revoked after rendering.
          if (item.kind === "blob" && item.el) {
            try {
              const snap = captureImgElementViaCanvas(item.el);
              extracted.push({
                id: `img-${extracted.length + 1}`,
                src: item.src,
                previewUrl: snap.dataUrl,
                dataUrl: snap.dataUrl,
                mimeType: snap.mimeType,
                byteSize: snap.byteSize,
                exactBytes: false,
                sourceType: "blob_preview",
                kind: "blob",
                width: snap.width,
                height: snap.height,
                alt: item.alt || "Blob Preview",
                filename: inferFilename(item.src, snap.mimeType, `blob-preview-${extracted.length + 1}`),
              });
            } catch {
              // Skip unreadable/tainted image.
            }
          }
        }
      } else if (item.kind === "data") {
        // Preserve exact bytes verbatim from the data: URI without canvas re-encoding.
        const { mimeType, byteSize } = parseDataUrlMeta(item.src);
        if (byteSize > MAX_INLINE_BYTES) continue;
        extracted.push({
          id: `img-${extracted.length + 1}`,
          src: `data:${mimeType};inline`,
          previewUrl: item.src,
          dataUrl: item.src,
          mimeType,
          byteSize,
          exactBytes: true,
          sourceType: "page_image",
          kind: "data",
          width: item.width,
          height: item.height,
          alt: item.alt || "Inline Data Image",
          filename: inferFilename("", mimeType, `inline-image-${extracted.length + 1}`),
        });
      } else if (item.kind === "canvas") {
        try {
          const dataUrl = item.el.toDataURL("image/png");
          const { byteSize } = parseDataUrlMeta(dataUrl);
          if (byteSize > MAX_INLINE_BYTES) continue;
          extracted.push({
            id: `img-${extracted.length + 1}`,
            src: item.src,
            previewUrl: dataUrl,
            dataUrl,
            mimeType: "image/png",
            byteSize,
            exactBytes: false,
            sourceType: "canvas_capture",
            kind: "canvas",
            width: item.width,
            height: item.height,
            alt: item.alt || "Canvas Capture",
            filename: `canvas-capture-${extracted.length + 1}.png`,
          });
        } catch {
          // Canvas is tainted by cross-origin content; skip gracefully.
        }
      } else {
        extracted.push({
          id: `img-${extracted.length + 1}`,
          src: item.src,
          previewUrl: item.src,
          dataUrl: null,
          mimeType: null,
          byteSize: null,
          exactBytes: false,
          sourceType: "page_image",
          kind: "img",
          width: item.width,
          height: item.height,
          alt: item.alt || "Page Image",
          filename: inferFilename(item.src, "image/png", `page-image-${extracted.length + 1}`),
        });
      }
    }

    return {
      ok: true,
      pageUrl: window.location.href,
      totalFound: extracted.length,
      images: extracted,
    };
  }

  function findMatchingImgElement(srcUrl) {
    const imgs = document.querySelectorAll("img");
    for (const img of imgs) {
      if (img.currentSrc === srcUrl || img.src === srcUrl) {
        return img;
      }
    }
    return null;
  }

  async function captureImageBySrc(srcUrl) {
    if (!srcUrl || typeof srcUrl !== "string") {
      return { ok: false, error: "Missing srcUrl parameter." };
    }

    // 1. data: URLs already hold exact bytes.
    if (srcUrl.startsWith("data:")) {
      const { mimeType, byteSize } = parseDataUrlMeta(srcUrl);
      if (byteSize > MAX_INLINE_BYTES) {
        return { ok: false, error: "Inline data image exceeds transfer limit." };
      }
      return {
        ok: true,
        dataUrl: srcUrl,
        mimeType,
        byteSize,
        exactBytes: true,
        sourceType: "context_menu",
        filename: inferFilename("", mimeType, "inline-image"),
      };
    }

    // 2. blob: URLs (WhatsApp Web, webmail, SPA previews): fetch exact bytes in page context.
    if (srcUrl.startsWith("blob:")) {
      try {
        const exact = await fetchExactBytesDataUrl(srcUrl);
        return {
          ok: true,
          dataUrl: exact.dataUrl,
          mimeType: exact.mimeType,
          byteSize: exact.byteSize,
          exactBytes: true,
          sourceType: "blob_preview",
          filename: inferFilename(srcUrl, exact.mimeType, "blob-preview"),
        };
      } catch (fetchErr) {
        const imgEl = findMatchingImgElement(srcUrl);
        if (imgEl && imgEl.complete && imgEl.naturalWidth > 0) {
          try {
            const snap = captureImgElementViaCanvas(imgEl);
            return {
              ok: true,
              dataUrl: snap.dataUrl,
              mimeType: snap.mimeType,
              byteSize: snap.byteSize,
              exactBytes: false,
              sourceType: "blob_preview",
              filename: inferFilename(srcUrl, snap.mimeType, "blob-preview"),
            };
          } catch (canvasErr) {
            return {
              ok: false,
              error: `Failed to capture blob image: ${canvasErr.message || fetchErr.message}`,
            };
          }
        }
        return {
          ok: false,
          error: `Unable to read blob URL (${fetchErr.message}). The preview may have been revoked.`,
        };
      }
    }

    // 3. http:/https: fallback with page credentials to preserve exact bytes.
    try {
      const exact = await fetchExactBytesDataUrl(srcUrl, { credentials: "include" });
      return {
        ok: true,
        dataUrl: exact.dataUrl,
        mimeType: exact.mimeType,
        byteSize: exact.byteSize,
        exactBytes: true,
        sourceType: "context_menu",
        filename: inferFilename(srcUrl, exact.mimeType, "captured-image"),
      };
    } catch (fetchErr) {
      const imgEl = findMatchingImgElement(srcUrl);
      if (imgEl && imgEl.complete && imgEl.naturalWidth > 0) {
        try {
          const snap = captureImgElementViaCanvas(imgEl);
          return {
            ok: true,
            dataUrl: snap.dataUrl,
            mimeType: snap.mimeType,
            byteSize: snap.byteSize,
            exactBytes: false,
            sourceType: "context_menu",
            filename: inferFilename(srcUrl, snap.mimeType, "captured-image"),
          };
        } catch (canvasErr) {
          return {
            ok: false,
            error: `Image capture blocked by CORS/tainted canvas: ${canvasErr.message}`,
          };
        }
      }
      return {
        ok: false,
        error: `Failed to capture image by src: ${fetchErr.message}`,
      };
    }
  }

  chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
    const action = message && (message.type || message.action);
    if (action === "EXTRACT_PAGE_IMAGES") {
      extractPageImages()
        .then((result) => sendResponse(result))
        .catch((err) => sendResponse({ ok: false, error: err?.message || "Failed to extract page images." }));
      return true;
    }

    if (action === "CAPTURE_IMAGE_BY_SRC") {
      captureImageBySrc(message.srcUrl)
        .then((result) => sendResponse(result))
        .catch((err) => sendResponse({ ok: false, error: err?.message || "Failed to capture image." }));
      return true;
    }

    return false;
  });
})();
