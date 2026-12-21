const DEFAULT_API_URL = "http://127.0.0.1:8000";
const MENU_ID = "stegshield-scan-image";
const ANALYZE_TIMEOUT_MS = 60000;
const MAX_STORED_PREVIEW_CHARS = 2_000_000;

const MIME_TO_EXT = {
  "image/png": "png",
  "image/jpeg": "jpg",
  "image/webp": "webp",
  "image/bmp": "bmp",
  "image/gif": "gif",
  "image/tiff": "tiff",
  "image/avif": "avif",
};

const BADGE_STYLES = {
  High: { text: "!", color: "#dc2626" },
  Medium: { text: "~", color: "#d97706" },
  Low: { text: "OK", color: "#16a34a" },
  Loading: { text: "...", color: "#0284c7" },
  Error: { text: "ERR", color: "#64748b" },
};

function registerContextMenu() {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create(
      {
        id: MENU_ID,
        title: "Scan Image with StegShield",
        contexts: ["image"],
      },
      () => {
        if (chrome.runtime.lastError) {
          console.warn("StegShield context menu registration:", chrome.runtime.lastError.message);
        }
      }
    );
  });
}

chrome.runtime.onInstalled.addListener(() => {
  registerContextMenu();
});

chrome.runtime.onStartup.addListener(() => {
  registerContextMenu();
});

function normalizeApiUrl(rawUrl) {
  const trimmed = (rawUrl || DEFAULT_API_URL).trim().replace(/\/+$/, "");
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      return parsed.origin + parsed.pathname.replace(/\/+$/, "");
    }
  } catch {
    // Fall back to default endpoint.
  }
  return DEFAULT_API_URL;
}

async function getApiUrl() {
  const stored = await chrome.storage.local.get({ apiUrl: DEFAULT_API_URL });
  return normalizeApiUrl(stored.apiUrl);
}

async function setBadgeState(stateKey) {
  const style = BADGE_STYLES[stateKey] || BADGE_STYLES.Error;
  try {
    await chrome.action.setBadgeBackgroundColor({ color: style.color });
    if (typeof chrome.action.setBadgeTextColor === "function") {
      await chrome.action.setBadgeTextColor({ color: "#ffffff" });
    }
    await chrome.action.setBadgeText({ text: style.text });
  } catch (err) {
    console.warn("StegShield badge update failed:", err);
  }
}

function normalizeRiskAssessment(result) {
  const rawLevelStr = String(
    result?.risk_level ?? result?.riskLevel ?? result?.severity ?? result?.threat_level ?? ""
  )
    .trim()
    .toLowerCase();

  const scoreCandidateKeys = [
    ["risk_score_pct", false],
    ["risk_percentage", false],
    ["risk_score", true],
    ["riskScore", true],
    ["stego_probability", true],
    ["probability", true],
    ["score", true],
  ];

  let riskScore = 0;
  for (const [key, allowUnitScale] of scoreCandidateKeys) {
    const val = result?.[key];
    if (typeof val === "number" && Number.isFinite(val)) {
      if (allowUnitScale && val > 0 && val < 1) {
        riskScore = val * 100;
      } else if (allowUnitScale && val === 1 && rawLevelStr !== "low") {
        riskScore = 100;
      } else {
        riskScore = val;
      }
      break;
    }
  }
  riskScore = Math.max(0, Math.min(100, Number(riskScore.toFixed(1))));

  let riskLevel;
  if (rawLevelStr.startsWith("high") || rawLevelStr === "critical") {
    riskLevel = "High";
  } else if (rawLevelStr.startsWith("med") || rawLevelStr === "moderate") {
    riskLevel = "Medium";
  } else if (rawLevelStr.startsWith("low") || rawLevelStr === "clean" || rawLevelStr === "safe") {
    riskLevel = "Low";
  } else if (riskScore >= 75) {
    riskLevel = "High";
  } else if (riskScore >= 40) {
    riskLevel = "Medium";
  } else {
    riskLevel = "Low";
  }

  return { riskScore, riskLevel };
}

function dataUrlToBlob(dataUrl) {
  const commaIndex = dataUrl.indexOf(",");
  if (commaIndex < 0) {
    throw new Error("Invalid data URL format.");
  }
  const header = dataUrl.slice(0, commaIndex);
  const body = dataUrl.slice(commaIndex + 1);
  const mimeMatch = /^data:([^;,]+)/i.exec(header);
  const mimeType = mimeMatch ? mimeMatch[1] : "image/png";
  const isBase64 = /;base64/i.test(header);

  if (isBase64) {
    const binary = atob(body);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) {
      bytes[i] = binary.charCodeAt(i);
    }
    return new Blob([bytes], { type: mimeType });
  }

  const decoded = decodeURIComponent(body);
  const bytes = new Uint8Array(decoded.length);
  for (let i = 0; i < decoded.length; i += 1) {
    bytes[i] = decoded.charCodeAt(i);
  }
  return new Blob([bytes], { type: mimeType });
}

async function blobToDataUrl(blob) {
  const buffer = await blob.arrayBuffer();
  const bytes = new Uint8Array(buffer);
  const chunkSize = 0x8000;
  let binary = "";
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  const mimeType = blob.type || "image/png";
  return `data:${mimeType};base64,${btoa(binary)}`;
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
      // Ignore URL parsing errors.
    }
  }
  return `${fallbackStem || "image"}.${ext}`;
}

async function sendCaptureMessage(tabId, srcUrl, frameId) {
  const payload = { type: "CAPTURE_IMAGE_BY_SRC", srcUrl };
  const options = typeof frameId === "number" ? { frameId } : undefined;

  const trySend = () =>
    options
      ? chrome.tabs.sendMessage(tabId, payload, options)
      : chrome.tabs.sendMessage(tabId, payload);

  try {
    return await trySend();
  } catch {
    // Inject content.js if tab was open prior to extension install/reload.
    const target =
      typeof frameId === "number" ? { tabId, frameIds: [frameId] } : { tabId };
    try {
      await chrome.scripting.executeScript({ target, files: ["content.js"] });
    } catch {
      if (typeof frameId === "number") {
        await chrome.scripting.executeScript({ target: { tabId }, files: ["content.js"] });
        return await chrome.tabs.sendMessage(tabId, payload);
      }
      throw new Error("Unable to inject content script on this page.");
    }
    return await trySend();
  }
}

async function fetchImageForContextScan(srcUrl, tabId, frameId) {
  const isBlobUrl = srcUrl.startsWith("blob:");
  const isDataUrl = srcUrl.startsWith("data:");

  if (isBlobUrl) {
    if (typeof tabId !== "number") {
      throw new Error("Cannot resolve blob: URL without an active tab.");
    }
    const captured = await sendCaptureMessage(tabId, srcUrl, frameId);
    if (!captured || !captured.ok || !captured.dataUrl) {
      throw new Error(captured?.error || "Failed to capture blob: preview from page.");
    }
    const blob = dataUrlToBlob(captured.dataUrl);
    return {
      blob,
      sourceType: "blob_preview",
      filename: captured.filename || inferFilename(srcUrl, blob.type, "blob-preview"),
      originalPreview:
        captured.dataUrl.length <= MAX_STORED_PREVIEW_CHARS ? captured.dataUrl : null,
    };
  }

  if (isDataUrl) {
    const blob = dataUrlToBlob(srcUrl);
    return {
      blob,
      sourceType: "context_menu",
      filename: inferFilename("", blob.type, "inline-image"),
      originalPreview: srcUrl.length <= MAX_STORED_PREVIEW_CHARS ? srcUrl : null,
    };
  }

  // Standard http:/https: image — fetch directly in service worker to preserve exact bytes.
  try {
    const resp = await fetch(srcUrl);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    const blob = await resp.blob();
    const contentType = (blob.type || "").toLowerCase();
    if (!blob.size || contentType.startsWith("text/html")) {
      throw new Error("Response did not contain image bytes.");
    }
    let originalPreview = srcUrl;
    if (blob.size <= 1_200_000) {
      try {
        originalPreview = await blobToDataUrl(blob);
      } catch {
        originalPreview = srcUrl;
      }
    }
    return {
      blob,
      sourceType: "context_menu",
      filename: inferFilename(srcUrl, blob.type, "context-image"),
      originalPreview,
    };
  } catch (directErr) {
    // Fallback to content.js (handles authenticated or same-origin-restricted images).
    if (typeof tabId === "number") {
      const captured = await sendCaptureMessage(tabId, srcUrl, frameId);
      if (captured && captured.ok && captured.dataUrl) {
        const blob = dataUrlToBlob(captured.dataUrl);
        return {
          blob,
          sourceType: "context_menu",
          filename: captured.filename || inferFilename(srcUrl, blob.type, "context-image"),
          originalPreview:
            captured.dataUrl.length <= MAX_STORED_PREVIEW_CHARS ? captured.dataUrl : srcUrl,
        };
      }
    }
    throw new Error(`Unable to download image (${directErr.message}).`);
  }
}

async function saveLastScanSafely(record) {
  try {
    await chrome.storage.local.set({ lastScan: record });
  } catch {
    // Retry without large inline original preview if storage quota is tight.
    const compact = {
      ...record,
      originalPreview:
        typeof record.sourceUrl === "string" && /^https?:\/\//i.test(record.sourceUrl)
          ? record.sourceUrl
          : null,
    };
    try {
      await chrome.storage.local.set({ lastScan: compact });
    } catch (retryErr) {
      console.error("StegShield failed to save scan result:", retryErr);
    }
  }
}

async function postToAnalyze({ apiUrl, blob, filename, sourceType, sourceUrl, pageUrl }) {
  const formData = new FormData();
  formData.append("file", blob, filename);
  formData.append("source_type", sourceType);
  const safeSourceUrl =
    sourceUrl && sourceUrl.startsWith("data:")
      ? `data:${blob.type || "image/png"};inline`
      : (sourceUrl || "").slice(0, 2048);
  formData.append("source_url", safeSourceUrl);
  formData.append("page_url", (pageUrl || "").slice(0, 2048));

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), ANALYZE_TIMEOUT_MS);

  try {
    const response = await fetch(`${apiUrl}/analyze`, {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });
    const text = await response.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch {
      data = null;
    }
    if (!response.ok) {
      const detail = data?.detail || data?.error || data?.message || text.slice(0, 200);
      throw new Error(`API HTTP ${response.status}${detail ? `: ${detail}` : ""}`);
    }
    if (!data || typeof data !== "object") {
      throw new Error("Invalid JSON response from StegShield API.");
    }
    return data;
  } catch (err) {
    if (err.name === "AbortError") {
      throw new Error("StegShield analysis timed out after 60s.");
    }
    throw err;
  } finally {
    clearTimeout(timeoutId);
  }
}

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  if (info.menuItemId !== MENU_ID) return;

  const srcUrl = info.srcUrl || "";
  const pageUrl = info.pageUrl || tab?.url || "";
  const apiUrl = await getApiUrl();
  const scanId = `scan-${Date.now()}`;
  const initialSourceType = srcUrl.startsWith("blob:") ? "blob_preview" : "context_menu";

  await setBadgeState("Loading");
  await saveLastScanSafely({
    id: scanId,
    timestamp: Date.now(),
    status: "loading",
    error: null,
    sourceType: initialSourceType,
    sourceUrl: srcUrl.startsWith("data:") ? "data:image;inline" : srcUrl,
    pageUrl,
    filename: inferFilename(srcUrl, "image/png", "image"),
    originalPreview: /^https?:\/\//i.test(srcUrl) ? srcUrl : null,
    apiUrl,
    result: null,
    normalized: null,
  });

  try {
    if (!srcUrl) {
      throw new Error("No image source URL was provided by the browser.");
    }

    const { blob, sourceType, filename, originalPreview } = await fetchImageForContextScan(
      srcUrl,
      tab?.id,
      info.frameId
    );

    const result = await postToAnalyze({
      apiUrl,
      blob,
      filename,
      sourceType,
      sourceUrl: srcUrl,
      pageUrl,
    });

    const normalized = normalizeRiskAssessment(result);

    await saveLastScanSafely({
      id: scanId,
      timestamp: Date.now(),
      status: "success",
      error: null,
      sourceType,
      sourceUrl: srcUrl.startsWith("data:") ? `data:${blob.type || "image/png"};inline` : srcUrl,
      pageUrl,
      filename,
      originalPreview,
      apiUrl,
      result,
      normalized,
    });

    await setBadgeState(normalized.riskLevel);
  } catch (err) {
    const errorMessage = err?.message || "Unexpected error while scanning image.";
    await saveLastScanSafely({
      id: scanId,
      timestamp: Date.now(),
      status: "error",
      error: errorMessage,
      sourceType: initialSourceType,
      sourceUrl: srcUrl.startsWith("data:") ? "data:image;inline" : srcUrl,
      pageUrl,
      filename: inferFilename(srcUrl, "image/png", "image"),
      originalPreview: /^https?:\/\//i.test(srcUrl) ? srcUrl : null,
      apiUrl,
      result: null,
      normalized: null,
    });
    await setBadgeState("Error");
  }
});

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message?.type === "UPDATE_BADGE" && message.level) {
    setBadgeState(message.level)
      .then(() => sendResponse({ ok: true }))
      .catch((err) => sendResponse({ ok: false, error: err?.message }));
    return true;
  }
  return false;
});
