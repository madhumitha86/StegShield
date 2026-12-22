(() => {
  const DEFAULT_API_URL = "http://127.0.0.1:8000";
  const HEALTH_TIMEOUT_MS = 4500;
  const ANALYZE_TIMEOUT_MS = 60000;
  const MAX_STORED_PREVIEW_CHARS = 2_000_000;

  const els = {
    healthPill: document.getElementById("health-pill"),
    healthLabel: document.getElementById("health-label"),
    openDashboardBtn: document.getElementById("open-dashboard-btn"),
    apiUrlInput: document.getElementById("api-url-input"),
    saveApiUrlBtn: document.getElementById("save-api-url-btn"),
    dropZone: document.getElementById("drop-zone"),
    fileInput: document.getElementById("file-input"),
    scanPageBtn: document.getElementById("scan-page-btn"),
    pageScanStatus: document.getElementById("page-scan-status"),
    gallerySection: document.getElementById("gallery-section"),
    galleryCount: document.getElementById("gallery-count"),
    closeGalleryBtn: document.getElementById("close-gallery-btn"),
    thumbnailGallery: document.getElementById("thumbnail-gallery"),
    statusBanner: document.getElementById("status-banner"),
    statusSpinner: document.getElementById("status-spinner"),
    statusText: document.getElementById("status-text"),
    resultsPanel: document.getElementById("results-panel"),
    resultSourceBadge: document.getElementById("result-source-badge"),
    resultFilename: document.getElementById("result-filename"),
    resultTimestamp: document.getElementById("result-timestamp"),
    clearResultBtn: document.getElementById("clear-result-btn"),
    riskLevelBadge: document.getElementById("risk-level-badge"),
    riskScoreValue: document.getElementById("risk-score-value"),
    riskMeterTrack: document.getElementById("risk-meter-track"),
    riskMeterFill: document.getElementById("risk-meter-fill"),
    embeddingFamily: document.getElementById("embedding-family"),
    familyConfidence: document.getElementById("family-confidence"),
    tileCoverageLine: document.getElementById("tile-coverage-line"),
    statChisq: document.getElementById("stat-chisq"),
    statPov: document.getElementById("stat-pov"),
    statRs: document.getElementById("stat-rs"),
    statTexture: document.getElementById("stat-texture"),
    originalImg: document.getElementById("original-img"),
    originalPlaceholder: document.getElementById("original-placeholder"),
    heatmapImg: document.getElementById("heatmap-img"),
    heatmapPlaceholder: document.getElementById("heatmap-placeholder"),
    payloadMeta: document.getElementById("payload-meta"),
    payloadPreview: document.getElementById("payload-preview"),
    iocBadges: document.getElementById("ioc-badges"),
    copyCommandBtn: document.getElementById("copy-command-btn"),
    forensicCommand: document.getElementById("forensic-command"),
    lightbox: document.getElementById("lightbox"),
    lightboxCaption: document.getElementById("lightbox-caption"),
    lightboxClose: document.getElementById("lightbox-close"),
    lightboxImg: document.getElementById("lightbox-img"),
  };

  let currentApiUrl = DEFAULT_API_URL;
  let activeCommandText = "";
  let currentTabId = null;
  let currentTabUrl = "";

  function normalizeApiUrl(raw) {
    const trimmed = (raw || "").trim().replace(/\/+$/, "");
    if (!trimmed) return null;
    try {
      const parsed = new URL(trimmed);
      if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
        return null;
      }
      return parsed.origin + parsed.pathname.replace(/\/+$/, "");
    } catch {
      return null;
    }
  }

  function showStatus(kind, message) {
    els.statusBanner.classList.remove("hidden", "is-loading", "is-error");
    if (kind === "loading") {
      els.statusBanner.classList.add("is-loading");
      els.statusSpinner.classList.remove("hidden");
    } else if (kind === "error") {
      els.statusBanner.classList.add("is-error");
      els.statusSpinner.classList.add("hidden");
    } else {
      els.statusSpinner.classList.add("hidden");
    }
    els.statusText.textContent = message;
  }

  function hideStatus() {
    els.statusBanner.classList.add("hidden");
    els.statusSpinner.classList.add("hidden");
    els.statusText.textContent = "";
  }

  function setHealthUi(state, label, title) {
    els.healthPill.classList.remove("is-checking", "is-online", "is-offline");
    els.healthPill.classList.add(`is-${state}`);
    els.healthLabel.textContent = label;
    els.healthPill.title = title || label;
  }

  async function checkHealth(apiUrl = currentApiUrl) {
    setHealthUi("checking", "Checking…", `GET ${apiUrl}/health`);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), HEALTH_TIMEOUT_MS);
    try {
      const resp = await fetch(`${apiUrl}/health`, {
        method: "GET",
        cache: "no-store",
        signal: controller.signal,
      });
      if (!resp.ok) {
        setHealthUi("offline", `HTTP ${resp.status}`, `Health check failed with HTTP ${resp.status}`);
        return false;
      }
      let payload = null;
      try {
        payload = await resp.json();
      } catch {
        payload = null;
      }
      const statusStr = payload?.status ? String(payload.status) : "ok";
      const detail = payload?.model ? `${statusStr} · ${payload.model}` : `Healthy (${statusStr})`;
      setHealthUi("online", "API Online", `${apiUrl}/health — ${detail}`);
      return true;
    } catch (err) {
      const reason = err?.name === "AbortError" ? "Timed out" : "Unreachable";
      setHealthUi("offline", "API Offline", `${apiUrl}/health — ${reason}`);
      return false;
    } finally {
      clearTimeout(timer);
    }
  }

  function dataUrlToBlob(dataUrl) {
    const commaIdx = dataUrl.indexOf(",");
    if (commaIdx < 0) throw new Error("Invalid data URL.");
    const header = dataUrl.slice(0, commaIdx);
    const body = dataUrl.slice(commaIdx + 1);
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

  function blobToDataUrl(blob) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onloadend = () => {
        if (typeof reader.result === "string") resolve(reader.result);
        else reject(new Error("Could not convert blob to preview URL."));
      };
      reader.onerror = () => reject(reader.error || new Error("FileReader failed."));
      reader.readAsDataURL(blob);
    });
  }

  function normalizeRiskAssessment(result) {
    const rawLevel = String(
      result?.risk_level ?? result?.riskLevel ?? result?.severity ?? result?.threat_level ?? ""
    )
      .trim()
      .toLowerCase();

    const candidates = [
      ["risk_score_pct", false],
      ["risk_percentage", false],
      ["risk_score", true],
      ["riskScore", true],
      ["stego_probability", true],
      ["probability", true],
      ["score", true],
    ];

    let riskScore = 0;
    for (const [key, allowUnit] of candidates) {
      const v = result?.[key];
      if (typeof v === "number" && Number.isFinite(v)) {
        if (allowUnit && v > 0 && v < 1) {
          riskScore = v * 100;
        } else if (allowUnit && v === 1 && rawLevel !== "low") {
          riskScore = 100;
        } else {
          riskScore = v;
        }
        break;
      }
    }
    riskScore = Math.max(0, Math.min(100, Number(riskScore.toFixed(1))));

    let riskLevel;
    if (rawLevel.startsWith("high") || rawLevel === "critical") {
      riskLevel = "High";
    } else if (rawLevel.startsWith("med") || rawLevel === "moderate") {
      riskLevel = "Medium";
    } else if (rawLevel.startsWith("low") || rawLevel === "clean" || rawLevel === "safe") {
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

  function pickFirst(sources, keys) {
    for (const src of sources) {
      if (!src || typeof src !== "object") continue;
      for (const key of keys) {
        const value = src[key];
        if (value !== undefined && value !== null && value !== "") {
          return { key, value };
        }
      }
    }
    return null;
  }

  function formatPercentMaybe(val) {
    if (typeof val !== "number" || !Number.isFinite(val)) return null;
    const pct = val > 0 && val <= 1 ? val * 100 : val;
    return `${Math.max(0, Math.min(100, pct)).toFixed(1)}%`;
  }

  function formatTileCoverageLine(result) {
    const directLine =
      (typeof result?.tile_coverage_line === "string" && result.tile_coverage_line) ||
      (typeof result?.tile_summary === "string" && result.tile_summary) ||
      (typeof result?.tile_coverage === "string" && result.tile_coverage);
    if (directLine && directLine.toLowerCase().includes("full-image scan")) {
      return directLine;
    }

    const tileObj =
      (result?.tile_coverage && typeof result.tile_coverage === "object" && result.tile_coverage) ||
      (result?.tiling && typeof result.tiling === "object" && result.tiling) ||
      (result?.tile_info && typeof result.tile_info === "object" && result.tile_info) ||
      (result?.tile_summary && typeof result.tile_summary === "object" && result.tile_summary) ||
      {};

    const sources = [tileObj, result];

    const countPick = pickFirst(sources, [
      "num_tiles",
      "tiles_scanned",
      "total_tiles",
      "tile_count",
      "count",
    ]);
    const tileSizePick = pickFirst(sources, ["tile_size", "patch_size"]);
    const coveragePick = pickFirst(sources, ["coverage_pct", "coverage", "coverage_percent"]);
    const gridPick = pickFirst(sources, ["grid", "tile_grid"]);

    let scanPart = "—";
    if (countPick) {
      const n = Number(countPick.value);
      const tileWord = n === 1 ? "tile" : "tiles";
      const extras = [];
      if (tileSizePick) {
        const sz = tileSizePick.value;
        extras.push(typeof sz === "number" ? `${sz}px` : String(sz));
      }
      if (gridPick) {
        extras.push(
          Array.isArray(gridPick.value) ? gridPick.value.join("×") : String(gridPick.value)
        );
      }
      if (coveragePick) {
        const cov = coveragePick.value;
        if (typeof cov === "number") {
          const pct = cov > 0 && cov <= 1 ? cov * 100 : cov;
          extras.push(`${Math.round(pct)}% cov`);
        } else {
          extras.push(String(cov));
        }
      }
      scanPart = `${Number.isFinite(n) ? n : countPick.value} ${tileWord}${
        extras.length ? ` (${extras.join(", ")})` : ""
      }`;
    }

    const hotObj =
      tileObj.hot_tile ||
      tileObj.hottest_tile ||
      tileObj.max_tile ||
      tileObj.top_tile ||
      result?.hot_tile ||
      result?.hottest_tile ||
      result?.max_tile ||
      result?.top_tile;

    let hotPart = "—";
    if (typeof hotObj === "string" && hotObj.trim()) {
      hotPart = hotObj.trim();
    } else if (hotObj && typeof hotObj === "object") {
      const bits = [];
      const idx = hotObj.index ?? hotObj.tile_index ?? hotObj.id;
      if (idx !== undefined && idx !== null) bits.push(`#${idx}`);

      if (hotObj.row !== undefined && hotObj.col !== undefined) {
        bits.push(`r${hotObj.row}c${hotObj.col}`);
      } else if (hotObj.x !== undefined && hotObj.y !== undefined) {
        bits.push(`(${hotObj.x},${hotObj.y})`);
      } else if (Array.isArray(hotObj.bbox) && hotObj.bbox.length >= 2) {
        bits.push(`(${hotObj.bbox[0]},${hotObj.bbox[1]})`);
      } else if (typeof hotObj.coords === "string") {
        bits.push(hotObj.coords);
      }

      const hScore =
        hotObj.score ?? hotObj.risk_score ?? hotObj.probability ?? hotObj.confidence;
      const formattedScore = formatPercentMaybe(hScore);
      if (formattedScore) bits.push(formattedScore);

      if (bits.length) hotPart = bits.join(" ");
    } else {
      const idxPick = pickFirst(sources, ["hot_tile_index", "max_tile_index"]);
      const coordPick = pickFirst(sources, ["hot_tile_coords", "hot_tile_bbox"]);
      const scorePick = pickFirst(sources, ["hot_tile_score", "max_tile_score"]);
      const bits = [];
      if (idxPick) bits.push(`#${idxPick.value}`);
      if (coordPick) {
        bits.push(
          Array.isArray(coordPick.value)
            ? `(${coordPick.value.slice(0, 2).join(",")})`
            : String(coordPick.value)
        );
      }
      if (scorePick) {
        const s = formatPercentMaybe(Number(scorePick.value));
        if (s) bits.push(s);
      }
      if (bits.length) hotPart = bits.join(" ");
    }

    return `Full-image scan: ${scanPart} · Hot tile: ${hotPart}`;
  }

  function formatStatValue(pick, mode) {
    if (!pick) return "—";
    const { key, value } = pick;
    if (typeof value === "string") return value;
    if (typeof value !== "number" || !Number.isFinite(value)) return "—";

    if (mode === "pvalue") {
      if (value > 0 && value < 0.0001) return "<0.0001";
      return value.toFixed(4);
    }
    if (mode === "rs") {
      if (key.includes("pct") || key.includes("percent") || value > 1) {
        return `${value.toFixed(1)}%`;
      }
      return value.toFixed(3);
    }
    if (mode === "texture") {
      if (Math.abs(value) >= 100) return Math.round(value).toString();
      if (Math.abs(value) >= 10) return value.toFixed(1);
      return value.toFixed(3);
    }
    // PoV parity
    if (key.includes("pct") || key.includes("percent")) {
      return `${value.toFixed(1)}%`;
    }
    return value.toFixed(3);
  }

  function extractForensicStats(result) {
    const sources = [
      result?.forensic_stats,
      result?.forensics,
      result?.statistical_features,
      result?.stats,
      result,
    ].filter((s) => s && typeof s === "object");

    let chiPick = pickFirst(sources, [
      "chi_sq_p",
      "chi_square_p",
      "chi2_p",
      "chi_sq_pvalue",
      "chi_square_pvalue",
      "chisq_p",
    ]);
    if (!chiPick) {
      const nestedChi = pickFirst(sources, ["chi_square", "chi_sq", "chi2"]);
      if (nestedChi && typeof nestedChi.value === "object") {
        chiPick = pickFirst([nestedChi.value], ["p_value", "p", "pvalue"]);
      } else if (nestedChi && typeof nestedChi.value === "number") {
        chiPick = nestedChi;
      }
    }

    const povPick = pickFirst(sources, [
      "pov_parity",
      "pov_ratio",
      "pov_score",
      "pov",
      "pairs_of_values",
    ]);

    let rsPick = pickFirst(sources, [
      "rs_est",
      "rs_estimate",
      "rs_rate",
      "rs_payload",
      "rs_bpp",
      "rs_pct",
      "rs",
    ]);
    if (rsPick && typeof rsPick.value === "object") {
      rsPick = pickFirst([rsPick.value], ["estimate", "rate", "payload", "value"]);
    }

    const texturePick = pickFirst(sources, [
      "texture",
      "texture_score",
      "texture_complexity",
      "noise_texture",
      "laplacian_var",
      "spatial_complexity",
    ]);

    return {
      chiSq: formatStatValue(chiPick, "pvalue"),
      pov: formatStatValue(povPick, "pov"),
      rs: formatStatValue(rsPick, "rs"),
      texture: formatStatValue(texturePick, "texture"),
    };
  }

  function extractIocs(result) {
    const raw =
      result?.iocs ??
      result?.ioc_list ??
      result?.extracted_iocs ??
      result?.indicators ??
      result?.payload?.iocs;

    const list = [];
    if (Array.isArray(raw)) {
      for (const item of raw) {
        if (typeof item === "string" && item.trim()) {
          list.push({ type: "IOC", value: item.trim() });
        } else if (item && typeof item === "object") {
          const val = item.value ?? item.indicator ?? item.match ?? item.text;
          if (val !== undefined && val !== null && String(val).trim()) {
            list.push({
              type: String(item.type ?? item.category ?? item.kind ?? "IOC").slice(0, 14),
              value: String(val).trim(),
            });
          }
        }
      }
    } else if (raw && typeof raw === "object") {
      for (const [category, entries] of Object.entries(raw)) {
        if (Array.isArray(entries)) {
          const label = category.replace(/s$/i, "").toUpperCase().slice(0, 12);
          for (const entry of entries) {
            if (typeof entry === "string" && entry.trim()) {
              list.push({ type: label, value: entry.trim() });
            } else if (entry && typeof entry === "object" && entry.value) {
              list.push({ type: label, value: String(entry.value).trim() });
            }
          }
        }
      }
    }
    return list;
  }

  function resolveImageSrc(raw, apiUrl) {
    if (!raw || typeof raw !== "string") return null;
    const trimmed = raw.trim();
    if (!trimmed) return null;

    if (
      trimmed.startsWith("data:image/") ||
      trimmed.startsWith("http://") ||
      trimmed.startsWith("https://") ||
      trimmed.startsWith("blob:")
    ) {
      return trimmed;
    }

    if (trimmed.startsWith("/")) {
      return `${apiUrl}${trimmed}`;
    }

    if (/^[a-z0-9._-]+\/[a-z0-9._/-]+\.(png|jpe?g|webp|bmp|gif)(\?.*)?$/i.test(trimmed)) {
      return `${apiUrl}/${trimmed}`;
    }

    // Raw base64 payload returned without data URI prefix.
    if (/^[A-Za-z0-9+/=\r\n]{64,}$/.test(trimmed)) {
      const compact = trimmed.replace(/\s+/g, "");
      let mime = "image/png";
      if (compact.startsWith("/9j/")) mime = "image/jpeg";
      else if (compact.startsWith("UklGR")) mime = "image/webp";
      else if (compact.startsWith("R0lGOD")) mime = "image/gif";
      return `data:${mime};base64,${compact}`;
    }

    return null;
  }

  function bindImagePane(imgEl, placeholderEl, src, fallbackText) {
    if (!src) {
      imgEl.removeAttribute("src");
      imgEl.classList.add("hidden");
      placeholderEl.textContent = fallbackText;
      placeholderEl.classList.remove("hidden");
      return;
    }
    imgEl.onload = () => {
      imgEl.classList.remove("hidden");
      placeholderEl.classList.add("hidden");
    };
    imgEl.onerror = () => {
      imgEl.classList.add("hidden");
      placeholderEl.textContent = fallbackText;
      placeholderEl.classList.remove("hidden");
    };
    imgEl.src = src;
  }

  function formatRelativeTime(timestamp) {
    if (!timestamp) return "";
    try {
      return new Date(timestamp).toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      });
    } catch {
      return "";
    }
  }

  function renderScanRecord(record) {
    if (!record) {
      els.resultsPanel.classList.add("hidden");
      hideStatus();
      return;
    }

    if (record.status === "loading") {
      showStatus("loading", `Analyzing ${record.filename || "image"} via StegShield…`);
      return;
    }

    if (record.status === "error") {
      showStatus("error", record.error || "Analysis failed.");
      return;
    }

    hideStatus();
    const result = record.result || {};
    const apiUrl = normalizeApiUrl(record.apiUrl) || currentApiUrl;
    const { riskScore, riskLevel } = record.normalized || normalizeRiskAssessment(result);
    const levelClass = `level-${riskLevel.toLowerCase()}`;

    // Header meta
    els.resultSourceBadge.textContent = record.sourceType || "scan";
    els.resultFilename.textContent = record.filename || "image";
    els.resultFilename.title = record.sourceUrl || record.filename || "";
    els.resultTimestamp.textContent = formatRelativeTime(record.timestamp);

    // Risk score + calibrated meter + risk level badge
    els.riskScoreValue.textContent = `${riskScore.toFixed(1)}%`;
    els.riskLevelBadge.textContent = riskLevel;
    els.riskLevelBadge.className = `risk-badge ${levelClass}`;
    els.riskMeterFill.className = `meter-fill ${levelClass}`;
    els.riskMeterFill.style.width = `${riskScore}%`;
    els.riskMeterTrack.setAttribute("aria-valuenow", String(Math.round(riskScore)));

    // Predicted Embedding Family + compact tile-coverage line
    const familyPick = pickFirst(
      [result, result?.classification, result?.embedding],
      ["predicted_family", "embedding_family", "stego_family", "family", "predicted_class"]
    );
    els.embeddingFamily.textContent = familyPick ? String(familyPick.value) : "Unknown";

    const confPick = pickFirst(
      [result, result?.classification, result?.embedding],
      ["family_confidence", "embedding_confidence", "confidence"]
    );
    const confStr = confPick ? formatPercentMaybe(Number(confPick.value)) : null;
    if (confStr) {
      els.familyConfidence.textContent = confStr;
      els.familyConfidence.classList.remove("hidden");
    } else {
      els.familyConfidence.classList.add("hidden");
    }

    els.tileCoverageLine.textContent = formatTileCoverageLine(result);

    // Compact Forensic Stats strip
    const stats = extractForensicStats(result);
    els.statChisq.textContent = stats.chiSq;
    els.statPov.textContent = stats.pov;
    els.statRs.textContent = stats.rs;
    els.statTexture.textContent = stats.texture;

    // Original vs. Grad-CAM Heatmap side-by-side
    const originalRaw =
      record.originalPreview ||
      result?.original_image ||
      result?.original_url ||
      result?.original_base64 ||
      result?.image_preview ||
      (/^https?:\/\//i.test(record.sourceUrl || "") ? record.sourceUrl : null);

    const heatmapRaw =
      result?.gradcam_heatmap ||
      result?.heatmap_base64 ||
      result?.gradcam_base64 ||
      result?.heatmap_url ||
      result?.gradcam_url ||
      result?.heatmap ||
      result?.gradcam ||
      result?.explainability?.heatmap_base64 ||
      result?.explainability?.heatmap_url ||
      result?.explainability?.gradcam ||
      result?.xai?.heatmap;

    bindImagePane(
      els.originalImg,
      els.originalPlaceholder,
      resolveImageSrc(originalRaw, apiUrl),
      "Original unavailable"
    );
    bindImagePane(
      els.heatmapImg,
      els.heatmapPlaceholder,
      resolveImageSrc(heatmapRaw, apiUrl),
      "Heatmap unavailable"
    );

    // Extracted Payload Preview + IOC badges
    let payloadText = "";
    const rawPayload =
      result?.payload_preview ??
      result?.extracted_payload ??
      result?.lsb_preview ??
      result?.extracted_text ??
      result?.strings_preview ??
      result?.payload;
    if (typeof rawPayload === "string") {
      payloadText = rawPayload;
    } else if (rawPayload && typeof rawPayload === "object") {
      payloadText = String(
        rawPayload.preview_text ||
        rawPayload.preview ||
        rawPayload.text ||
        rawPayload.snippet ||
        rawPayload.note ||
        ""
      );
    }

    const payloadBytes =
      result?.payload_bytes ?? result?.payload_length ?? rawPayload?.char_length ?? result?.payload?.byte_length;
    const payloadMethod = result?.payload_method ?? rawPayload?.method ?? result?.payload?.method;
    const metaBits = [];
    if (payloadMethod) metaBits.push(String(payloadMethod));
    if (typeof payloadBytes === "number" && payloadBytes > 0) metaBits.push(`${payloadBytes} B`);
    els.payloadMeta.textContent = metaBits.join(" · ");

    if (payloadText.trim()) {
      els.payloadPreview.textContent = payloadText;
      els.payloadPreview.classList.remove("is-empty");
    } else {
      els.payloadPreview.textContent = "No printable payload extracted.";
      els.payloadPreview.classList.add("is-empty");
    }

    els.iocBadges.textContent = "";
    const iocs = extractIocs(result);
    if (iocs.length === 0) {
      const none = document.createElement("span");
      none.className = "ioc-none";
      none.textContent = "No IOCs detected";
      els.iocBadges.appendChild(none);
    } else {
      for (const ioc of iocs) {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "ioc-badge";
        chip.title = `Click to copy ${ioc.type}: ${ioc.value}`;

        const typeEl = document.createElement("span");
        typeEl.className = "ioc-type";
        typeEl.textContent = ioc.type;

        const valEl = document.createElement("span");
        valEl.className = "ioc-val";
        valEl.textContent = ioc.value;

        chip.appendChild(typeEl);
        chip.appendChild(valEl);
        chip.addEventListener("click", async () => {
          try {
            await navigator.clipboard.writeText(ioc.value);
            const prev = typeEl.textContent;
            typeEl.textContent = "COPIED";
            setTimeout(() => {
              typeEl.textContent = prev;
            }, 1100);
          } catch {
            // Clipboard unavailable.
          }
        });
        els.iocBadges.appendChild(chip);
      }
    }

    // Recommended Forensic Command
    const cmdPick = pickFirst(
      [result, result?.extractor_recommendation, result?.remediation, result?.forensics],
      [
        "extractor_recommendation",
        "recommended_command",
        "forensic_command",
        "recommended_forensic_command",
        "cli_command",
        "next_step_command",
        "command",
      ]
    );
    const rawCmd = cmdPick ? cmdPick.value : null;
    let suppressedReason = "";
    if (rawCmd && typeof rawCmd === "object") {
      if (rawCmd.suppressed) {
        activeCommandText = "";
        suppressedReason = rawCmd.reason ? String(rawCmd.reason).trim() : "";
      } else {
        activeCommandText = String(
          rawCmd.command ||
          rawCmd.cli_command ||
          (Array.isArray(rawCmd.commands) ? rawCmd.commands.join(" && ") : "")
        ).trim();
      }
    } else {
      activeCommandText = rawCmd ? String(rawCmd).trim() : "";
    }
    els.forensicCommand.textContent =
      activeCommandText || suppressedReason || "No forensic command suggested.";
    els.forensicCommand.classList.toggle("is-empty", !activeCommandText);
    els.copyCommandBtn.disabled = !activeCommandText;

    els.resultsPanel.classList.remove("hidden");
  }

  async function saveLastScanSafely(record) {
    try {
      await chrome.storage.local.set({ lastScan: record });
    } catch {
      const compact = {
        ...record,
        originalPreview:
          typeof record.sourceUrl === "string" && /^https?:\/\//i.test(record.sourceUrl)
            ? record.sourceUrl
            : null,
      };
      try {
        await chrome.storage.local.set({ lastScan: compact });
      } catch {
        // Ignore storage errors after rendering locally.
      }
    }
  }

  async function notifyBadge(level) {
    try {
      await chrome.runtime.sendMessage({ type: "UPDATE_BADGE", level });
    } catch {
      // Service worker wakeup fallback is non-fatal.
    }
  }

  async function analyzeBlob({ blob, filename, sourceType, sourceUrl, pageUrl, originalPreview }) {
    showStatus("loading", `Analyzing ${filename} via ${currentApiUrl}/analyze…`);
    await notifyBadge("Loading");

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
    const timer = setTimeout(() => controller.abort(), ANALYZE_TIMEOUT_MS);

    try {
      const response = await fetch(`${currentApiUrl}/analyze`, {
        method: "POST",
        body: formData,
        signal: controller.signal,
      });
      const rawText = await response.text();
      let data = null;
      try {
        data = rawText ? JSON.parse(rawText) : null;
      } catch {
        data = null;
      }

      if (!response.ok) {
        const detail = data?.detail || data?.error || data?.message || rawText.slice(0, 180);
        throw new Error(`API HTTP ${response.status}${detail ? `: ${detail}` : ""}`);
      }
      if (!data || typeof data !== "object") {
        throw new Error("StegShield API returned non-JSON data.");
      }

      const normalized = normalizeRiskAssessment(data);
      let storedPreview = originalPreview;
      if (!storedPreview && blob.size <= 1_400_000) {
        try {
          storedPreview = await blobToDataUrl(blob);
        } catch {
          storedPreview = null;
        }
      }
      if (storedPreview && storedPreview.length > MAX_STORED_PREVIEW_CHARS) {
        storedPreview = /^https?:\/\//i.test(sourceUrl || "") ? sourceUrl : null;
      }

      const record = {
        id: `scan-${Date.now()}`,
        timestamp: Date.now(),
        status: "success",
        error: null,
        sourceType,
        sourceUrl: safeSourceUrl,
        pageUrl: pageUrl || "",
        filename,
        originalPreview: storedPreview,
        apiUrl: currentApiUrl,
        result: data,
        normalized,
      };

      renderScanRecord(record);
      await saveLastScanSafely(record);
      await notifyBadge(normalized.riskLevel);
      setHealthUi("online", "API Online", `${currentApiUrl}/health — Active`);
    } catch (err) {
      const msg =
        err?.name === "AbortError"
          ? "Analysis timed out after 60s."
          : err?.message || "Failed to contact StegShield API.";
      showStatus("error", msg);
      await notifyBadge("Error");
    } finally {
      clearTimeout(timer);
    }
  }

  async function handleFileUpload(file) {
    if (!file) return;
    const isImage =
      (file.type && file.type.startsWith("image/")) ||
      /\.(png|jpe?g|webp|bmp|gif|tiff?|avif)$/i.test(file.name || "");
    if (!isImage) {
      showStatus("error", "Please select a valid raster image file (PNG, JPEG, WebP, BMP).");
      return;
    }

    let previewUrl = null;
    if (file.size <= 1_400_000) {
      try {
        previewUrl = await blobToDataUrl(file);
      } catch {
        previewUrl = null;
      }
    }

    await analyzeBlob({
      blob: file,
      filename: file.name || "uploaded-image.png",
      sourceType: "upload",
      sourceUrl: "",
      pageUrl: "",
      originalPreview: previewUrl,
    });
  }

  async function sendTabMessageWithInjection(tabId, message) {
    try {
      return await chrome.tabs.sendMessage(tabId, message);
    } catch {
      await chrome.scripting.executeScript({
        target: { tabId },
        files: ["content.js"],
      });
      return await chrome.tabs.sendMessage(tabId, message);
    }
  }

  async function scanGalleryItem(item, cardEl) {
    const cards = els.thumbnailGallery.querySelectorAll(".thumb-card");
    for (const c of cards) c.classList.remove("is-selected");
    if (cardEl) cardEl.classList.add("is-selected");

    showStatus("loading", `Preparing ${item.filename || "image"}…`);

    try {
      let blob = null;
      let originalPreview = item.previewUrl || null;

      if (item.dataUrl) {
        // Exact bytes preserved for blob: and data: images, or PNG snapshot for <canvas>.
        blob = dataUrlToBlob(item.dataUrl);
        originalPreview = item.dataUrl;
      } else if (item.src && /^https?:\/\//i.test(item.src)) {
        try {
          const resp = await fetch(item.src);
          if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
          blob = await resp.blob();
          if (!blob.size) throw new Error("Empty image response");
        } catch {
          if (typeof currentTabId === "number") {
            const captured = await sendTabMessageWithInjection(currentTabId, {
              type: "CAPTURE_IMAGE_BY_SRC",
              srcUrl: item.src,
            });
            if (!captured || !captured.ok || !captured.dataUrl) {
              throw new Error(captured?.error || "Unable to capture page image.");
            }
            blob = dataUrlToBlob(captured.dataUrl);
            originalPreview = captured.dataUrl;
          } else {
            throw new Error("Could not fetch selected image.");
          }
        }
      } else {
        throw new Error("Selected gallery item has no readable image source.");
      }

      await analyzeBlob({
        blob,
        filename: item.filename || "page-image.png",
        sourceType: item.sourceType || "page_image",
        sourceUrl: item.src || "",
        pageUrl: currentTabUrl,
        originalPreview,
      });
    } catch (err) {
      showStatus("error", err?.message || "Failed to scan selected page image.");
    }
  }

  function renderThumbnailGallery(images) {
    els.thumbnailGallery.textContent = "";
    if (!images || images.length === 0) {
      els.gallerySection.classList.add("hidden");
      return;
    }

    els.galleryCount.textContent = `Page Images (${images.length} · click to scan)`;

    for (const item of images) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "thumb-card";
      card.setAttribute("role", "listitem");
      card.title = `${item.alt || item.filename} (${item.width}×${item.height})${
        item.exactBytes ? " · exact bytes" : ""
      }`;

      const media = document.createElement("div");
      media.className = "thumb-media";

      const img = document.createElement("img");
      img.alt = item.alt || item.filename || "Page image";
      const safeSrc = resolveImageSrc(item.previewUrl || item.src, currentApiUrl);
      if (safeSrc) img.src = safeSrc;
      media.appendChild(img);

      const kindTag = document.createElement("span");
      kindTag.className = `thumb-kind${item.kind === "blob" ? " is-blob" : ""}`;
      kindTag.textContent =
        item.kind === "blob"
          ? "BLOB"
          : item.kind === "canvas"
          ? "CANVAS"
          : item.kind === "data"
          ? "DATA"
          : "IMG";
      media.appendChild(kindTag);

      const meta = document.createElement("div");
      meta.className = "thumb-meta";
      meta.textContent = `${item.width}×${item.height}`;

      card.appendChild(media);
      card.appendChild(meta);
      card.addEventListener("click", () => scanGalleryItem(item, card));
      els.thumbnailGallery.appendChild(card);
    }

    els.gallerySection.classList.remove("hidden");
  }

  async function handleScanPageImages() {
    els.scanPageBtn.disabled = true;
    els.pageScanStatus.textContent = "Scanning active tab…";
    hideStatus();

    try {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (!tab || typeof tab.id !== "number") {
        throw new Error("No active browser tab found.");
      }
      currentTabId = tab.id;
      currentTabUrl = tab.url || "";

      if (
        !currentTabUrl ||
        /^(chrome|chrome-extension|edge|about|devtools|view-source):/i.test(currentTabUrl)
      ) {
        throw new Error("Cannot extract images on browser-internal pages.");
      }

      const response = await sendTabMessageWithInjection(tab.id, {
        type: "EXTRACT_PAGE_IMAGES",
      });

      if (!response || !response.ok) {
        throw new Error(response?.error || "Failed to extract page images.");
      }

      const images = Array.isArray(response.images) ? response.images : [];
      if (images.length === 0) {
        els.pageScanStatus.textContent = "No visible images ≥ 256×256 found";
        els.gallerySection.classList.add("hidden");
        return;
      }

      const blobCount = images.filter((i) => i.kind === "blob").length;
      els.pageScanStatus.textContent = blobCount
        ? `Found ${images.length} images (${blobCount} blob)`
        : `Found ${images.length} image${images.length === 1 ? "" : "s"}`;

      renderThumbnailGallery(images);
    } catch (err) {
      els.pageScanStatus.textContent = err?.message || "Could not scan this page";
      els.gallerySection.classList.add("hidden");
    } finally {
      els.scanPageBtn.disabled = false;
    }
  }

  async function handleSaveApiUrl() {
    const normalized = normalizeApiUrl(els.apiUrlInput.value);
    if (!normalized) {
      showStatus("error", "Enter a valid http:// or https:// FastAPI endpoint URL.");
      return;
    }
    currentApiUrl = normalized;
    els.apiUrlInput.value = normalized;
    await chrome.storage.local.set({ apiUrl: normalized });
    hideStatus();

    const prevText = els.saveApiUrlBtn.textContent;
    els.saveApiUrlBtn.textContent = "Saved";
    setTimeout(() => {
      els.saveApiUrlBtn.textContent = prevText;
    }, 1100);

    await checkHealth(normalized);
  }

  function openLightbox(src, caption) {
    if (!src) return;
    els.lightboxImg.src = src;
    els.lightboxCaption.textContent = caption;
    els.lightbox.classList.remove("hidden");
  }

  function closeLightbox() {
    els.lightbox.classList.add("hidden");
    els.lightboxImg.removeAttribute("src");
  }

  function wireEvents() {
    els.saveApiUrlBtn.addEventListener("click", handleSaveApiUrl);
    els.apiUrlInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        handleSaveApiUrl();
      }
    });

    els.healthPill.addEventListener("click", () => checkHealth(currentApiUrl));

    els.openDashboardBtn.addEventListener("click", () => {
      chrome.tabs.create({ url: `${currentApiUrl}/dashboard` });
    });

    // Drag-and-drop & file picker
    els.dropZone.addEventListener("click", () => els.fileInput.click());
    els.dropZone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        els.fileInput.click();
      }
    });
    els.fileInput.addEventListener("change", () => {
      const file = els.fileInput.files && els.fileInput.files[0];
      els.fileInput.value = "";
      if (file) handleFileUpload(file);
    });

    for (const eventName of ["dragenter", "dragover"]) {
      els.dropZone.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        els.dropZone.classList.add("is-dragover");
      });
    }
    for (const eventName of ["dragleave", "drop"]) {
      els.dropZone.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        els.dropZone.classList.remove("is-dragover");
      });
    }
    els.dropZone.addEventListener("drop", (e) => {
      const file = e.dataTransfer?.files?.[0];
      if (file) handleFileUpload(file);
    });

    els.scanPageBtn.addEventListener("click", handleScanPageImages);
    els.closeGalleryBtn.addEventListener("click", () => {
      els.gallerySection.classList.add("hidden");
    });

    els.clearResultBtn.addEventListener("click", async () => {
      await chrome.storage.local.remove("lastScan");
      renderScanRecord(null);
    });

    els.copyCommandBtn.addEventListener("click", async () => {
      if (!activeCommandText) return;
      try {
        await navigator.clipboard.writeText(activeCommandText);
        els.copyCommandBtn.textContent = "Copied";
        setTimeout(() => {
          els.copyCommandBtn.textContent = "Copy";
        }, 1200);
      } catch {
        showStatus("error", "Clipboard write failed.");
      }
    });

    els.originalImg.addEventListener("click", () => {
      if (!els.originalImg.classList.contains("hidden")) {
        openLightbox(els.originalImg.src, "Original Image");
      }
    });
    els.heatmapImg.addEventListener("click", () => {
      if (!els.heatmapImg.classList.contains("hidden")) {
        openLightbox(els.heatmapImg.src, "Grad-CAM Heatmap");
      }
    });
    els.lightboxClose.addEventListener("click", closeLightbox);
    els.lightbox.addEventListener("click", (e) => {
      if (e.target === els.lightbox) closeLightbox();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !els.lightbox.classList.contains("hidden")) {
        closeLightbox();
      }
    });

    // Live-sync background context menu scan results while popup is open.
    chrome.storage.onChanged.addListener((changes, areaName) => {
      if (areaName !== "local") return;
      if (changes.lastScan) {
        renderScanRecord(changes.lastScan.newValue || null);
      }
      if (changes.apiUrl && changes.apiUrl.newValue) {
        const updated = normalizeApiUrl(changes.apiUrl.newValue);
        if (updated && updated !== currentApiUrl) {
          currentApiUrl = updated;
          els.apiUrlInput.value = updated;
          checkHealth(updated);
        }
      }
    });
  }

  async function init() {
    wireEvents();
    const stored = await chrome.storage.local.get({
      apiUrl: DEFAULT_API_URL,
      lastScan: null,
    });
    currentApiUrl = normalizeApiUrl(stored.apiUrl) || DEFAULT_API_URL;
    els.apiUrlInput.value = currentApiUrl;

    if (stored.lastScan) {
      renderScanRecord(stored.lastScan);
    }
    await checkHealth(currentApiUrl);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
