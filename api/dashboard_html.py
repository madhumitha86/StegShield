"""Standalone white/#F8F9FA StegShield Forensic Dashboard HTML."""

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>StegShield — Forensic Triage Dashboard</title>
  <meta name="description" content="StegShield forensic steganalysis dashboard for live triage, inspector views, PSNR trap analysis, texture tier evaluation, and cover-source mismatch stress tests." />
  <style>
    :root {
      --bg: #F8F9FA;
      --surface: #FFFFFF;
      --surface-subtle: #F1F3F5;
      --surface-hover: #F8FAFC;
      --border: #E2E6EA;
      --border-strong: #CBD2D9;
      --text: #111827;
      --text-secondary: #4B5563;
      --text-muted: #6B7280;
      --accent: #1D4ED8;
      --accent-hover: #1E40AF;
      --accent-soft: #EFF6FF;
      --accent-border: #BFDBFE;
      --low-text: #047857;
      --low-bg: #ECFDF5;
      --low-border: #A7F3D0;
      --low-bar: #10B981;
      --med-text: #B45309;
      --med-bg: #FFFBEB;
      --med-border: #FDE68A;
      --med-bar: #F59E0B;
      --high-text: #B91C1C;
      --high-bg: #FEF2F2;
      --high-border: #FECACA;
      --high-bar: #EF4444;
      --blob-text: #3730A3;
      --blob-bg: #EEF2FF;
      --blob-border: #C7D2FE;
      --payload-text: #0F766E;
      --payload-bg: #F0FDFA;
      --payload-border: #99F6E4;
      --shadow-sm: 0 1px 2px rgba(17, 24, 39, 0.04);
      --shadow-md: 0 4px 12px rgba(17, 24, 39, 0.07);
      --shadow-lg: 0 18px 40px rgba(17, 24, 39, 0.16);
      --radius-sm: 6px;
      --radius-md: 10px;
      --radius-lg: 14px;
      --font-sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    }

    *, *::before, *::after {
      box-sizing: border-box;
    }

    html, body {
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--font-sans);
      font-size: 14px;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
      min-height: 100vh;
    }

    a {
      color: inherit;
      text-decoration: none;
    }

    button, input, select {
      font-family: inherit;
      font-size: inherit;
    }

    button:focus-visible,
    a:focus-visible,
    input:focus-visible,
    select:focus-visible {
      outline: 2px solid var(--accent);
      outline-offset: 2px;
    }

    /* Top Navigation */
    .topbar {
      position: sticky;
      top: 0;
      z-index: 40;
      background: rgba(255, 255, 255, 0.96);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
    }

    .topbar-inner {
      max-width: 1400px;
      margin: 0 auto;
      padding: 0 24px;
      height: 60px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 20px;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 700;
      font-size: 16px;
      letter-spacing: -0.02em;
      color: var(--text);
      white-space: nowrap;
    }

    .brand-mark {
      width: 32px;
      height: 32px;
      border-radius: 8px;
      background: var(--accent);
      color: #FFFFFF;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
      box-shadow: 0 1px 2px rgba(29, 78, 216, 0.25);
    }

    .brand-sub {
      font-weight: 500;
      font-size: 12px;
      color: var(--text-muted);
      padding-left: 10px;
      border-left: 1px solid var(--border);
    }

    .topnav {
      display: flex;
      align-items: center;
      gap: 4px;
      flex-wrap: wrap;
    }

    .nav-link {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 7px 12px;
      border-radius: var(--radius-sm);
      font-size: 13px;
      font-weight: 500;
      color: var(--text-secondary);
      transition: background 140ms ease, color 140ms ease;
    }

    .nav-link:hover {
      background: var(--surface-subtle);
      color: var(--text);
    }

    .nav-link.active {
      background: var(--accent-soft);
      color: var(--accent);
      font-weight: 600;
    }

    .nav-link.download-link {
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      margin-left: 6px;
    }

    .nav-link.download-link:hover {
      border-color: var(--border-strong);
      background: var(--surface-subtle);
    }

    /* Main Container */
    .container {
      max-width: 1400px;
      margin: 0 auto;
      padding: 24px 24px 48px;
    }

    .page-header {
      display: flex;
      align-items: flex-end;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 18px;
      flex-wrap: wrap;
    }

    .page-title {
      margin: 0;
      font-size: 22px;
      font-weight: 700;
      letter-spacing: -0.02em;
      color: var(--text);
    }

    .page-subtitle {
      margin: 4px 0 0;
      font-size: 13px;
      color: var(--text-secondary);
    }

    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 5px 11px;
      border-radius: 999px;
      background: var(--surface);
      border: 1px solid var(--border);
      font-size: 12px;
      color: var(--text-secondary);
      white-space: nowrap;
    }

    .status-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #9CA3AF;
    }

    .status-dot.online { background: #10B981; }
    .status-dot.error { background: #EF4444; }

    /* Tabs */
    .tabs {
      display: flex;
      gap: 2px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 22px;
      overflow-x: auto;
      scrollbar-width: thin;
    }

    .tab-btn {
      appearance: none;
      background: transparent;
      border: none;
      border-bottom: 2px solid transparent;
      padding: 11px 16px;
      font-size: 13.5px;
      font-weight: 500;
      color: var(--text-secondary);
      cursor: pointer;
      white-space: nowrap;
      display: inline-flex;
      align-items: center;
      gap: 8px;
      transition: color 140ms ease, border-color 140ms ease, background 140ms ease;
    }

    .tab-btn:hover {
      color: var(--text);
      background: rgba(17, 24, 39, 0.02);
    }

    .tab-btn[aria-selected="true"] {
      color: var(--accent);
      font-weight: 600;
      border-bottom-color: var(--accent);
    }

    .tab-tag {
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 600;
      padding: 1px 6px;
      border-radius: 4px;
      background: var(--surface-subtle);
      color: var(--text-secondary);
    }

    .tab-btn[aria-selected="true"] .tab-tag {
      background: var(--accent-soft);
      color: var(--accent);
    }

    .tab-panel {
      display: none;
    }

    .tab-panel.active {
      display: block;
    }

    /* KPI Row */
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }

    .kpi-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 16px 18px;
      box-shadow: var(--shadow-sm);
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    .kpi-label {
      font-size: 12px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--text-muted);
      display: flex;
      align-items: center;
      justify-content: space-between;
    }

    .kpi-value {
      font-size: 28px;
      font-weight: 700;
      letter-spacing: -0.02em;
      font-variant-numeric: tabular-nums;
      color: var(--text);
      line-height: 1.1;
    }

    .kpi-meta {
      font-size: 12px;
      color: var(--text-secondary);
    }

    .kpi-risk-split {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }

    .risk-count-chip {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 4px 9px;
      border-radius: 6px;
      font-size: 12.5px;
      font-weight: 600;
      font-variant-numeric: tabular-nums;
      border: 1px solid transparent;
    }

    .risk-count-chip.high {
      background: var(--high-bg);
      color: var(--high-text);
      border-color: var(--high-border);
    }

    .risk-count-chip.medium {
      background: var(--med-bg);
      color: var(--med-text);
      border-color: var(--med-border);
    }

    .risk-count-chip.low {
      background: var(--low-bg);
      color: var(--low-text);
      border-color: var(--low-border);
    }

    /* Filter Toolbar */
    .toolbar {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 12px 14px;
      margin-bottom: 18px;
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
      box-shadow: var(--shadow-sm);
    }

    .filter-group {
      display: flex;
      align-items: center;
      gap: 6px;
    }

    .filter-label {
      font-size: 12px;
      font-weight: 600;
      color: var(--text-muted);
      white-space: nowrap;
    }

    .control {
      height: 36px;
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      background: var(--surface);
      color: var(--text);
      padding: 0 10px;
      font-size: 13px;
      transition: border-color 140ms ease, box-shadow 140ms ease;
    }

    .control:hover {
      border-color: var(--border-strong);
    }

    .control:focus {
      border-color: var(--accent);
      outline: none;
      box-shadow: 0 0 0 3px rgba(29, 78, 216, 0.12);
    }

    .search-wrap {
      position: relative;
      flex: 1 1 240px;
      min-width: 200px;
    }

    .search-wrap input {
      width: 100%;
      padding-left: 32px;
    }

    .search-icon {
      position: absolute;
      left: 10px;
      top: 50%;
      transform: translateY(-50%);
      color: var(--text-muted);
      pointer-events: none;
    }

    .toolbar-actions {
      display: flex;
      align-items: center;
      gap: 8px;
      margin-left: auto;
    }

    /* Buttons */
    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      height: 36px;
      padding: 0 13px;
      border-radius: var(--radius-sm);
      font-size: 13px;
      font-weight: 500;
      cursor: pointer;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      transition: background 140ms ease, border-color 140ms ease, color 140ms ease;
      white-space: nowrap;
    }

    .btn:hover {
      background: var(--surface-subtle);
      border-color: var(--border-strong);
    }

    .btn:disabled {
      opacity: 0.55;
      cursor: not-allowed;
    }

    .btn-primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #FFFFFF;
    }

    .btn-primary:hover {
      background: var(--accent-hover);
      border-color: var(--accent-hover);
    }

    .btn-danger {
      background: var(--surface);
      border-color: var(--high-border);
      color: var(--high-text);
    }

    .btn-danger:hover {
      background: var(--high-bg);
      border-color: #FCA5A5;
    }

    .btn-sm {
      height: 28px;
      padding: 0 9px;
      font-size: 12px;
    }

    /* Error / Info Banner */
    .banner {
      display: none;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 11px 14px;
      border-radius: var(--radius-md);
      margin-bottom: 16px;
      font-size: 13px;
      border: 1px solid var(--border);
      background: var(--surface);
    }

    .banner.visible { display: flex; }
    .banner.error {
      background: var(--high-bg);
      border-color: var(--high-border);
      color: var(--high-text);
    }

    /* Scan Cards Grid */
    .scan-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 16px;
    }

    .scan-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      overflow: hidden;
      cursor: pointer;
      display: flex;
      flex-direction: column;
      text-align: left;
      padding: 0;
      width: 100%;
      box-shadow: var(--shadow-sm);
      transition: transform 140ms ease, box-shadow 140ms ease, border-color 140ms ease;
    }

    .scan-card:hover {
      transform: translateY(-1px);
      box-shadow: var(--shadow-md);
      border-color: var(--border-strong);
    }

    .scan-thumb {
      position: relative;
      height: 176px;
      background:
        repeating-conic-gradient(#F1F3F5 0% 25%, #FFFFFF 0% 50%) 50% / 16px 16px;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
    }

    .scan-thumb img {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
    }

    .scan-thumb-placeholder {
      font-size: 12px;
      color: var(--text-muted);
      font-family: var(--font-mono);
    }

    .thumb-badges {
      position: absolute;
      top: 10px;
      left: 10px;
      right: 10px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      pointer-events: none;
    }

    .thumb-badges-right {
      display: flex;
      align-items: center;
      gap: 5px;
    }

    .badge {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.01em;
      border: 1px solid transparent;
      white-space: nowrap;
      line-height: 1.5;
    }

    .badge-high { background: var(--high-bg); color: var(--high-text); border-color: var(--high-border); }
    .badge-medium { background: var(--med-bg); color: var(--med-text); border-color: var(--med-border); }
    .badge-low { background: var(--low-bg); color: var(--low-text); border-color: var(--low-border); }

    .badge-blob {
      font-family: var(--font-mono);
      background: var(--blob-bg);
      color: var(--blob-text);
      border-color: var(--blob-border);
    }

    .badge-payload {
      background: var(--payload-bg);
      color: var(--payload-text);
      border-color: var(--payload-border);
    }

    .badge-neutral {
      background: var(--surface-subtle);
      color: var(--text-secondary);
      border-color: var(--border);
    }

    .scan-body {
      padding: 13px 14px 14px;
      display: flex;
      flex-direction: column;
      gap: 9px;
      flex: 1;
    }

    .scan-title-row {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 8px;
    }

    .scan-filename {
      font-weight: 600;
      font-size: 13.5px;
      color: var(--text);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      min-width: 0;
    }

    .scan-score {
      font-family: var(--font-mono);
      font-weight: 700;
      font-size: 13px;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }

    .scan-score.high { color: var(--high-text); }
    .scan-score.medium { color: var(--med-text); }
    .scan-score.low { color: var(--low-text); }

    .scan-tags {
      display: flex;
      align-items: center;
      gap: 6px;
      flex-wrap: wrap;
    }

    .scan-meta-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 6px 10px;
      padding-top: 8px;
      border-top: 1px solid var(--border);
      font-size: 12px;
      color: var(--text-secondary);
      margin-top: auto;
    }

    .scan-meta-item {
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .mono {
      font-family: var(--font-mono);
    }

    /* Empty State */
    .empty-state {
      background: var(--surface);
      border: 1px dashed var(--border-strong);
      border-radius: var(--radius-lg);
      padding: 48px 24px;
      text-align: center;
      color: var(--text-secondary);
    }

    .empty-state h3 {
      margin: 12px 0 6px;
      font-size: 16px;
      color: var(--text);
    }

    .empty-state p {
      margin: 0 auto;
      max-width: 480px;
      font-size: 13px;
      color: var(--text-muted);
    }

    /* Benchmark Tabs (Gap 4, 2, 5) */
    .callout {
      display: flex;
      gap: 14px;
      align-items: flex-start;
      background: var(--accent-soft);
      border: 1px solid var(--accent-border);
      border-radius: var(--radius-md);
      padding: 15px 18px;
      margin-bottom: 18px;
      color: #1E3A8A;
    }

    .callout-icon {
      width: 20px;
      height: 20px;
      margin-top: 2px;
      flex-shrink: 0;
      color: var(--accent);
    }

    .callout h3 {
      margin: 0 0 4px;
      font-size: 14.5px;
      font-weight: 700;
      color: #1E3A8A;
    }

    .callout p {
      margin: 0;
      font-size: 13px;
      line-height: 1.55;
      color: #1E40AF;
    }

    .section-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      box-shadow: var(--shadow-sm);
      overflow: hidden;
      margin-bottom: 18px;
    }

    .section-header {
      padding: 14px 18px;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }

    .section-header h3 {
      margin: 0;
      font-size: 14.5px;
      font-weight: 600;
      color: var(--text);
    }

    .section-header span {
      font-size: 12px;
      color: var(--text-muted);
    }

    .plot-frame {
      padding: 16px;
      background: #FFFFFF;
      display: flex;
      align-items: center;
      justify-content: center;
      min-height: 280px;
    }

    .plot-frame img {
      max-width: 100%;
      max-height: 460px;
      width: auto;
      height: auto;
      object-fit: contain;
      display: block;
      border-radius: var(--radius-sm);
    }

    .plot-missing {
      display: none;
      text-align: center;
      padding: 36px 20px;
      color: var(--text-muted);
      font-size: 13px;
      background: var(--bg);
      border: 1px dashed var(--border-strong);
      border-radius: var(--radius-sm);
      width: 100%;
    }

    .plot-missing.visible { display: block; }

    /* Tables */
    .table-wrap {
      width: 100%;
      overflow-x: auto;
    }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      min-width: 680px;
    }

    thead th {
      text-align: left;
      font-size: 11.5px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--text-muted);
      background: var(--bg);
      padding: 11px 16px;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }

    tbody td {
      padding: 12px 16px;
      border-bottom: 1px solid var(--border);
      color: var(--text);
      font-variant-numeric: tabular-nums;
      vertical-align: middle;
    }

    tbody tr:last-child td {
      border-bottom: none;
    }

    tbody tr:hover {
      background: var(--surface-hover);
    }

    th.highlight-col,
    td.highlight-col {
      background: rgba(239, 246, 255, 0.55);
    }

    td.highlight-col {
      font-weight: 600;
      color: var(--accent-hover);
    }

    .table-note {
      padding: 10px 16px;
      border-top: 1px solid var(--border);
      background: var(--bg);
      font-size: 12px;
      color: var(--text-muted);
    }

    /* Forensic Inspector Modal */
    .modal-backdrop {
      position: fixed;
      inset: 0;
      z-index: 80;
      background: rgba(17, 24, 39, 0.55);
      backdrop-filter: blur(2px);
      display: none;
      align-items: center;
      justify-content: center;
      padding: 20px;
      overflow-y: auto;
    }

    .modal-backdrop.open {
      display: flex;
    }

    .modal {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-lg);
      width: 100%;
      max-width: 1180px;
      max-height: 92vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }

    .modal-sm {
      max-width: 440px;
    }

    .modal-header {
      padding: 16px 20px;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      flex-shrink: 0;
    }

    .modal-title-group {
      min-width: 0;
      display: flex;
      flex-direction: column;
      gap: 3px;
    }

    .modal-title-row {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }

    .modal-title {
      margin: 0;
      font-size: 16px;
      font-weight: 700;
      color: var(--text);
      word-break: break-word;
    }

    .modal-subtitle {
      font-size: 12px;
      color: var(--text-muted);
      font-family: var(--font-mono);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      max-width: 780px;
    }

    .modal-close {
      appearance: none;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text-secondary);
      border-radius: var(--radius-sm);
      width: 34px;
      height: 34px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      flex-shrink: 0;
      font-size: 18px;
      line-height: 1;
    }

    .modal-close:hover {
      background: var(--surface-subtle);
      color: var(--text);
    }

    .modal-body {
      padding: 20px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 18px;
    }

    .modal-footer {
      padding: 14px 20px;
      border-top: 1px solid var(--border);
      background: var(--bg);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      flex-shrink: 0;
    }

    /* 4-Panel Forensic Evidence Grid */
    .evidence-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }

    .evidence-panel {
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      background: var(--bg);
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }

    .evidence-label {
      padding: 7px 10px;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      font-size: 11.5px;
      font-weight: 600;
      color: var(--text-secondary);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }

    .evidence-stage {
      height: 210px;
      background:
        repeating-conic-gradient(#EAECEF 0% 25%, #F8F9FA 0% 50%) 50% / 14px 14px;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 6px;
      cursor: zoom-in;
    }

    .evidence-stage img {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
    }

    .evidence-stage.empty {
      cursor: default;
      color: var(--text-muted);
      font-size: 12px;
      font-family: var(--font-mono);
    }

    /* Inspector Lower Grid */
    .inspector-grid {
      display: grid;
      grid-template-columns: 1.05fr 1fr;
      gap: 16px;
    }

    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 15px 16px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }

    .panel-title {
      margin: 0;
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--text-muted);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }

    /* Risk Score Meter */
    .risk-summary {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }

    .risk-big {
      font-size: 32px;
      font-weight: 800;
      font-family: var(--font-mono);
      letter-spacing: -0.02em;
      font-variant-numeric: tabular-nums;
      line-height: 1;
    }

    .risk-big.high { color: var(--high-text); }
    .risk-big.medium { color: var(--med-text); }
    .risk-big.low { color: var(--low-text); }

    .risk-track-wrap {
      position: relative;
      height: 12px;
      border-radius: 999px;
      overflow: hidden;
      background: linear-gradient(
        90deg,
        rgba(16, 185, 129, 0.22) 0%,
        rgba(16, 185, 129, 0.22) 40%,
        rgba(245, 158, 11, 0.24) 40%,
        rgba(245, 158, 11, 0.24) 75%,
        rgba(239, 68, 68, 0.24) 75%,
        rgba(239, 68, 68, 0.24) 100%
      );
      border: 1px solid var(--border);
    }

    .risk-fill {
      height: 100%;
      width: 0%;
      transition: width 260ms ease;
    }

    .risk-fill.low { background: var(--low-bar); }
    .risk-fill.medium { background: var(--med-bar); }
    .risk-fill.high { background: var(--high-bar); }

    .risk-marker {
      position: absolute;
      top: 0;
      bottom: 0;
      width: 1px;
      background: rgba(17, 24, 39, 0.25);
    }

    .risk-legend {
      font-size: 12px;
      color: var(--text-secondary);
      font-weight: 500;
      padding: 6px 10px;
      border-radius: var(--radius-sm);
      background: var(--bg);
      border: 1px solid var(--border);
      text-align: center;
    }

    /* 4-Class Probability Bars */
    .prob-list {
      display: flex;
      flex-direction: column;
      gap: 9px;
    }

    .prob-row {
      display: flex;
      flex-direction: column;
      gap: 4px;
    }

    .prob-header {
      display: flex;
      justify-content: space-between;
      font-size: 12.5px;
      color: var(--text);
    }

    .prob-label {
      font-weight: 500;
    }

    .prob-pct {
      font-family: var(--font-mono);
      font-weight: 600;
      font-variant-numeric: tabular-nums;
      color: var(--text-secondary);
    }

    .prob-track {
      height: 8px;
      background: var(--surface-subtle);
      border-radius: 999px;
      overflow: hidden;
    }

    .prob-bar {
      height: 100%;
      border-radius: 999px;
      background: var(--accent);
      transition: width 240ms ease;
    }

    .prob-bar.clean { background: var(--low-bar); }
    .prob-bar.top { background: var(--high-bar); }

    /* Tile Metrics Strip */
    .tile-metrics-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 8px;
    }

    .tile-stat {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 9px 10px;
      display: flex;
      flex-direction: column;
      gap: 2px;
    }

    .tile-stat-label {
      font-size: 11px;
      font-weight: 600;
      color: var(--text-muted);
    }

    .tile-stat-val {
      font-family: var(--font-mono);
      font-size: 14px;
      font-weight: 700;
      color: var(--text);
      font-variant-numeric: tabular-nums;
      word-break: break-word;
    }

    /* Key-Value Forensic Metrics */
    .metrics-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 6px 14px;
    }

    .metric-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 5px 0;
      border-bottom: 1px solid #F1F3F5;
      font-size: 12.5px;
    }

    .metric-key {
      color: var(--text-secondary);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .metric-val {
      font-family: var(--font-mono);
      font-weight: 600;
      color: var(--text);
      text-align: right;
      word-break: break-word;
    }

    /* Payload Preview, IOCs, Command, SHA-256 */
    .payload-box {
      margin: 0;
      padding: 11px 12px;
      border-radius: var(--radius-sm);
      background: #F8F9FA;
      border: 1px solid var(--border);
      font-family: var(--font-mono);
      font-size: 12px;
      line-height: 1.5;
      color: var(--text);
      white-space: pre-wrap;
      word-break: break-word;
      max-height: 180px;
      overflow-y: auto;
      user-select: text;
    }

    .ioc-list {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }

    .ioc-tag {
      font-family: var(--font-mono);
      font-size: 11.5px;
      font-weight: 600;
      padding: 3px 8px;
      border-radius: 5px;
      background: var(--high-bg);
      color: var(--high-text);
      border: 1px solid var(--high-border);
      word-break: break-all;
    }

    .ioc-empty {
      font-size: 12px;
      color: var(--text-muted);
    }

    .code-copy-row {
      display: flex;
      align-items: center;
      gap: 8px;
      background: #F8F9FA;
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 8px 10px;
    }

    .code-copy-text {
      flex: 1;
      min-width: 0;
      font-family: var(--font-mono);
      font-size: 12px;
      color: var(--text);
      overflow-x: auto;
      white-space: nowrap;
      user-select: all;
    }

    /* Lightbox */
    .lightbox {
      position: fixed;
      inset: 0;
      z-index: 120;
      background: rgba(17, 24, 39, 0.88);
      display: none;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      padding: 24px;
      gap: 12px;
    }

    .lightbox.open { display: flex; }

    .lightbox img {
      max-width: 94vw;
      max-height: 82vh;
      object-fit: contain;
      background: #FFFFFF;
      border-radius: var(--radius-sm);
      padding: 6px;
    }

    .lightbox-caption {
      color: #F3F4F6;
      font-size: 13px;
      font-weight: 500;
    }

    /* Toast */
    .toast {
      position: fixed;
      bottom: 20px;
      right: 20px;
      z-index: 140;
      background: #111827;
      color: #FFFFFF;
      padding: 10px 14px;
      border-radius: var(--radius-sm);
      font-size: 12.5px;
      font-weight: 500;
      box-shadow: var(--shadow-md);
      opacity: 0;
      transform: translateY(8px);
      pointer-events: none;
      transition: opacity 160ms ease, transform 160ms ease;
    }

    .toast.show {
      opacity: 1;
      transform: translateY(0);
    }

    /* Responsive */
    @media (max-width: 1120px) {
      .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .scan-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .evidence-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .inspector-grid { grid-template-columns: 1fr; }
    }

    @media (max-width: 720px) {
      .topbar-inner { height: auto; padding: 12px 16px; flex-wrap: wrap; }
      .brand-sub { display: none; }
      .container { padding: 16px 16px 40px; }
      .kpi-grid { grid-template-columns: 1fr; }
      .scan-grid { grid-template-columns: 1fr; }
      .evidence-grid { grid-template-columns: 1fr; }
      .tile-metrics-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .metrics-grid { grid-template-columns: 1fr; }
      .toolbar-actions { width: 100%; margin-left: 0; }
      .toolbar-actions .btn { flex: 1; }
      .modal { max-height: 96vh; }
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <a href="/dashboard" class="brand" id="brand-link">
        <span class="brand-mark" aria-hidden="true">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
            <path d="m9 12 2 2 4-4"/>
          </svg>
        </span>
        <span>StegShield</span>
        <span class="brand-sub">Forensic Dashboard</span>
      </a>

      <nav class="topnav" aria-label="Primary navigation">
        <a href="/dashboard" class="nav-link active" id="nav-dashboard">Dashboard</a>
        <a href="/" class="nav-link" id="nav-home">Scanner</a>
        <a href="/demo" class="nav-link" id="nav-demo">Demo</a>
        <a href="/extension.zip" class="nav-link download-link" id="nav-extension" download>
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
            <polyline points="7 10 12 15 17 10"/>
            <line x1="12" y1="15" x2="12" y2="3"/>
          </svg>
          extension.zip
        </a>
      </nav>
    </div>
  </header>

  <main class="container">
    <div class="page-header">
      <div>
        <h1 class="page-title">Forensic Steganalysis &amp; Live Triage</h1>
        <p class="page-subtitle">Tiled Hybrid Ensemble inspection console covering live captures, Gap 4 (PSNR Trap), Gap 2 (Texture Tiers), and Gap 5 (Cover-Source Mismatch).</p>
      </div>
      <div class="status-pill" id="api-status-pill" aria-live="polite">
        <span class="status-dot" id="api-status-dot"></span>
        <span id="api-status-text">Connecting…</span>
      </div>
    </div>

    <div class="tabs" role="tablist" aria-label="Dashboard sections">
      <button class="tab-btn" role="tab" id="tab-btn-triage" aria-controls="tab-triage" aria-selected="true" data-tab="triage">
        Scanned Images &amp; Live Triage
      </button>
      <button class="tab-btn" role="tab" id="tab-btn-gap4" aria-controls="tab-gap4" aria-selected="false" data-tab="gap4">
        <span class="tab-tag">Gap 4</span>
        PSNR Trap
      </button>
      <button class="tab-btn" role="tab" id="tab-btn-gap2" aria-controls="tab-gap2" aria-selected="false" data-tab="gap2">
        <span class="tab-tag">Gap 2</span>
        Texture Tiers
      </button>
      <button class="tab-btn" role="tab" id="tab-btn-gap5" aria-controls="tab-gap5" aria-selected="false" data-tab="gap5">
        <span class="tab-tag">Gap 5</span>
        Cover-Source Mismatch
      </button>
    </div>

    <!-- TAB 1: Scanned Images & Live Triage -->
    <section class="tab-panel active" id="tab-triage" role="tabpanel" aria-labelledby="tab-btn-triage">
      <div class="kpi-grid" aria-label="Scan summary metrics">
        <div class="kpi-card">
          <div class="kpi-label">Total Scans</div>
          <div class="kpi-value" id="kpi-total">0</div>
          <div class="kpi-meta" id="kpi-total-meta">Showing 0 filtered results</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">High / Medium / Low</div>
          <div class="kpi-risk-split">
            <span class="risk-count-chip high">High: <span id="kpi-high">0</span></span>
            <span class="risk-count-chip medium">Med: <span id="kpi-medium">0</span></span>
            <span class="risk-count-chip low">Low: <span id="kpi-low">0</span></span>
          </div>
          <div class="kpi-meta">Val-calibrated thresholds</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label"><span class="mono">blob:</span> Captures</div>
          <div class="kpi-value" id="kpi-blob">0</div>
          <div class="kpi-meta">Browser-intercepted canvas / object URLs</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Payloads Extracted</div>
          <div class="kpi-value" id="kpi-payloads">0</div>
          <div class="kpi-meta">Captures with readable preview data</div>
        </div>
      </div>

      <div class="toolbar" aria-label="Scan filters">
        <div class="filter-group">
          <label class="filter-label" for="filter-risk">Risk</label>
          <select class="control" id="filter-risk">
            <option value="">All Levels</option>
            <option value="High">High</option>
            <option value="Medium">Medium</option>
            <option value="Low">Low</option>
          </select>
        </div>

        <div class="filter-group">
          <label class="filter-label" for="filter-family">Family</label>
          <select class="control" id="filter-family">
            <option value="">All Families</option>
            <option value="Clean">Clean</option>
            <option value="LSB">LSB</option>
            <option value="WOW">WOW</option>
            <option value="S-UNIWARD">S-UNIWARD</option>
            <option value="HUGO">HUGO</option>
            <option value="Unknown">Unknown</option>
          </select>
        </div>

        <div class="filter-group">
          <label class="filter-label" for="filter-source">Source</label>
          <select class="control" id="filter-source">
            <option value="">All Sources</option>
            <option value="blob">blob:</option>
            <option value="upload">upload</option>
            <option value="url">url</option>
            <option value="data">data:</option>
            <option value="demo">demo</option>
          </select>
        </div>

        <div class="search-wrap">
          <svg class="search-icon" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <circle cx="11" cy="11" r="8"/>
            <line x1="21" y1="21" x2="16.65" y2="16.65"/>
          </svg>
          <input class="control" type="search" id="filter-search" placeholder="Search filename, SHA-256, URL, payload, IOC…" autocomplete="off" />
        </div>

        <div class="toolbar-actions">
          <button type="button" class="btn" id="btn-refresh">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <polyline points="23 4 23 10 17 10"/>
              <path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/>
            </svg>
            Refresh
          </button>
          <button type="button" class="btn btn-danger" id="btn-clear-history">Clear History</button>
        </div>
      </div>

      <div class="banner error" id="triage-error" role="alert">
        <span id="triage-error-text">Unable to reach scan history API.</span>
        <button type="button" class="btn btn-sm" id="btn-retry-fetch">Retry</button>
      </div>

      <div class="scan-grid" id="scan-grid" aria-live="polite"></div>

      <div class="empty-state" id="scan-empty" style="display:none;">
        <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#9CA3AF" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <rect x="3" y="3" width="18" height="18" rx="2"/>
          <circle cx="8.5" cy="8.5" r="1.5"/>
          <polyline points="21 15 16 10 5 21"/>
        </svg>
        <h3>No scanned captures match this view</h3>
        <p>Submit an image via the Scanner, trigger a capture from the browser extension, or adjust the active filters above.</p>
      </div>
    </section>

    <!-- TAB 2: Gap 4 — PSNR Trap -->
    <section class="tab-panel" id="tab-gap4" role="tabpanel" aria-labelledby="tab-btn-gap4">
      <div class="callout">
        <svg class="callout-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <circle cx="12" cy="12" r="10"/>
          <line x1="12" y1="8" x2="12" y2="12"/>
          <line x1="12" y1="16" x2="12.01" y2="16"/>
        </svg>
        <div>
          <h3>Why Conventional Image Quality Metrics Fail at PSNR 59–70 dB</h3>
          <p>Adaptive spatial-domain steganography produces imperceptible pixel changes that sit inside <strong>PSNR 59–70 dB</strong> — far beyond human visual perception and naive pixel-difference thresholds. The <strong>Tiled Hybrid Ensemble</strong> overcomes the PSNR trap by aggregating localized CNN feature responses with KV high-pass residual modeling across spatial tiles, preserving detection sensitivity even when global image distortion looks negligible.</p>
        </div>
      </div>

      <div class="section-card">
        <div class="section-header">
          <h3>PSNR vs. Detection AUC Curve</h3>
          <span>Source: <span class="mono">/artifacts/plot/psnr_vs_auc.png</span></span>
        </div>
        <div class="plot-frame">
          <img id="plot-gap4" alt="PSNR vs AUC evaluation plot" data-src="/artifacts/plot/psnr_vs_auc.png" />
          <div class="plot-missing" id="plot-gap4-missing">
            Plot artifact <span class="mono">/artifacts/plot/psnr_vs_auc.png</span> is not currently served. Run the Gap 4 evaluation script to generate it.
          </div>
        </div>
      </div>

      <div class="section-card">
        <div class="section-header">
          <h3>Per-Regime PSNR Evaluation</h3>
          <span id="gap4-data-status">Awaiting <span class="mono">/artifacts/metrics.json</span></span>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Regime</th>
                <th>Payload / Setting</th>
                <th>PSNR Range</th>
                <th>Global CNN AUC</th>
                <th>KV-ML AUC</th>
                <th class="highlight-col">Tiled Ensemble wAUC</th>
                <th>Notes</th>
              </tr>
            </thead>
            <tbody id="gap4-tbody"></tbody>
          </table>
        </div>
        <div class="table-note">
          Values populate automatically when evaluation JSON is served at <span class="mono">/artifacts/metrics.json</span> or <span class="mono">/api/benchmarks</span>.
        </div>
      </div>
    </section>

    <!-- TAB 3: Gap 2 — Texture Tiers -->
    <section class="tab-panel" id="tab-gap2" role="tabpanel" aria-labelledby="tab-btn-gap2">
      <div class="callout">
        <svg class="callout-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <polygon points="12 2 2 7 12 12 22 7 12 2"/>
          <polyline points="2 17 12 22 22 17"/>
          <polyline points="2 12 12 17 22 12"/>
        </svg>
        <div>
          <h3>Closing the Complexity Gap Across Image Texture Tiers</h3>
          <p>Smooth (Low-texture) covers leave narrow statistical margins where even weak noise spikes stand out, whereas busy (High-texture) scenes camouflage adaptive embedding inside natural edges. The <strong>Tiled Hybrid Ensemble</strong> scores overlapping tiles independently and surfaces hot-region maxima so localized stego clusters are not diluted by global average pooling.</p>
        </div>
      </div>

      <div class="section-card">
        <div class="section-header">
          <h3>Gap Comparison by Texture Complexity</h3>
          <span>Source: <span class="mono">/artifacts/plot/gap_comparison.png</span></span>
        </div>
        <div class="plot-frame">
          <img id="plot-gap2" alt="Texture tier gap comparison plot" data-src="/artifacts/plot/gap_comparison.png" />
          <div class="plot-missing" id="plot-gap2-missing">
            Plot artifact <span class="mono">/artifacts/plot/gap_comparison.png</span> is not currently served. Run the Gap 2 evaluation script to generate it.
          </div>
        </div>
      </div>

      <div class="section-card">
        <div class="section-header">
          <h3>Low / Medium / High Texture Tier Breakdown</h3>
          <span id="gap2-data-status">Awaiting <span class="mono">/artifacts/metrics.json</span></span>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Texture Tier</th>
                <th>Sample Share</th>
                <th>Global CNN AUC</th>
                <th>KV-ML AUC</th>
                <th class="highlight-col">Tiled Ensemble wAUC</th>
                <th class="highlight-col">Tiled 4-Class Acc</th>
                <th>Observation</th>
              </tr>
            </thead>
            <tbody id="gap2-tbody"></tbody>
          </table>
        </div>
        <div class="table-note">
          Includes both weighted binary detection (<span class="mono">Tiled Ensemble wAUC</span>) and 4-class family attribution (<span class="mono">Tiled 4-Class Acc</span>).
        </div>
      </div>
    </section>

    <!-- TAB 4: Gap 5 — Cover-Source Mismatch -->
    <section class="tab-panel" id="tab-gap5" role="tabpanel" aria-labelledby="tab-btn-gap5">
      <div class="callout">
        <svg class="callout-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
          <path d="M12 8v4"/>
          <path d="M12 16h.01"/>
        </svg>
        <div>
          <h3>Robustness Under Compression &amp; Cover-Source Mismatch (CSM)</h3>
          <p>Real-world images routinely pass through JPEG recompression pipelines (QF 75 / 90 / 95) and originate from unseen camera/ISP distributions. The tables below track stress-test stability under lossy JPEG recompression and out-of-distribution generalization on ALASKA2 for the <strong>Tiled Hybrid Ensemble</strong>.</p>
        </div>
      </div>

      <div class="section-card">
        <div class="section-header">
          <h3>JPEG QF 75 / 90 / 95 Stress Test</h3>
          <span id="gap5-jpeg-status">Awaiting <span class="mono">/artifacts/metrics.json</span></span>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Quality Factor</th>
                <th>Condition</th>
                <th>Global CNN AUC</th>
                <th>KV-ML AUC</th>
                <th class="highlight-col">Tiled Ensemble wAUC</th>
                <th>Delta vs Lossless</th>
                <th>4-Class Acc</th>
              </tr>
            </thead>
            <tbody id="gap5-jpeg-tbody"></tbody>
          </table>
        </div>
      </div>

      <div class="section-card">
        <div class="section-header">
          <h3>ALASKA2 Out-of-Distribution (OOD) Evaluation</h3>
          <span id="gap5-ood-status">Awaiting <span class="mono">/artifacts/metrics.json</span></span>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>ALASKA2 Split / Algorithm</th>
                <th>Domain</th>
                <th>Global CNN AUC</th>
                <th>KV-ML AUC</th>
                <th class="highlight-col">Tiled Ensemble wAUC</th>
                <th>FPR @ 95% TPR</th>
                <th>Notes</th>
              </tr>
            </thead>
            <tbody id="gap5-ood-tbody"></tbody>
          </table>
        </div>
        <div class="table-note">
          Live metrics load automatically from <span class="mono">/artifacts/metrics.json</span> or <span class="mono">/api/benchmarks</span> once generated.
        </div>
      </div>
    </section>
  </main>

  <!-- Forensic Inspector Modal -->
  <div class="modal-backdrop" id="inspector-backdrop" role="dialog" aria-modal="true" aria-labelledby="inspector-title">
    <div class="modal">
      <div class="modal-header">
        <div class="modal-title-group">
          <div class="modal-title-row">
            <h2 class="modal-title" id="inspector-title">Forensic Inspector</h2>
            <span class="badge badge-blob" id="inspector-blob-badge" style="display:none;">blob:</span>
            <span class="badge badge-neutral" id="inspector-source-badge"></span>
            <span class="badge" id="inspector-risk-badge"></span>
          </div>
          <div class="modal-subtitle" id="inspector-subtitle"></div>
        </div>
        <button type="button" class="modal-close" id="inspector-close" aria-label="Close inspector">&times;</button>
      </div>

      <div class="modal-body">
        <!-- 4-Panel Forensic Visualizations -->
        <div class="evidence-grid" id="evidence-grid">
          <div class="evidence-panel">
            <div class="evidence-label">
              <span>Original Image</span>
              <span class="mono" style="color:var(--text-muted);">raw</span>
            </div>
            <div class="evidence-stage" data-kind="original" data-label="Original Image"></div>
          </div>
          <div class="evidence-panel">
            <div class="evidence-label">
              <span>Hybrid Grad-CAM / KV</span>
              <span class="mono" style="color:var(--text-muted);">heatmap</span>
            </div>
            <div class="evidence-stage" data-kind="heatmap" data-label="Hybrid Grad-CAM / KV"></div>
          </div>
          <div class="evidence-panel">
            <div class="evidence-label">
              <span>Pure KV Residual</span>
              <span class="mono" style="color:var(--text-muted);">residual</span>
            </div>
            <div class="evidence-stage" data-kind="residual" data-label="Pure KV Residual"></div>
          </div>
          <div class="evidence-panel">
            <div class="evidence-label">
              <span>Bit-Plane Slice</span>
              <span class="mono" style="color:var(--text-muted);">lsb</span>
            </div>
            <div class="evidence-stage" data-kind="bitplane" data-label="Bit-Plane Slice"></div>
          </div>
        </div>

        <div class="inspector-grid">
          <!-- Left Column: Risk, 4-Class Probs, Tile Metrics -->
          <div style="display:flex; flex-direction:column; gap:14px;">
            <div class="panel">
              <div class="panel-title">
                <span>Risk Score</span>
                <span id="inspector-family-pill" class="badge badge-neutral"></span>
              </div>
              <div class="risk-summary">
                <div class="risk-big" id="inspector-risk-score">0.0%</div>
                <span id="inspector-risk-label" class="badge"></span>
              </div>
              <div class="risk-track-wrap" aria-hidden="true">
                <div class="risk-fill" id="inspector-risk-fill"></div>
                <span class="risk-marker" style="left:40%;"></span>
                <span class="risk-marker" style="left:75%;"></span>
              </div>
              <div class="risk-legend">Low &lt; 40% &middot; Medium 40&ndash;75% &middot; High &ge; 75% (val-calibrated)</div>
            </div>

            <div class="panel">
              <div class="panel-title">
                <span>4-Class Probability Distribution</span>
              </div>
              <div class="prob-list" id="inspector-probs"></div>
            </div>

            <div class="panel">
              <div class="panel-title">
                <span>Tile Metrics</span>
              </div>
              <div class="tile-metrics-grid">
                <div class="tile-stat">
                  <span class="tile-stat-label">Tiles Scanned</span>
                  <span class="tile-stat-val" id="tile-scanned">&mdash;</span>
                </div>
                <div class="tile-stat">
                  <span class="tile-stat-label">Hot Region</span>
                  <span class="tile-stat-val" id="tile-hot-region">&mdash;</span>
                </div>
                <div class="tile-stat">
                  <span class="tile-stat-label">CNN Max</span>
                  <span class="tile-stat-val" id="tile-cnn-max">&mdash;</span>
                </div>
                <div class="tile-stat">
                  <span class="tile-stat-label">KV-ML Max</span>
                  <span class="tile-stat-val" id="tile-kvml-max">&mdash;</span>
                </div>
              </div>
            </div>
          </div>

          <!-- Right Column: Forensic Metrics, Payload Preview + IOCs, Command, SHA-256 -->
          <div style="display:flex; flex-direction:column; gap:14px;">
            <div class="panel">
              <div class="panel-title">
                <span>Forensic Metrics</span>
              </div>
              <div class="metrics-grid" id="inspector-metrics"></div>
            </div>

            <div class="panel">
              <div class="panel-title">
                <span>Extracted Payload Preview (Read-Only)</span>
                <span id="inspector-payload-badge" class="badge badge-neutral">None</span>
              </div>
              <pre class="payload-box" id="inspector-payload">No extracted payload available for this capture.</pre>
              <div style="display:flex; flex-direction:column; gap:6px;">
                <span style="font-size:11.5px; font-weight:600; color:var(--text-muted); text-transform:uppercase; letter-spacing:0.04em;">IOC Tags</span>
                <div class="ioc-list" id="inspector-iocs"></div>
              </div>
            </div>

            <div class="panel">
              <div class="panel-title">
                <span>Recommended Forensic Command</span>
              </div>
              <div class="code-copy-row">
                <code class="code-copy-text" id="inspector-command"></code>
                <button type="button" class="btn btn-sm" id="btn-copy-cmd">Copy</button>
              </div>
            </div>

            <div class="panel">
              <div class="panel-title">
                <span>SHA-256 Digest</span>
              </div>
              <div class="code-copy-row">
                <code class="code-copy-text" id="inspector-sha256"></code>
                <button type="button" class="btn btn-sm" id="btn-copy-sha">Copy</button>
              </div>
            </div>
          </div>
        </div>
      </div>

      <div class="modal-footer">
        <span style="font-size:12px; color:var(--text-muted);" id="inspector-footer-meta"></span>
        <div style="display:flex; align-items:center; gap:8px;">
          <button type="button" class="btn" id="inspector-close-footer">Close</button>
          <a class="btn btn-primary" id="btn-download-captured" href="#" download>
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
              <polyline points="7 10 12 15 17 10"/>
              <line x1="12" y1="15" x2="12" y2="3"/>
            </svg>
            Download Captured Image
          </a>
        </div>
      </div>
    </div>
  </div>

  <!-- Confirm Clear History Modal -->
  <div class="modal-backdrop" id="confirm-backdrop" role="dialog" aria-modal="true" aria-labelledby="confirm-title">
    <div class="modal modal-sm">
      <div class="modal-header">
        <h2 class="modal-title" id="confirm-title">Clear Scan History?</h2>
        <button type="button" class="modal-close" id="confirm-close" aria-label="Cancel">&times;</button>
      </div>
      <div class="modal-body" style="gap:8px;">
        <p style="margin:0; color:var(--text-secondary); font-size:13.5px;">
          This permanently deletes all stored scan records from SQLite and removes every captured image artifact (<span class="mono">original</span>, <span class="mono">heatmap.png</span>, <span class="mono">residual.png</span>, <span class="mono">bitplane.png</span>).
        </p>
      </div>
      <div class="modal-footer" style="justify-content:flex-end;">
        <button type="button" class="btn" id="confirm-cancel">Cancel</button>
        <button type="button" class="btn btn-danger" id="confirm-accept" style="background:var(--high-text); color:#FFFFFF; border-color:var(--high-text);">Clear History</button>
      </div>
    </div>
  </div>

  <!-- Image Lightbox -->
  <div class="lightbox" id="lightbox" role="dialog" aria-modal="true" aria-label="Zoomed forensic view">
    <img id="lightbox-img" alt="Zoomed forensic image" />
    <div class="lightbox-caption" id="lightbox-caption"></div>
  </div>

  <div class="toast" id="toast" role="status" aria-live="polite"></div>

  <script>
    (function () {
      "use strict";

      const state = {
        allScans: [],
        filteredScans: [],
        activeTab: "triage",
        selectedScan: null,
        searchTimer: null,
        toastTimer: null,
        benchmarksLoaded: false,
      };

      const el = (id) => document.getElementById(id);

      function showToast(msg) {
        const toast = el("toast");
        toast.textContent = String(msg || "");
        toast.classList.add("show");
        clearTimeout(state.toastTimer);
        state.toastTimer = setTimeout(() => toast.classList.remove("show"), 2200);
      }

      function escapeHtml(value) {
        return String(value ?? "")
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;")
          .replace(/'/g, "&#39;");
      }

      function safeImageUrl(url) {
        if (!url || typeof url !== "string") return "";
        const trimmed = url.trim();
        if (trimmed.startsWith("/") && !trimmed.startsWith("//")) return trimmed;
        if (/^https?:\/\//i.test(trimmed)) return trimmed;
        if (/^data:image\/(png|jpeg|jpg|webp|gif);base64,/i.test(trimmed)) return trimmed;
        return "";
      }

      function normalizeRiskScore(raw) {
        const num = Number(raw);
        if (!Number.isFinite(num)) return 0;
        if (num > 1 && num <= 100) return num / 100;
        return Math.max(0, Math.min(1, num));
      }

      function getRiskLevel(score, explicit) {
        if (typeof explicit === "string") {
          const low = explicit.trim().toLowerCase();
          if (low === "high") return "High";
          if (low === "medium" || low === "med") return "Medium";
          if (low === "low") return "Low";
        }
        if (score >= 0.75) return "High";
        if (score >= 0.40) return "Medium";
        return "Low";
      }

      function isBlobCapture(scan) {
        if (!scan) return false;
        if (scan.is_blob) return true;
        if (String(scan.source_type || "").toLowerCase() === "blob") return true;
        if (String(scan.source_url || "").toLowerCase().startsWith("blob:")) return true;
        return false;
      }

      function extractPayloadText(payload) {
        if (payload === null || payload === undefined) return "";
        if (typeof payload === "string") return payload.trim();
        if (typeof payload === "object") {
          for (const key of ["text", "preview", "content", "extracted", "ascii", "raw", "hex"]) {
            if (typeof payload[key] === "string" && payload[key].trim()) {
              return payload[key].trim();
            }
          }
          try {
            const s = JSON.stringify(payload, null, 2);
            return s === "{}" || s === "[]" ? "" : s;
          } catch (_) {
            return "";
          }
        }
        return String(payload).trim();
      }

      function hasPayload(scan) {
        if (!scan) return false;
        if (scan.has_payload) return true;
        return extractPayloadText(scan.payload_preview).length > 0;
      }

      function formatTimestamp(iso) {
        if (!iso) return "—";
        const d = new Date(iso);
        if (Number.isNaN(d.getTime())) return String(iso);
        return d.toLocaleString(undefined, {
          month: "short",
          day: "numeric",
          hour: "2-digit",
          minute: "2-digit",
        });
      }

      function formatBytes(bytes) {
        const n = Number(bytes);
        if (!Number.isFinite(n) || n <= 0) return "—";
        if (n < 1024) return `${n} B`;
        if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
        return `${(n / (1024 * 1024)).toFixed(2)} MB`;
      }

      function formatMetricVal(val) {
        if (val === null || val === undefined || val === "") return "—";
        if (typeof val === "number") {
          if (!Number.isFinite(val)) return "—";
          return Number.isInteger(val) ? String(val) : val.toFixed(4).replace(/0+$/, "").replace(/\.$/, "");
        }
        if (typeof val === "boolean") return val ? "Yes" : "No";
        if (typeof val === "object") {
          try { return JSON.stringify(val); } catch (_) { return String(val); }
        }
        return String(val);
      }

      function formatProbPercent(val) {
        const num = Number(val);
        if (!Number.isFinite(num)) return 0;
        const pct = num <= 1 ? num * 100 : num;
        return Math.max(0, Math.min(100, pct));
      }

      function pickMetric(metrics, keys) {
        if (!metrics || typeof metrics !== "object") return undefined;
        for (const k of keys) {
          if (metrics[k] !== undefined && metrics[k] !== null && metrics[k] !== "") {
            return metrics[k];
          }
        }
        const lowerMap = {};
        for (const [k, v] of Object.entries(metrics)) {
          lowerMap[k.toLowerCase()] = v;
        }
        for (const k of keys) {
          const hit = lowerMap[k.toLowerCase()];
          if (hit !== undefined && hit !== null && hit !== "") return hit;
        }
        return undefined;
      }

      function getArtifactUrl(scan, kind) {
        const fromMap = scan && scan.image_urls ? scan.image_urls[kind] : null;
        if (fromMap) return safeImageUrl(fromMap);
        if (scan && scan.artifacts && scan.artifacts[kind] === false) return "";
        if (scan && scan.scan_id) {
          return `/api/scans/${encodeURIComponent(scan.scan_id)}/image/${encodeURIComponent(kind)}`;
        }
        return "";
      }

      function setApiStatus(mode, text) {
        const dot = el("api-status-dot");
        dot.className = "status-dot" + (mode === "online" ? " online" : mode === "error" ? " error" : "");
        el("api-status-text").textContent = text;
      }

      function humanizeKey(key) {
        return String(key || "")
          .replace(/_/g, " ")
          .replace(/\b\w/g, (m) => m.toUpperCase());
      }

      function defaultRecommendedCommand(scan) {
        const filename = (scan && scan.filename) ? scan.filename : "capture.png";
        const safeFile = filename.replace(/[^A-Za-z0-9._-]/g, "_");
        const family = String((scan && scan.family) || "").toLowerCase();
        if (family.includes("lsb")) {
          return `zsteg -a ${safeFile} && exiftool ${safeFile}`;
        }
        if (family.includes("uniward") || family.includes("wow") || family.includes("hugo")) {
          return `exiftool ${safeFile} && binwalk -e ${safeFile}`;
        }
        return `exiftool ${safeFile} && zsteg ${safeFile} && steghide info ${safeFile}`;
      }

      function extractIocTags(scan, payloadText) {
        const tags = [];
        const seen = new Set();
        const add = (t) => {
          const s = String(t || "").trim();
          if (!s || seen.has(s.toLowerCase())) return;
          seen.add(s.toLowerCase());
          tags.push(s);
        };

        if (scan && Array.isArray(scan.ioc_tags)) {
          scan.ioc_tags.forEach(add);
        }
        if (scan && scan.payload_preview && typeof scan.payload_preview === "object" && Array.isArray(scan.payload_preview.ioc_tags)) {
          scan.payload_preview.ioc_tags.forEach(add);
        }
        if (payloadText) {
          const urlMatches = payloadText.match(/https?:\/\/[^\s"'<>]{3,120}/gi) || [];
          urlMatches.slice(0, 5).forEach((u) => add(`URL:${u}`));
          const ipMatches = payloadText.match(/\b(?:\d{1,3}\.){3}\d{1,3}\b/g) || [];
          ipMatches.slice(0, 5).forEach((ip) => add(`IP:${ip}`));
          const b64Hit = /\b[A-Za-z0-9+/]{32,}={0,2}\b/.test(payloadText);
          if (b64Hit && tags.length < 8) add("ENC:base64-like");
          if (/(powershell|cmd\.exe|\/bin\/sh|curl\s+|wget\s+|eval\(|exec\()/i.test(payloadText)) {
            add("CMD:shell-pattern");
          }
        }
        return tags.slice(0, 12);
      }

      /* Tabs */
      function switchTab(tabId) {
        state.activeTab = tabId;
        document.querySelectorAll(".tab-btn").forEach((btn) => {
          const active = btn.dataset.tab === tabId;
          btn.setAttribute("aria-selected", String(active));
        });
        document.querySelectorAll(".tab-panel").forEach((panel) => {
          panel.classList.toggle("active", panel.id === `tab-${tabId}`);
        });
        if (tabId === "gap4") refreshPlot("plot-gap4", "plot-gap4-missing");
        if (tabId === "gap2") refreshPlot("plot-gap2", "plot-gap2-missing");
        if (tabId !== "triage" && !state.benchmarksLoaded) {
          loadBenchmarks();
        }
      }

      document.querySelectorAll(".tab-btn").forEach((btn) => {
        btn.addEventListener("click", () => switchTab(btn.dataset.tab));
      });

      /* Cache-busted plots */
      function refreshPlot(imgId, missingId) {
        const img = el(imgId);
        const missing = el(missingId);
        if (!img) return;
        const base = img.dataset.src;
        if (!base) return;
        img.style.display = "block";
        missing.classList.remove("visible");
        img.onload = () => {
          img.style.display = "block";
          missing.classList.remove("visible");
        };
        img.onerror = () => {
          img.style.display = "none";
          missing.classList.add("visible");
        };
        img.src = `${base}?t=${Date.now()}`;
      }

      /* Benchmarks (Gap 4, 2, 5) — honest placeholders until JSON served */
      const DEFAULT_GAP4_ROWS = [
        { regime: "High Payload", setting: "0.40 bpp", psnr: "50–55 dB", cnn: null, kvml: null, tiled: null, notes: "Baseline adaptive stego" },
        { regime: "Medium Payload", setting: "0.20 bpp", psnr: "54–59 dB", cnn: null, kvml: null, tiled: null, notes: "Transitional regime" },
        { regime: "PSNR Trap (Low)", setting: "0.10 bpp", psnr: "59–64 dB", cnn: null, kvml: null, tiled: null, notes: "Imperceptible pixel delta" },
        { regime: "PSNR Trap (Ultra-Low)", setting: "0.05 bpp", psnr: "64–70 dB", cnn: null, kvml: null, tiled: null, notes: "Requires Tiled Hybrid Ensemble" },
      ];

      const DEFAULT_GAP2_ROWS = [
        { tier: "Low Texture", share: "—", cnn: null, kvml: null, tiled: null, acc: null, notes: "Smooth regions expose tiny residuals" },
        { tier: "Medium Texture", share: "—", cnn: null, kvml: null, tiled: null, acc: null, notes: "Balanced spatial variance" },
        { tier: "High Texture", share: "—", cnn: null, kvml: null, tiled: null, acc: null, notes: "Dense edges mask weak embedding" },
      ];

      const DEFAULT_GAP5_JPEG_ROWS = [
        { qf: "QF 95", condition: "Light JPEG recompression", cnn: null, kvml: null, tiled: null, delta: null, acc: null },
        { qf: "QF 90", condition: "Standard web recompression", cnn: null, kvml: null, tiled: null, delta: null, acc: null },
        { qf: "QF 75", condition: "Aggressive social recompression", cnn: null, kvml: null, tiled: null, delta: null, acc: null },
      ];

      const DEFAULT_GAP5_OOD_ROWS = [
        { split: "ALASKA2 Cover vs Combined", domain: "OOD (Unseen ISP)", cnn: null, kvml: null, tiled: null, fpr: null, notes: "Cross-dataset transfer" },
        { split: "ALASKA2 JMiPOD", domain: "OOD JPEG", cnn: null, kvml: null, tiled: null, fpr: null, notes: "Unseen JPEG stego" },
        { split: "ALASKA2 JUNIWARD", domain: "OOD JPEG", cnn: null, kvml: null, tiled: null, fpr: null, notes: "Content-adaptive JPEG" },
        { split: "ALASKA2 UERD", domain: "OOD JPEG", cnn: null, kvml: null, tiled: null, fpr: null, notes: "Uniform embedding distortion" },
      ];

      function fmtScore(val) {
        if (val === null || val === undefined || val === "") return "—";
        const n = Number(val);
        if (!Number.isFinite(n)) return escapeHtml(val);
        return n.toFixed(4);
      }

      function renderBenchmarkTables(data) {
        const g4 = (data && (data.gap4 || data.psnr_regimes)) || null;
        const g4Rows = Array.isArray(g4) && g4.length ? g4 : DEFAULT_GAP4_ROWS;
        el("gap4-tbody").innerHTML = g4Rows.map((r) => `
          <tr>
            <td><strong>${escapeHtml(r.regime || r.name || "—")}</strong></td>
            <td class="mono">${escapeHtml(r.setting || r.bpp || "—")}</td>
            <td class="mono">${escapeHtml(r.psnr || r.psnr_range || "—")}</td>
            <td class="mono">${fmtScore(r.cnn ?? r.global_cnn_auc)}</td>
            <td class="mono">${fmtScore(r.kvml ?? r.kv_ml_auc)}</td>
            <td class="mono highlight-col">${fmtScore(r.tiled ?? r.tiled_ensemble_wauc)}</td>
            <td style="color:var(--text-secondary);">${escapeHtml(r.notes || "—")}</td>
          </tr>
        `).join("");

        const g2 = (data && (data.gap2 || data.texture_tiers)) || null;
        const g2Rows = Array.isArray(g2) && g2.length ? g2 : DEFAULT_GAP2_ROWS;
        el("gap2-tbody").innerHTML = g2Rows.map((r) => `
          <tr>
            <td><strong>${escapeHtml(r.tier || r.name || "—")}</strong></td>
            <td class="mono">${escapeHtml(r.share || r.count || "—")}</td>
            <td class="mono">${fmtScore(r.cnn ?? r.global_cnn_auc)}</td>
            <td class="mono">${fmtScore(r.kvml ?? r.kv_ml_auc)}</td>
            <td class="mono highlight-col">${fmtScore(r.tiled ?? r.tiled_ensemble_wauc)}</td>
            <td class="mono highlight-col">${fmtScore(r.acc ?? r.tiled_4class_acc)}</td>
            <td style="color:var(--text-secondary);">${escapeHtml(r.notes || "—")}</td>
          </tr>
        `).join("");

        const g5j = (data && (data.gap5_jpeg || (data.gap5 && data.gap5.jpeg))) || null;
        const g5jRows = Array.isArray(g5j) && g5j.length ? g5j : DEFAULT_GAP5_JPEG_ROWS;
        el("gap5-jpeg-tbody").innerHTML = g5jRows.map((r) => `
          <tr>
            <td><strong>${escapeHtml(r.qf || r.quality_factor || "—")}</strong></td>
            <td style="color:var(--text-secondary);">${escapeHtml(r.condition || "—")}</td>
            <td class="mono">${fmtScore(r.cnn ?? r.global_cnn_auc)}</td>
            <td class="mono">${fmtScore(r.kvml ?? r.kv_ml_auc)}</td>
            <td class="mono highlight-col">${fmtScore(r.tiled ?? r.tiled_ensemble_wauc)}</td>
            <td class="mono">${escapeHtml(r.delta || "—")}</td>
            <td class="mono">${fmtScore(r.acc ?? r.tiled_4class_acc)}</td>
          </tr>
        `).join("");

        const g5o = (data && (data.gap5_alaska2 || data.alaska2 || (data.gap5 && data.gap5.alaska2))) || null;
        const g5oRows = Array.isArray(g5o) && g5o.length ? g5o : DEFAULT_GAP5_OOD_ROWS;
        el("gap5-ood-tbody").innerHTML = g5oRows.map((r) => `
          <tr>
            <td><strong>${escapeHtml(r.split || r.name || "—")}</strong></td>
            <td><span class="badge badge-neutral">${escapeHtml(r.domain || "OOD")}</span></td>
            <td class="mono">${fmtScore(r.cnn ?? r.global_cnn_auc)}</td>
            <td class="mono">${fmtScore(r.kvml ?? r.kv_ml_auc)}</td>
            <td class="mono highlight-col">${fmtScore(r.tiled ?? r.tiled_ensemble_wauc)}</td>
            <td class="mono">${fmtScore(r.fpr ?? r.fpr95)}</td>
            <td style="color:var(--text-secondary);">${escapeHtml(r.notes || "—")}</td>
          </tr>
        `).join("");

        if (data) {
          el("gap4-data-status").textContent = "Live evaluation data loaded";
          el("gap2-data-status").textContent = "Live evaluation data loaded";
          el("gap5-jpeg-status").textContent = "Live evaluation data loaded";
          el("gap5-ood-status").textContent = "Live evaluation data loaded";
        }
      }

      async function loadBenchmarks() {
        const candidates = ["/artifacts/metrics.json", "/api/benchmarks"];
        for (const url of candidates) {
          try {
            const resp = await fetch(`${url}?t=${Date.now()}`, { cache: "no-store" });
            if (resp.ok) {
              const json = await resp.json();
              if (json && typeof json === "object") {
                state.benchmarksLoaded = true;
                renderBenchmarkTables(json);
                return;
              }
            }
          } catch (_) {
            // Try next candidate
          }
        }
        renderBenchmarkTables(null);
      }

      /* Scans Fetch & Render */
      function populateFamilyFilter(scans) {
        const select = el("filter-family");
        const current = select.value;
        const known = new Set(["Clean", "LSB", "WOW", "S-UNIWARD", "HUGO", "Unknown"]);
        scans.forEach((s) => {
          if (s && s.family) known.add(String(s.family));
        });
        const sorted = Array.from(known).sort((a, b) => a.localeCompare(b));
        select.innerHTML = `<option value="">All Families</option>` + sorted
          .map((fam) => `<option value="${escapeHtml(fam)}">${escapeHtml(fam)}</option>`)
          .join("");
        select.value = current;
      }

      function updateKpis(scans) {
        const total = scans.length;
        let high = 0, med = 0, low = 0, blobs = 0, payloads = 0;
        for (const s of scans) {
          const score = normalizeRiskScore(s.risk_score);
          const lvl = getRiskLevel(score, s.risk_level);
          if (lvl === "High") high += 1;
          else if (lvl === "Medium") med += 1;
          else low += 1;
          if (isBlobCapture(s)) blobs += 1;
          if (hasPayload(s)) payloads += 1;
        }
        el("kpi-total").textContent = String(total);
        el("kpi-total-meta").textContent = `Showing ${state.filteredScans.length} of ${total} stored`;
        el("kpi-high").textContent = String(high);
        el("kpi-medium").textContent = String(med);
        el("kpi-low").textContent = String(low);
        el("kpi-blob").textContent = String(blobs);
        el("kpi-payloads").textContent = String(payloads);
      }

      function renderScans(scans) {
        const grid = el("scan-grid");
        const empty = el("scan-empty");

        if (!scans.length) {
          grid.innerHTML = "";
          empty.style.display = "block";
          return;
        }
        empty.style.display = "none";

        grid.innerHTML = scans.map((s) => {
          const score = normalizeRiskScore(s.risk_score);
          const pct = (score * 100).toFixed(1);
          const lvl = getRiskLevel(score, s.risk_level);
          const lvlCls = lvl.toLowerCase();
          const blob = isBlobCapture(s);
          const payloadHit = hasPayload(s);
          const thumbUrl = getArtifactUrl(s, "original");
          const shaShort = s.sha256 ? `${s.sha256.slice(0, 12)}…` : "no hash";
          const family = s.family || "Unknown";
          const metrics = s.forensic_metrics || {};
          const tiles = pickMetric(metrics, ["tiles_scanned", "num_tiles", "tiles"]);
          const hot = pickMetric(metrics, ["hot_region", "hot_tile"]);

          return `
            <button type="button" class="scan-card" data-scan-id="${escapeHtml(s.scan_id)}">
              <div class="scan-thumb">
                ${thumbUrl
                  ? `<img src="${escapeHtml(thumbUrl)}" alt="${escapeHtml(s.filename || "Captured image")}" loading="lazy" />`
                  : `<span class="scan-thumb-placeholder">No preview</span>`}
                <div class="thumb-badges">
                  <span class="badge badge-${lvlCls}">${escapeHtml(lvl)}</span>
                  <div class="thumb-badges-right">
                    ${blob ? `<span class="badge badge-blob">blob:</span>` : ""}
                    ${payloadHit ? `<span class="badge badge-payload">Payload</span>` : ""}
                  </div>
                </div>
              </div>
              <div class="scan-body">
                <div class="scan-title-row">
                  <span class="scan-filename" title="${escapeHtml(s.filename || s.scan_id)}">${escapeHtml(s.filename || s.scan_id)}</span>
                  <span class="scan-score ${lvlCls}">${pct}%</span>
                </div>
                <div class="scan-tags">
                  <span class="badge badge-neutral">${escapeHtml(family)}</span>
                  <span class="badge badge-neutral mono">${escapeHtml(s.source_type || "upload")}</span>
                </div>
                <div class="scan-meta-grid">
                  <div class="scan-meta-item mono" title="${escapeHtml(s.sha256 || "")}">SHA: ${escapeHtml(shaShort)}</div>
                  <div class="scan-meta-item" style="text-align:right;">${escapeHtml(formatTimestamp(s.created_at))}</div>
                  <div class="scan-meta-item">Tiles: <strong class="mono">${escapeHtml(tiles !== undefined ? String(tiles) : "—")}</strong></div>
                  <div class="scan-meta-item" style="text-align:right;">Hot: <strong class="mono">${escapeHtml(hot !== undefined ? String(hot) : "—")}</strong></div>
                </div>
              </div>
            </button>
          `;
        }).join("");

        grid.querySelectorAll(".scan-card").forEach((card) => {
          card.addEventListener("click", () => {
            const id = card.dataset.scanId;
            openInspector(id);
          });
        });

        grid.querySelectorAll(".scan-thumb img").forEach((img) => {
          img.addEventListener("error", () => {
            const span = document.createElement("span");
            span.className = "scan-thumb-placeholder";
            span.textContent = "Preview unavailable";
            img.replaceWith(span);
          }, { once: true });
        });
      }

      async function fetchScans() {
        const risk = el("filter-risk").value;
        const family = el("filter-family").value;
        const source = el("filter-source").value;
        const q = el("filter-search").value.trim();

        const params = new URLSearchParams();
        if (risk) params.set("risk_level", risk);
        if (family) params.set("family", family);
        if (source) params.set("source_type", source);
        if (q) params.set("q", q);
        params.set("limit", "200");

        const errorBanner = el("triage-error");
        try {
          const [allResp, filteredResp] = await Promise.all([
            fetch("/api/scans?limit=500", { cache: "no-store" }),
            params.toString() === "limit=200"
              ? Promise.resolve(null)
              : fetch(`/api/scans?${params.toString()}`, { cache: "no-store" }),
          ]);

          if (!allResp.ok) {
            throw new Error(`HTTP ${allResp.status}`);
          }
          const allPayload = await allResp.json();
          const allList = Array.isArray(allPayload) ? allPayload : (Array.isArray(allPayload.scans) ? allPayload.scans : []);
          state.allScans = allList;

          if (filteredResp) {
            if (!filteredResp.ok) throw new Error(`HTTP ${filteredResp.status}`);
            const fPayload = await filteredResp.json();
            state.filteredScans = Array.isArray(fPayload) ? fPayload : (Array.isArray(fPayload.scans) ? fPayload.scans : []);
          } else {
            state.filteredScans = allList;
          }

          errorBanner.classList.remove("visible");
          setApiStatus("online", `${allList.length} scan${allList.length === 1 ? "" : "s"} indexed`);
          populateFamilyFilter(allList);
          updateKpis(allList);
          renderScans(state.filteredScans);
        } catch (err) {
          errorBanner.classList.add("visible");
          el("triage-error-text").textContent = `Could not load scans from /api/scans (${err.message || "network error"}).`;
          setApiStatus("error", "API unreachable");
          updateKpis(state.allScans);
          renderScans(state.filteredScans);
        }
      }

      /* Forensic Inspector Modal */
      async function openInspector(scanId) {
        if (!scanId) return;
        let scan = state.filteredScans.find((s) => s.scan_id === scanId)
          || state.allScans.find((s) => s.scan_id === scanId)
          || null;

        try {
          const resp = await fetch(`/api/scans/${encodeURIComponent(scanId)}`, { cache: "no-store" });
          if (resp.ok) {
            const detail = await resp.json();
            if (detail && detail.scan_id) scan = detail;
          }
        } catch (_) {
          // Fall back to cached scan summary
        }

        if (!scan) {
          showToast("Scan record not found.");
          return;
        }

        state.selectedScan = scan;
        const score = normalizeRiskScore(scan.risk_score);
        const pct = score * 100;
        const lvl = getRiskLevel(score, scan.risk_level);
        const lvlCls = lvl.toLowerCase();
        const blob = isBlobCapture(scan);

        el("inspector-title").textContent = scan.filename || scan.scan_id;
        el("inspector-subtitle").textContent = scan.source_url || `scan_id: ${scan.scan_id}`;
        el("inspector-blob-badge").style.display = blob ? "inline-flex" : "none";
        el("inspector-source-badge").textContent = scan.source_type || "upload";

        const riskBadge = el("inspector-risk-badge");
        riskBadge.className = `badge badge-${lvlCls}`;
        riskBadge.textContent = `${lvl} Risk`;

        el("inspector-family-pill").textContent = scan.family || "Unknown";

        const bigScore = el("inspector-risk-score");
        bigScore.className = `risk-big ${lvlCls}`;
        bigScore.textContent = `${pct.toFixed(1)}%`;

        const riskLabel = el("inspector-risk-label");
        riskLabel.className = `badge badge-${lvlCls}`;
        riskLabel.textContent = lvl;

        const riskFill = el("inspector-risk-fill");
        riskFill.className = `risk-fill ${lvlCls}`;
        riskFill.style.width = `${pct.toFixed(1)}%`;

        // 4 Forensic Image Panels (object-fit: contain)
        document.querySelectorAll("#evidence-grid .evidence-stage").forEach((stage) => {
          const kind = stage.dataset.kind;
          const label = stage.dataset.label;
          const url = getArtifactUrl(scan, kind);
          stage.innerHTML = "";
          stage.classList.remove("empty");
          stage.onclick = null;

          if (!url) {
            stage.classList.add("empty");
            stage.textContent = `No ${kind} image`;
            return;
          }

          const img = document.createElement("img");
          img.alt = label;
          img.src = url;
          img.onerror = () => {
            stage.innerHTML = "";
            stage.classList.add("empty");
            stage.textContent = `No ${kind} image`;
            stage.onclick = null;
          };
          stage.appendChild(img);
          stage.onclick = () => openLightbox(url, `${scan.filename || scan.scan_id} — ${label}`);
        });

        // 4-Class Probability Bars
        const probsContainer = el("inspector-probs");
        const probsObj = (scan.class_probs && typeof scan.class_probs === "object") ? scan.class_probs : {};
        const probEntries = Object.entries(probsObj);
        if (!probEntries.length) {
          probsContainer.innerHTML = `<div style="font-size:12.5px; color:var(--text-muted);">No class probability breakdown recorded.</div>`;
        } else {
          probEntries.sort((a, b) => formatProbPercent(b[1]) - formatProbPercent(a[1]));
          const maxPct = formatProbPercent(probEntries[0][1]);
          probsContainer.innerHTML = probEntries.map(([label, raw]) => {
            const p = formatProbPercent(raw);
            const isClean = /clean|cover|benign/i.test(label);
            const barCls = isClean ? "clean" : (p === maxPct && p >= 40 ? "top" : "");
            return `
              <div class="prob-row">
                <div class="prob-header">
                  <span class="prob-label">${escapeHtml(label)}</span>
                  <span class="prob-pct">${p.toFixed(1)}%</span>
                </div>
                <div class="prob-track">
                  <div class="prob-bar ${barCls}" style="width:${p.toFixed(1)}%;"></div>
                </div>
              </div>
            `;
          }).join("");
        }

        // Tile Metrics
        const metrics = (scan.forensic_metrics && typeof scan.forensic_metrics === "object") ? scan.forensic_metrics : {};
        const tileNested = (metrics.tile_metrics && typeof metrics.tile_metrics === "object") ? metrics.tile_metrics : {};
        const merged = Object.assign({}, metrics, tileNested);

        el("tile-scanned").textContent = formatMetricVal(pickMetric(merged, ["tiles_scanned", "Tiles Scanned", "num_tiles", "tiles"]));
        el("tile-hot-region").textContent = formatMetricVal(pickMetric(merged, ["hot_region", "Hot Region", "hot_tile", "hot_box"]));
        el("tile-cnn-max").textContent = formatMetricVal(pickMetric(merged, ["cnn_max", "CNN Max", "max_cnn", "tile_cnn_max"]));
        el("tile-kvml-max").textContent = formatMetricVal(pickMetric(merged, ["kv_ml_max", "kvml_max", "KV-ML Max", "max_kv_ml", "max_kvml"]));

        // Forensic Metrics Key-Value Grid
        const excludeKeys = new Set([
          "tile_metrics", "tiles_scanned", "num_tiles", "tiles",
          "hot_region", "hot_tile", "hot_box",
          "cnn_max", "max_cnn", "tile_cnn_max",
          "kv_ml_max", "kvml_max", "max_kv_ml", "max_kvml",
        ]);
        const metricRows = [];
        if (scan.width && scan.height) {
          metricRows.push(["Resolution", `${scan.width} × ${scan.height}`]);
        }
        if (scan.file_size) {
          metricRows.push(["File Size", formatBytes(scan.file_size)]);
        }
        for (const [k, v] of Object.entries(metrics)) {
          if (excludeKeys.has(k) || excludeKeys.has(k.toLowerCase())) continue;
          metricRows.push([humanizeKey(k), formatMetricVal(v)]);
        }
        const metricsContainer = el("inspector-metrics");
        if (!metricRows.length) {
          metricsContainer.innerHTML = `<div style="font-size:12.5px; color:var(--text-muted); grid-column:1/-1;">No additional forensic metrics recorded.</div>`;
        } else {
          metricsContainer.innerHTML = metricRows.map(([k, v]) => `
            <div class="metric-row">
              <span class="metric-key" title="${escapeHtml(k)}">${escapeHtml(k)}</span>
              <span class="metric-val">${escapeHtml(v)}</span>
            </div>
          `).join("");
        }

        // Read-only Extracted Payload Preview + IOC Tags (strict textContent)
        const payloadText = extractPayloadText(scan.payload_preview);
        const payloadEl = el("inspector-payload");
        const payloadBadge = el("inspector-payload-badge");
        if (payloadText) {
          payloadEl.textContent = payloadText;
          payloadBadge.className = "badge badge-payload";
          payloadBadge.textContent = "Extracted";
        } else {
          payloadEl.textContent = "No extracted payload available for this capture.";
          payloadBadge.className = "badge badge-neutral";
          payloadBadge.textContent = "None";
        }

        const iocTags = extractIocTags(scan, payloadText);
        const iocContainer = el("inspector-iocs");
        iocContainer.innerHTML = "";
        if (!iocTags.length) {
          const emptyIoc = document.createElement("span");
          emptyIoc.className = "ioc-empty";
          emptyIoc.textContent = "No IOCs detected in payload preview.";
          iocContainer.appendChild(emptyIoc);
        } else {
          iocTags.forEach((tag) => {
            const chip = document.createElement("span");
            chip.className = "ioc-tag";
            chip.textContent = tag;
            iocContainer.appendChild(chip);
          });
        }

        // Recommended forensic command & SHA-256
        const cmd = scan.recommended_command && String(scan.recommended_command).trim()
          ? String(scan.recommended_command).trim()
          : defaultRecommendedCommand(scan);
        el("inspector-command").textContent = cmd;
        el("inspector-sha256").textContent = scan.sha256 || "Unavailable";

        // Download Captured Image button
        const dlBtn = el("btn-download-captured");
        const origUrl = getArtifactUrl(scan, "original");
        if (origUrl) {
          dlBtn.href = origUrl;
          dlBtn.setAttribute("download", scan.filename || `capture_${scan.scan_id.slice(0, 8)}.png`);
          dlBtn.style.pointerEvents = "auto";
          dlBtn.style.opacity = "1";
        } else {
          dlBtn.href = "#";
          dlBtn.removeAttribute("download");
          dlBtn.style.pointerEvents = "none";
          dlBtn.style.opacity = "0.5";
        }

        el("inspector-footer-meta").textContent = `ID: ${scan.scan_id} · Captured ${formatTimestamp(scan.created_at)}`;
        el("inspector-backdrop").classList.add("open");
      }

      function closeInspector() {
        el("inspector-backdrop").classList.remove("open");
        state.selectedScan = null;
      }

      function openLightbox(src, caption) {
        el("lightbox-img").src = src;
        el("lightbox-caption").textContent = caption || "";
        el("lightbox").classList.add("open");
      }

      function closeLightbox() {
        el("lightbox").classList.remove("open");
        el("lightbox-img").src = "";
      }

      async function copyText(text, label) {
        if (!text || text === "Unavailable") {
          showToast(`No ${label} to copy.`);
          return;
        }
        try {
          await navigator.clipboard.writeText(text);
          showToast(`${label} copied to clipboard.`);
        } catch (_) {
          const area = document.createElement("textarea");
          area.value = text;
          area.style.position = "fixed";
          area.style.opacity = "0";
          document.body.appendChild(area);
          area.select();
          try { document.execCommand("copy"); showToast(`${label} copied.`); }
          catch (__) { showToast("Copy failed."); }
          area.remove();
        }
      }

      /* Clear History */
      function openConfirmClear() {
        el("confirm-backdrop").classList.add("open");
      }

      function closeConfirmClear() {
        el("confirm-backdrop").classList.remove("open");
      }

      async function executeClearHistory() {
        const btn = el("confirm-accept");
        btn.disabled = true;
        try {
          let resp = await fetch("/api/scans", { method: "DELETE" });
          if (resp.status === 405 || resp.status === 404) {
            resp = await fetch("/api/scans/clear", { method: "POST" });
          }
          if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
          closeConfirmClear();
          showToast("Scan history cleared.");
          await fetchScans();
        } catch (err) {
          showToast(`Failed to clear history: ${err.message || "error"}`);
        } finally {
          btn.disabled = false;
        }
      }

      /* Event Wiring */
      el("filter-risk").addEventListener("change", fetchScans);
      el("filter-family").addEventListener("change", fetchScans);
      el("filter-source").addEventListener("change", fetchScans);
      el("filter-search").addEventListener("input", () => {
        clearTimeout(state.searchTimer);
        state.searchTimer = setTimeout(fetchScans, 220);
      });
      el("btn-refresh").addEventListener("click", () => {
        fetchScans();
        showToast("Refreshed.");
      });
      el("btn-retry-fetch").addEventListener("click", fetchScans);
      el("btn-clear-history").addEventListener("click", openConfirmClear);
      el("confirm-close").addEventListener("click", closeConfirmClear);
      el("confirm-cancel").addEventListener("click", closeConfirmClear);
      el("confirm-accept").addEventListener("click", executeClearHistory);
      el("confirm-backdrop").addEventListener("click", (e) => {
        if (e.target === el("confirm-backdrop")) closeConfirmClear();
      });

      el("inspector-close").addEventListener("click", closeInspector);
      el("inspector-close-footer").addEventListener("click", closeInspector);
      el("inspector-backdrop").addEventListener("click", (e) => {
        if (e.target === el("inspector-backdrop")) closeInspector();
      });
      el("lightbox").addEventListener("click", closeLightbox);

      el("btn-copy-cmd").addEventListener("click", () => copyText(el("inspector-command").textContent, "Command"));
      el("btn-copy-sha").addEventListener("click", () => copyText(el("inspector-sha256").textContent, "SHA-256"));

      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") {
          if (el("lightbox").classList.contains("open")) closeLightbox();
          else if (el("confirm-backdrop").classList.contains("open")) closeConfirmClear();
          else if (el("inspector-backdrop").classList.contains("open")) closeInspector();
        }
      });

      /* Initial Load */
      renderBenchmarkTables(null);
      fetchScans();
      loadBenchmarks();
    })();
  </script>
</body>
</html>
"""
