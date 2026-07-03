#!/usr/bin/env python
from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/html/panel_e_pseudobulk_volcano_gene_review.html"

INPUTS = {
    "Rod": ROOT
    / "results/tables/panel_e_rod_pseudobulk_volcano_exclude_leiden30_86_pct025/"
    / "rod_pseudobulk_control_vs_injured_deg_significant_pct025_outlier_ordered.csv",
    "Cones": ROOT
    / "results/tables/panel_e_cones_pseudobulk_volcano_pct025/"
    / "cones_pseudobulk_control_vs_injured_deg_significant_pct025_outlier_ordered.csv",
    "RGC": ROOT
    / "results/tables/panel_e_rgc_pseudobulk_volcano_pct025/"
    / "rgc_pseudobulk_control_vs_injured_deg_significant_pct025_outlier_ordered.csv",
    "AC": ROOT
    / "results/tables/panel_e_ac_pseudobulk_volcano_pct025/"
    / "ac_pseudobulk_control_vs_injured_deg_significant_pct025_outlier_ordered.csv",
    "BC": ROOT
    / "results/tables/panel_e_bc_pseudobulk_volcano_pct025/"
    / "bc_pseudobulk_control_vs_injured_deg_significant_pct025_outlier_ordered.csv",
    "HC": ROOT
    / "results/tables/panel_e_hc_pseudobulk_volcano_pct025/"
    / "hc_pseudobulk_control_vs_injured_deg_significant_pct025_outlier_ordered.csv",
}


def float_value(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, "nan"))
    except ValueError:
        return float("nan")


def load_rows(path: Path) -> list[dict[str, object]]:
    rows = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                {
                    "rank": int(row["outlier_rank"]),
                    "gene": row["gene"],
                    "direction": row["direction"],
                    "log2fc": float_value(row, "pseudobulk_log2FC_injured_vs_control"),
                    "padj": float_value(row, "p_adj"),
                    "neglog10": float_value(row, "minus_log10_p_adj"),
                    "pctControl": float_value(row, "pct_in_control_cells"),
                    "pctInjured": float_value(row, "pct_in_injured_cells"),
                    "meanControl": float_value(row, "mean_pseudobulk_control"),
                    "meanInjured": float_value(row, "mean_pseudobulk_injured"),
                }
            )
    return rows


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    data = {cell_type: load_rows(path) for cell_type, path in INPUTS.items()}
    counts = {cell_type: len(rows) for cell_type, rows in data.items()}

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Panel E pseudobulk volcano gene review</title>
  <style>
    :root {{
      --ink: #202124;
      --muted: #5f6368;
      --line: #d9dde3;
      --soft: #f6f8fb;
      --injured: #d95f02;
      --control: #1b9e77;
      --accent: #2457c5;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: white;
    }}
    header {{
      position: sticky;
      top: 0;
      z-index: 3;
      background: rgba(255, 255, 255, 0.96);
      border-bottom: 1px solid var(--line);
      padding: 14px 22px 12px;
      backdrop-filter: blur(8px);
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 22px;
      font-weight: 650;
      letter-spacing: 0;
    }}
    .meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px 14px;
      color: var(--muted);
      font-size: 13px;
    }}
    main {{ padding: 18px 22px 32px; }}
    .tabs {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 14px;
    }}
    button, .link-button {{
      border: 1px solid var(--line);
      background: white;
      color: var(--ink);
      border-radius: 6px;
      padding: 8px 11px;
      font-size: 14px;
      cursor: pointer;
      text-decoration: none;
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }}
    button.active {{
      color: white;
      background: var(--accent);
      border-color: var(--accent);
    }}
    .controls {{
      display: grid;
      grid-template-columns: minmax(220px, 1fr) 190px 190px 140px;
      gap: 10px;
      margin: 10px 0 14px;
      align-items: end;
    }}
    label {{
      display: grid;
      gap: 5px;
      color: var(--muted);
      font-size: 12px;
      font-weight: 600;
    }}
    input, select, textarea {{
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 8px 9px;
      color: var(--ink);
      background: white;
      font: inherit;
      font-size: 14px;
    }}
    .layout {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) 320px;
      gap: 16px;
      align-items: start;
    }}
    .table-wrap {{
      border: 1px solid var(--line);
      border-radius: 8px;
      overflow: auto;
      max-height: calc(100vh - 210px);
    }}
    table {{
      width: 100%;
      border-collapse: separate;
      border-spacing: 0;
      font-size: 13px;
      min-width: 980px;
    }}
    thead th {{
      position: sticky;
      top: 0;
      z-index: 2;
      background: var(--soft);
      border-bottom: 1px solid var(--line);
      color: #3c4043;
      font-weight: 650;
      text-align: left;
      padding: 8px;
      white-space: nowrap;
    }}
    tbody td {{
      border-bottom: 1px solid #edf0f4;
      padding: 7px 8px;
      vertical-align: middle;
      white-space: nowrap;
    }}
    tbody tr:hover {{ background: #f9fbff; }}
    .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .gene {{
      font-weight: 650;
      font-size: 14px;
    }}
    .pill {{
      display: inline-flex;
      padding: 3px 7px;
      border-radius: 999px;
      color: white;
      font-size: 12px;
      line-height: 1;
    }}
    .injured {{ background: var(--injured); }}
    .control {{ background: var(--control); }}
    .zfin {{
      color: var(--accent);
      text-decoration: none;
      font-weight: 600;
    }}
    aside {{
      position: sticky;
      top: 104px;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      background: white;
    }}
    aside h2 {{
      margin: 0 0 8px;
      font-size: 16px;
    }}
    .selected-count {{
      color: var(--muted);
      font-size: 13px;
      margin-bottom: 10px;
    }}
    textarea {{
      height: 210px;
      resize: vertical;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
    }}
    .aside-actions {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
      margin-top: 9px;
    }}
    .note {{
      margin-top: 10px;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.35;
    }}
    .empty {{
      padding: 28px;
      color: var(--muted);
      text-align: center;
    }}
    @media (max-width: 950px) {{
      .controls {{ grid-template-columns: 1fr 1fr; }}
      .layout {{ grid-template-columns: 1fr; }}
      aside {{ position: static; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>Panel E pseudobulk volcano gene review</h1>
    <div class="meta">
      <span>Ordered by volcano outlier rank: adjusted p-value, then absolute pseudobulk log2FC.</span>
      <span>{" | ".join(f"{cell_type}: {count} genes" for cell_type, count in counts.items())}</span>
    </div>
  </header>
  <main>
    <div class="tabs" id="tabs"></div>
    <div class="controls">
      <label>Search gene
        <input id="search" type="search" placeholder="e.g. nr2e3, gnat, rpl" />
      </label>
      <label>Direction
        <select id="direction">
          <option value="all">All directions</option>
          <option value="higher_in_injured">Higher in injured</option>
          <option value="higher_in_control">Higher in Control</option>
        </select>
      </label>
      <label>Show top N
        <select id="limit">
          <option value="50">Top 50</option>
          <option value="100" selected>Top 100</option>
          <option value="200">Top 200</option>
          <option value="all">All</option>
        </select>
      </label>
      <button id="clearFilters">Clear filters</button>
    </div>
    <div class="layout">
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Pick</th>
              <th>Rank</th>
              <th>Gene</th>
              <th>Direction</th>
              <th class="num">log2FC</th>
              <th class="num">FDR</th>
              <th class="num">-log10 FDR</th>
              <th class="num">% Ctrl</th>
              <th class="num">% Inj</th>
              <th class="num">Mean Ctrl</th>
              <th class="num">Mean Inj</th>
              <th>ZFIN</th>
            </tr>
          </thead>
          <tbody id="rows"></tbody>
        </table>
      </div>
      <aside>
        <h2>Selected genes</h2>
        <div class="selected-count" id="selectedCount"></div>
        <textarea id="selectedText" readonly></textarea>
        <div class="aside-actions">
          <button id="copySelected">Copy</button>
          <button id="clearSelected">Clear</button>
        </div>
        <div class="note">
          Selections are saved in this browser only. Use the ZFIN links to inspect gene meaning, then copy the selected list back to the analysis.
        </div>
      </aside>
    </div>
  </main>
  <script>
    const DATA = {json.dumps(data, separators=(",", ":"))};
    const CELL_TYPES = Object.keys(DATA);
    const STORAGE_KEY = "panel_e_pseudobulk_gene_review_selected_v1";
    let currentCellType = CELL_TYPES[0];
    let selected = loadSelected();

    const tabs = document.getElementById("tabs");
    const rows = document.getElementById("rows");
    const search = document.getElementById("search");
    const direction = document.getElementById("direction");
    const limit = document.getElementById("limit");
    const selectedText = document.getElementById("selectedText");
    const selectedCount = document.getElementById("selectedCount");

    function loadSelected() {{
      try {{
        const parsed = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");
        for (const ct of CELL_TYPES) {{
          if (!Array.isArray(parsed[ct])) parsed[ct] = [];
        }}
        return parsed;
      }} catch {{
        return Object.fromEntries(CELL_TYPES.map(ct => [ct, []]));
      }}
    }}

    function saveSelected() {{
      localStorage.setItem(STORAGE_KEY, JSON.stringify(selected));
    }}

    function fmt(value, digits = 3) {{
      if (value === null || value === undefined || Number.isNaN(value)) return "";
      const n = Number(value);
      if (Math.abs(n) > 0 && Math.abs(n) < 0.001) return n.toExponential(2);
      return n.toFixed(digits);
    }}

    function fmtP(value) {{
      const n = Number(value);
      if (!Number.isFinite(n)) return "";
      if (n < 0.001) return n.toExponential(2);
      return n.toFixed(4);
    }}

    function zfinUrl(gene) {{
      return "https://zfin.org/search?category=Any&q=" + encodeURIComponent(gene);
    }}

    function renderTabs() {{
      tabs.innerHTML = "";
      for (const ct of CELL_TYPES) {{
        const button = document.createElement("button");
        button.textContent = `${{ct}} (${{DATA[ct].length}})`;
        button.className = ct === currentCellType ? "active" : "";
        button.addEventListener("click", () => {{
          currentCellType = ct;
          renderTabs();
          renderRows();
          renderSelected();
        }});
        tabs.appendChild(button);
      }}
    }}

    function filteredRows() {{
      const q = search.value.trim().toLowerCase();
      const dir = direction.value;
      let out = DATA[currentCellType].filter(row => {{
        if (q && !row.gene.toLowerCase().includes(q)) return false;
        if (dir !== "all" && row.direction !== dir) return false;
        return true;
      }});
      if (limit.value !== "all") out = out.slice(0, Number(limit.value));
      return out;
    }}

    function renderRows() {{
      const visible = filteredRows();
      rows.innerHTML = "";
      if (!visible.length) {{
        const tr = document.createElement("tr");
        tr.innerHTML = `<td colspan="12" class="empty">No genes match the current filters.</td>`;
        rows.appendChild(tr);
        return;
      }}
      const picked = new Set(selected[currentCellType] || []);
      for (const row of visible) {{
        const tr = document.createElement("tr");
        const dirClass = row.direction === "higher_in_injured" ? "injured" : "control";
        const dirText = row.direction === "higher_in_injured" ? "Injured" : "Control";
        tr.innerHTML = `
          <td><input type="checkbox" data-gene="${{row.gene}}" ${{picked.has(row.gene) ? "checked" : ""}} /></td>
          <td class="num">${{row.rank}}</td>
          <td class="gene">${{row.gene}}</td>
          <td><span class="pill ${{dirClass}}">${{dirText}}</span></td>
          <td class="num">${{fmt(row.log2fc, 3)}}</td>
          <td class="num">${{fmtP(row.padj)}}</td>
          <td class="num">${{fmt(row.neglog10, 2)}}</td>
          <td class="num">${{fmt(row.pctControl * 100, 1)}}</td>
          <td class="num">${{fmt(row.pctInjured * 100, 1)}}</td>
          <td class="num">${{fmt(row.meanControl, 3)}}</td>
          <td class="num">${{fmt(row.meanInjured, 3)}}</td>
          <td><a class="zfin" href="${{zfinUrl(row.gene)}}" target="_blank" rel="noopener">ZFIN</a></td>
        `;
        rows.appendChild(tr);
      }}
      rows.querySelectorAll('input[type="checkbox"]').forEach(box => {{
        box.addEventListener("change", event => {{
          const gene = event.target.dataset.gene;
          const list = selected[currentCellType] || [];
          if (event.target.checked) {{
            if (!list.includes(gene)) list.push(gene);
          }} else {{
            const idx = list.indexOf(gene);
            if (idx >= 0) list.splice(idx, 1);
          }}
          selected[currentCellType] = list;
          saveSelected();
          renderSelected();
        }});
      }});
    }}

    function renderSelected() {{
      const lines = [];
      for (const ct of CELL_TYPES) {{
        const genes = selected[ct] || [];
        lines.push(`${{ct}} (${{genes.length}}):`);
        lines.push(genes.join(", "));
        lines.push("");
      }}
      selectedText.value = lines.join("\\n").trim();
      selectedCount.textContent = `${{(selected[currentCellType] || []).length}} selected for ${{currentCellType}}`;
    }}

    search.addEventListener("input", renderRows);
    direction.addEventListener("change", renderRows);
    limit.addEventListener("change", renderRows);
    document.getElementById("clearFilters").addEventListener("click", () => {{
      search.value = "";
      direction.value = "all";
      limit.value = "100";
      renderRows();
    }});
    document.getElementById("copySelected").addEventListener("click", async () => {{
      await navigator.clipboard.writeText(selectedText.value);
    }});
    document.getElementById("clearSelected").addEventListener("click", () => {{
      selected[currentCellType] = [];
      saveSelected();
      renderRows();
      renderSelected();
    }});

    renderTabs();
    renderRows();
    renderSelected();
  </script>
</body>
</html>
"""
    OUTPUT.write_text(html, encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
