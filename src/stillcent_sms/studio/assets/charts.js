/* StillCent Dataset Studio — Zero-CDN Interactive SVG Charting Library */
(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  const DEFAULT_PALETTE = [
    "#0F766E", "#C2410C", "#4338CA", "#9333EA", "#0369A1",
    "#B45309", "#15803D", "#BE123C", "#4F46E5", "#0E7490",
    "#A16207", "#6D28D9", "#3F6212", "#9F1239", "#57534E",
  ];

  function svgEl(tag, attrs, text) {
    const el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      Object.entries(attrs).forEach(([k, v]) => {
        if (v !== undefined && v !== null) {
          el.setAttribute(k, String(v));
        }
      });
    }
    if (text !== undefined) {
      el.textContent = String(text);
    }
    return el;
  }

  function clearNode(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function formatInt(n) {
    return Number(n || 0).toLocaleString();
  }

  function formatPct(num, den) {
    if (!den) return "0.0%";
    return ((num / den) * 100).toFixed(1) + "%";
  }

  function getTooltip() {
    return document.getElementById("chart-tooltip");
  }

  function showTooltip(evt, lines) {
    const tip = getTooltip();
    if (!tip) return;
    clearNode(tip);
    lines.forEach((line, idx) => {
      const div = document.createElement("div");
      if (idx === 0) div.style.fontWeight = "700";
      div.textContent = line;
      tip.appendChild(div);
    });
    tip.hidden = false;
    moveTooltip(evt);
  }

  function moveTooltip(evt) {
    const tip = getTooltip();
    if (!tip || tip.hidden) return;
    const pad = 14;
    const rect = tip.getBoundingClientRect();
    let left = evt.clientX + pad;
    let top = evt.clientY + pad;
    if (left + rect.width > window.innerWidth - 8) {
      left = Math.max(8, evt.clientX - rect.width - pad);
    }
    if (top + rect.height > window.innerHeight - 8) {
      top = Math.max(8, evt.clientY - rect.height - pad);
    }
    tip.style.left = left + "px";
    tip.style.top = top + "px";
  }

  function hideTooltip() {
    const tip = getTooltip();
    if (tip) tip.hidden = true;
  }

  function renderEmpty(container, message) {
    clearNode(container);
    const div = document.createElement("div");
    div.className = "chart-empty";
    div.textContent = message || "No data available.";
    container.appendChild(div);
  }

  /* ==================== 1. DONUT / PIE CHART ==================== */

  function polarToCartesian(cx, cy, r, angleDeg) {
    const rad = ((angleDeg - 90) * Math.PI) / 180;
    return { x: cx + r * Math.cos(rad), y: cy + r * Math.sin(rad) };
  }

  function describeArc(cx, cy, rOuter, rInner, startAngle, endAngle) {
    const sweep = endAngle - startAngle;
    const largeArc = sweep > 180 ? 1 : 0;
    const p1 = polarToCartesian(cx, cy, rOuter, endAngle);
    const p2 = polarToCartesian(cx, cy, rOuter, startAngle);
    const p3 = polarToCartesian(cx, cy, rInner, startAngle);
    const p4 = polarToCartesian(cx, cy, rInner, endAngle);
    return [
      "M", p1.x, p1.y,
      "A", rOuter, rOuter, 0, largeArc, 0, p2.x, p2.y,
      "L", p3.x, p3.y,
      "A", rInner, rInner, 0, largeArc, 1, p4.x, p4.y,
      "Z",
    ].join(" ");
  }

  function renderDonut(container, items, opts) {
    const options = opts || {};
    const valid = (items || []).filter((d) => Number(d.value) > 0);
    const total = valid.reduce((acc, d) => acc + Number(d.value), 0);
    if (!valid.length || total <= 0) {
      renderEmpty(container, options.emptyMessage || "No rows to display.");
      return;
    }

    clearNode(container);
    const layout = document.createElement("div");
    layout.className = "donut-layout";

    const size = 200;
    const cx = size / 2;
    const cy = size / 2;
    const rOuter = 82;
    const rInner = 52;

    const svg = svgEl("svg", {
      viewBox: `0 0 ${size} ${size}`,
      width: "100%",
      height: String(size),
      role: "img",
      "aria-label": options.ariaLabel || "Composition donut chart",
    });

    const centerVal = svgEl("text", {
      x: cx,
      y: cy - 2,
      "text-anchor": "middle",
      "font-size": "20",
      "font-weight": "700",
      fill: "#1C1917",
    }, formatInt(total));

    const centerSub = svgEl("text", {
      x: cx,
      y: cy + 16,
      "text-anchor": "middle",
      "font-size": "10.5",
      "font-weight": "600",
      fill: "#78716C",
    }, options.centerLabel || "Total");

    const legend = document.createElement("div");
    legend.className = "donut-legend";

    let angle = 0;
    valid.forEach((item, idx) => {
      const value = Number(item.value);
      const frac = value / total;
      const sweep = Math.max(frac * 360, 0.5);
      const endAngle = idx === valid.length - 1 ? 360 : Math.min(360, angle + sweep);
      const color = item.color || DEFAULT_PALETTE[idx % DEFAULT_PALETTE.length];
      const isSelected = options.selectedKey && options.selectedKey === item.key;

      let shape;
      if (valid.length === 1 || sweep >= 359.9) {
        const ring = svgEl("circle", {
          cx,
          cy,
          r: (rOuter + rInner) / 2,
          fill: "none",
          stroke: color,
          "stroke-width": rOuter - rInner,
          class: "svg-interactive",
        });
        shape = ring;
      } else {
        const outerR = isSelected ? rOuter + 5 : rOuter;
        shape = svgEl("path", {
          d: describeArc(cx, cy, outerR, rInner, angle, endAngle),
          fill: color,
          stroke: "#FFFFFF",
          "stroke-width": isSelected ? "2" : "1.25",
          class: "svg-interactive",
        });
      }

      const handleEnter = (evt) => {
        centerVal.textContent = formatInt(value);
        centerSub.textContent = formatPct(value, total);
        showTooltip(evt, [
          item.label || item.key,
          `${formatInt(value)} (${formatPct(value, total)})`,
          item.subtitle || "Click to filter explorer",
        ]);
      };
      const handleLeave = () => {
        centerVal.textContent = formatInt(total);
        centerSub.textContent = options.centerLabel || "Total";
        hideTooltip();
      };
      const handleClick = () => {
        hideTooltip();
        if (options.onSelect) options.onSelect(item);
      };

      shape.addEventListener("mouseenter", handleEnter);
      shape.addEventListener("mousemove", moveTooltip);
      shape.addEventListener("mouseleave", handleLeave);
      shape.addEventListener("click", handleClick);
      svg.appendChild(shape);

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "donut-legend-item" + (isSelected ? " is-selected" : "");
      const left = document.createElement("span");
      left.className = "legend-left";
      const dot = document.createElement("span");
      dot.className = "legend-dot";
      dot.style.background = color;
      const text = document.createElement("span");
      text.className = "legend-text";
      text.textContent = item.label || item.key;
      left.appendChild(dot);
      left.appendChild(text);

      const num = document.createElement("span");
      num.className = "legend-num";
      num.textContent = `${formatInt(value)} · ${formatPct(value, total)}`;

      btn.appendChild(left);
      btn.appendChild(num);
      btn.addEventListener("mouseenter", () => {
        centerVal.textContent = formatInt(value);
        centerSub.textContent = formatPct(value, total);
      });
      btn.addEventListener("mouseleave", () => {
        centerVal.textContent = formatInt(total);
        centerSub.textContent = options.centerLabel || "Total";
      });
      btn.addEventListener("click", handleClick);
      legend.appendChild(btn);

      angle = endAngle;
    });

    svg.appendChild(centerVal);
    svg.appendChild(centerSub);
    layout.appendChild(svg);
    layout.appendChild(legend);
    container.appendChild(layout);
  }

  /* ==================== 2. FUNNEL CHART ==================== */

  function renderFunnel(container, stages, opts) {
    const options = opts || {};
    const rows = (stages || []).filter((s) => s && s.label);
    if (!rows.length) {
      renderEmpty(container, options.emptyMessage || "No funnel data.");
      return;
    }

    const maxVal = Math.max(1, ...rows.map((r) => Number(r.value) || 0));
    clearNode(container);

    const rowH = 34;
    const padTop = 8;
    const labelW = 148;
    const valueW = 92;
    const width = 540;
    const barMaxW = width - labelW - valueW - 16;
    const height = padTop + rows.length * rowH + 6;

    const svg = svgEl("svg", {
      viewBox: `0 0 ${width} ${height}`,
      width: "100%",
      height: String(height),
      role: "img",
      "aria-label": options.ariaLabel || "Prefilter and labeling funnel",
    });

    rows.forEach((stage, idx) => {
      const y = padTop + idx * rowH;
      const val = Number(stage.value) || 0;
      const pct = maxVal > 0 ? (val / maxVal) * 100 : 0;
      const barW = Math.max(val > 0 ? 4 : 0, (val / maxVal) * barMaxW);
      const color = stage.color || DEFAULT_PALETTE[idx % DEFAULT_PALETTE.length];

      const g = svgEl("g", { class: stage.clickable === false ? "" : "svg-interactive" });

      g.appendChild(svgEl("text", {
        x: labelW - 10,
        y: y + 17,
        "text-anchor": "end",
        "font-size": "12",
        "font-weight": "600",
        fill: "#1C1917",
      }, stage.label));

      g.appendChild(svgEl("rect", {
        x: labelW,
        y: y + 4,
        width: barMaxW,
        height: 20,
        rx: 5,
        fill: "#F3EFE8",
      }));

      if (barW > 0) {
        g.appendChild(svgEl("rect", {
          x: labelW,
          y: y + 4,
          width: barW,
          height: 20,
          rx: 5,
          fill: color,
        }));
      }

      g.appendChild(svgEl("text", {
        x: labelW + barMaxW + 10,
        y: y + 17,
        "text-anchor": "start",
        "font-size": "11.5",
        "font-weight": "600",
        fill: "#57534E",
      }, `${formatInt(val)} (${pct.toFixed(0)}%)`));

      g.addEventListener("mouseenter", (evt) => {
        showTooltip(evt, [
          stage.label,
          `${formatInt(val)} rows (${pct.toFixed(1)}% of total)`,
          stage.subtitle || (stage.clickable === false ? "" : "Click to filter explorer"),
        ].filter(Boolean));
      });
      g.addEventListener("mousemove", moveTooltip);
      g.addEventListener("mouseleave", hideTooltip);
      if (stage.clickable !== false && options.onSelect) {
        g.addEventListener("click", () => {
          hideTooltip();
          options.onSelect(stage);
        });
      }

      svg.appendChild(g);
    });

    container.appendChild(svg);
  }

  /* ==================== 3. DUAL PARETO COVERAGE CHART ==================== */

  function renderPareto(container, points, opts) {
    const options = opts || {};
    const list = (points || []).slice(0, 20);
    if (!list.length) {
      renderEmpty(container, options.emptyMessage || "No template coverage data.");
      return;
    }

    clearNode(container);
    const width = 540;
    const height = 230;
    const margin = { top: 18, right: 44, bottom: 34, left: 48 };
    const plotW = width - margin.left - margin.right;
    const plotH = height - margin.top - margin.bottom;

    const maxBar = Math.max(
      1,
      ...list.map((p) => Number(p.cumulative_rows ?? p.row_count ?? p.count ?? 0))
    );

    const svg = svgEl("svg", {
      viewBox: `0 0 ${width} ${height}`,
      width: "100%",
      height: String(height),
      role: "img",
      "aria-label": options.ariaLabel || "Template cumulative Pareto chart",
    });

    // Horizontal reference gridlines for cumulative % (25%, 50%, 80%, 100%)
    [25, 50, 80, 100].forEach((pct) => {
      const y = margin.top + plotH * (1 - pct / 100);
      svg.appendChild(svgEl("line", {
        x1: margin.left,
        x2: margin.left + plotW,
        y1: y,
        y2: y,
        stroke: pct === 80 ? "#C2410C" : "#E4DED3",
        "stroke-dasharray": pct === 80 ? "4 3" : "2 3",
        "stroke-width": pct === 80 ? "1.1" : "0.9",
      }));
      svg.appendChild(svgEl("text", {
        x: margin.left + plotW + 6,
        y: y + 4,
        "font-size": "10",
        fill: pct === 80 ? "#C2410C" : "#78716C",
        "font-weight": pct === 80 ? "700" : "500",
      }, pct + "%"));
    });

    const step = plotW / list.length;
    const barW = Math.max(6, Math.min(24, step * 0.65));
    const polyPts = [];

    list.forEach((pt, idx) => {
      const count = Number(pt.cumulative_rows ?? pt.row_count ?? pt.count ?? 0);
      const cumPct = Number(pt.coverage_pct ?? pt.cumulative_pct ?? pt.cum_pct ?? 0);
      const rankNum = pt.templates ?? pt.rank ?? pt.top_n ?? (idx + 1);
      const cx = margin.left + step * idx + step / 2;
      const barH = (count / maxBar) * plotH;
      const barY = margin.top + plotH - barH;

      const rect = svgEl("rect", {
        x: cx - barW / 2,
        y: barY,
        width: barW,
        height: Math.max(2, barH),
        rx: 3,
        fill: "#0F766E",
        opacity: "0.78",
        class: "svg-interactive",
      });

      const label = pt.label || `Top ${rankNum} templates`;
      rect.addEventListener("mouseenter", (evt) => {
        showTooltip(evt, [
          label,
          `Cumulative rows: ${formatInt(count)}`,
          `Coverage: ${cumPct.toFixed(1)}%`,
        ]);
      });
      rect.addEventListener("mousemove", moveTooltip);
      rect.addEventListener("mouseleave", hideTooltip);
      svg.appendChild(rect);

      const lineY = margin.top + plotH * (1 - Math.min(100, Math.max(0, cumPct)) / 100);
      polyPts.push({ x: cx, y: lineY, label, count, cumPct });

      if (list.length <= 12 || idx % 2 === 0 || idx === list.length - 1) {
        svg.appendChild(svgEl("text", {
          x: cx,
          y: margin.top + plotH + 16,
          "text-anchor": "middle",
          "font-size": "10",
          fill: "#78716C",
        }, String(rankNum)));
      }
    });

    if (polyPts.length > 1) {
      svg.appendChild(svgEl("polyline", {
        points: polyPts.map((p) => `${p.x},${p.y}`).join(" "),
        fill: "none",
        stroke: "#C2410C",
        "stroke-width": "2.2",
        "stroke-linejoin": "round",
      }));
    }

    polyPts.forEach((p) => {
      const dot = svgEl("circle", {
        cx: p.x,
        cy: p.y,
        r: "3.5",
        fill: "#FFFFFF",
        stroke: "#C2410C",
        "stroke-width": "2",
        class: "svg-interactive",
      });
      dot.addEventListener("mouseenter", (evt) => {
        showTooltip(evt, [
          p.label,
          `Rows: ${formatInt(p.count)}`,
          `Cumulative: ${p.cumPct.toFixed(1)}%`,
        ]);
      });
      dot.addEventListener("mousemove", moveTooltip);
      dot.addEventListener("mouseleave", hideTooltip);
      svg.appendChild(dot);
    });

    // Left axis max label
    svg.appendChild(svgEl("text", {
      x: margin.left - 6,
      y: margin.top + 8,
      "text-anchor": "end",
      "font-size": "10",
      fill: "#78716C",
    }, formatInt(maxBar)));
    svg.appendChild(svgEl("text", {
      x: margin.left - 6,
      y: margin.top + plotH,
      "text-anchor": "end",
      "font-size": "10",
      fill: "#78716C",
    }, "0"));

    container.appendChild(svg);
  }

  /* ==================== 4. HORIZONTAL BAR CHART ==================== */

  function renderHorizontalBars(container, items, opts) {
    const options = opts || {};
    const list = (items || []).slice(0, options.maxItems || 12);
    if (!list.length) {
      renderEmpty(container, options.emptyMessage || "No items to display.");
      return;
    }

    clearNode(container);
    const maxVal = options.fixedMax || Math.max(1, ...list.map((d) => Number(d.value) || 0));
    const width = 540;
    const labelW = options.labelWidth || 156;
    const valW = 74;
    const barMaxW = width - labelW - valW - 14;
    const rowH = 27;
    const height = list.length * rowH + 10;

    const svg = svgEl("svg", {
      viewBox: `0 0 ${width} ${height}`,
      width: "100%",
      height: String(height),
      role: "img",
      "aria-label": options.ariaLabel || "Horizontal bar chart",
    });

    const maxChars = Math.max(10, Math.floor((labelW - 14) / 6.8));

    list.forEach((item, idx) => {
      const y = 4 + idx * rowH;
      const val = Number(item.value) || 0;
      const barW = Math.max(val > 0 ? 3 : 0, (val / maxVal) * barMaxW);
      const isSelected = options.selectedKey && options.selectedKey === item.key;
      const color = isSelected
        ? "#1C1917"
        : item.color || options.color || DEFAULT_PALETTE[idx % DEFAULT_PALETTE.length];

      const g = svgEl("g", { class: options.onSelect ? "svg-interactive" : "" });
      const rawLabel = String(item.label || item.key || "");
      const truncLabel = rawLabel.length > maxChars ? rawLabel.slice(0, maxChars - 1) + "…" : rawLabel;

      g.appendChild(svgEl("text", {
        x: labelW - 8,
        y: y + 15,
        "text-anchor": "end",
        "font-size": "11.5",
        "font-weight": isSelected ? "700" : "500",
        fill: "#1C1917",
      }, truncLabel));

      g.appendChild(svgEl("rect", {
        x: labelW,
        y: y + 4,
        width: barMaxW,
        height: 15,
        rx: 4,
        fill: "#F3EFE8",
      }));

      if (barW > 0) {
        g.appendChild(svgEl("rect", {
          x: labelW,
          y: y + 4,
          width: barW,
          height: 15,
          rx: 4,
          fill: color,
        }));
      }

      const displayVal = options.valueFormatter ? options.valueFormatter(val, item) : formatInt(val);
      g.appendChild(svgEl("text", {
        x: labelW + barMaxW + 8,
        y: y + 15,
        "text-anchor": "start",
        "font-size": "11.5",
        "font-weight": "600",
        fill: "#57534E",
      }, displayVal));

      g.addEventListener("mouseenter", (evt) => {
        showTooltip(evt, [
          rawLabel,
          displayVal,
          item.subtitle || (options.onSelect ? "Click to filter" : ""),
        ].filter(Boolean));
      });
      g.addEventListener("mousemove", moveTooltip);
      g.addEventListener("mouseleave", hideTooltip);
      if (options.onSelect) {
        g.addEventListener("click", () => {
          hideTooltip();
          options.onSelect(item);
        });
      }

      svg.appendChild(g);
    });

    container.appendChild(svg);
  }

  /* ==================== 5. VERTICAL TIMELINE CHART ==================== */

  function renderTimeline(container, points, opts) {
    const options = opts || {};
    const list = (points || []).filter((p) => p && p.month);
    if (!list.length) {
      renderEmpty(container, options.emptyMessage || "No timeline data.");
      return;
    }

    clearNode(container);
    const width = 540;
    const height = 225;
    const margin = { top: 16, right: 16, bottom: 38, left: 46 };
    const plotW = width - margin.left - margin.right;
    const plotH = height - margin.top - margin.bottom;
    const maxVal = Math.max(1, ...list.map((p) => Number(p.count) || 0));

    const svg = svgEl("svg", {
      viewBox: `0 0 ${width} ${height}`,
      width: "100%",
      height: String(height),
      role: "img",
      "aria-label": options.ariaLabel || "Monthly timeline chart",
    });

    [0, 0.5, 1].forEach((f) => {
      const y = margin.top + plotH * (1 - f);
      svg.appendChild(svgEl("line", {
        x1: margin.left,
        x2: margin.left + plotW,
        y1: y,
        y2: y,
        stroke: "#E4DED3",
        "stroke-dasharray": f === 0 ? "" : "2 3",
      }));
      svg.appendChild(svgEl("text", {
        x: margin.left - 6,
        y: y + 4,
        "text-anchor": "end",
        "font-size": "10",
        fill: "#78716C",
      }, formatInt(Math.round(maxVal * f))));
    });

    const step = plotW / list.length;
    const barW = Math.max(5, Math.min(26, step * 0.7));
    const labelEvery = Math.max(1, Math.ceil(list.length / 8));

    list.forEach((pt, idx) => {
      const val = Number(pt.count) || 0;
      const cx = margin.left + step * idx + step / 2;
      const h = (val / maxVal) * plotH;
      const y = margin.top + plotH - h;
      const isSelected = options.selectedKey && options.selectedKey === pt.month;

      const rect = svgEl("rect", {
        x: cx - barW / 2,
        y,
        width: barW,
        height: Math.max(2, h),
        rx: 3,
        fill: isSelected ? "#C2410C" : "#4338CA",
        opacity: isSelected ? "1" : "0.82",
        class: "svg-interactive",
      });

      rect.addEventListener("mouseenter", (evt) => {
        showTooltip(evt, [
          pt.month,
          `${formatInt(val)} rows`,
          "Click to filter by month",
        ]);
      });
      rect.addEventListener("mousemove", moveTooltip);
      rect.addEventListener("mouseleave", hideTooltip);
      rect.addEventListener("click", () => {
        hideTooltip();
        if (options.onSelect) options.onSelect(pt);
      });
      svg.appendChild(rect);

      if (idx % labelEvery === 0 || idx === list.length - 1) {
        svg.appendChild(svgEl("text", {
          x: cx,
          y: margin.top + plotH + 18,
          "text-anchor": "middle",
          "font-size": "10",
          fill: "#78716C",
        }, pt.month));
      }
    });

    container.appendChild(svg);
  }

  /* ==================== 6. GROUPED COMPARISON BAR CHART ==================== */

  function renderGroupedBars(container, groups, opts) {
    const options = opts || {};
    const list = (groups || []).filter((g) => g && g.label);
    if (!list.length) {
      renderEmpty(container, options.emptyMessage || "No benchmark runs to compare.");
      return;
    }

    clearNode(container);
    const width = 920;
    const height = 260;
    const margin = { top: 28, right: 24, bottom: 48, left: 52 };
    const plotW = width - margin.left - margin.right;
    const plotH = height - margin.top - margin.bottom;

    const isPct = options.isPercent !== false;
    const allVals = [];
    list.forEach((g) => {
      if (g.formatA !== null && g.formatA !== undefined) allVals.push(Number(g.formatA));
      if (g.formatB !== null && g.formatB !== undefined) allVals.push(Number(g.formatB));
    });
    const maxVal = isPct ? 100 : Math.max(1, ...allVals) * 1.12;

    const svg = svgEl("svg", {
      viewBox: `0 0 ${width} ${height}`,
      width: "100%",
      height: String(height),
      role: "img",
      "aria-label": options.ariaLabel || "Format A vs Format B comparison",
    });

    // Legend top-right
    const legendItems = [
      { label: "Format A (Offsets)", color: "#4338CA", x: width - 310 },
      { label: "Format B (Verbatim Text-Only)", color: "#0F766E", x: width - 175 },
    ];
    legendItems.forEach((lg) => {
      svg.appendChild(svgEl("rect", {
        x: lg.x,
        y: 6,
        width: 11,
        height: 11,
        rx: 2,
        fill: lg.color,
      }));
      svg.appendChild(svgEl("text", {
        x: lg.x + 16,
        y: 15,
        "font-size": "11",
        "font-weight": "600",
        fill: "#57534E",
      }, lg.label));
    });

    // Gridlines
    const ticks = isPct ? [0, 25, 50, 75, 100] : [0, maxVal * 0.25, maxVal * 0.5, maxVal * 0.75, maxVal];
    ticks.forEach((v) => {
      const y = margin.top + plotH * (1 - v / maxVal);
      svg.appendChild(svgEl("line", {
        x1: margin.left,
        x2: margin.left + plotW,
        y1: y,
        y2: y,
        stroke: "#E4DED3",
        "stroke-dasharray": v === 0 ? "" : "3 3",
      }));
      svg.appendChild(svgEl("text", {
        x: margin.left - 8,
        y: y + 4,
        "text-anchor": "end",
        "font-size": "10.5",
        fill: "#78716C",
      }, isPct ? `${v}%` : v.toFixed(0)));
    });

    const groupStep = plotW / list.length;
    const barW = Math.max(14, Math.min(34, groupStep * 0.3));
    const barGap = 6;

    list.forEach((g, idx) => {
      const centerX = margin.left + groupStep * idx + groupStep / 2;
      const fmtVal = (v) => (isPct ? `${v.toFixed(1)}%` : v.toFixed(1));

      const drawBar = (val, x, color, seriesLabel) => {
        if (val === null || val === undefined || Number.isNaN(Number(val))) return;
        const num = Number(val);
        const h = Math.max(2, (num / maxVal) * plotH);
        const y = margin.top + plotH - h;

        const rect = svgEl("rect", {
          x,
          y,
          width: barW,
          height: h,
          rx: 4,
          fill: color,
          class: "svg-interactive",
        });

        rect.addEventListener("mouseenter", (evt) => {
          const lines = [g.label, `${seriesLabel}: ${fmtVal(num)}`];
          if (g.formatA != null && g.formatB != null) {
            const delta = Number(g.formatB) - Number(g.formatA);
            const sign = delta >= 0 ? "+" : "";
            lines.push(`Delta (B - A): ${sign}${fmtVal(delta)}`);
          }
          showTooltip(evt, lines);
        });
        rect.addEventListener("mousemove", moveTooltip);
        rect.addEventListener("mouseleave", hideTooltip);
        if (options.onSelect) {
          rect.addEventListener("click", () => {
            hideTooltip();
            options.onSelect(g, seriesLabel);
          });
        }
        svg.appendChild(rect);

        svg.appendChild(svgEl("text", {
          x: x + barW / 2,
          y: y - 5,
          "text-anchor": "middle",
          "font-size": "10",
          "font-weight": "700",
          fill: "#1C1917",
        }, isPct ? `${num.toFixed(0)}%` : num.toFixed(1)));
      };

      drawBar(g.formatA, centerX - barW - barGap / 2, "#4338CA", "Format A (Offsets)");
      drawBar(g.formatB, centerX + barGap / 2, "#0F766E", "Format B (Verbatim)");

      const shortName = g.label.length > 22 ? g.label.slice(0, 21) + "…" : g.label;
      svg.appendChild(svgEl("text", {
        x: centerX,
        y: margin.top + plotH + 20,
        "text-anchor": "middle",
        "font-size": "11",
        "font-weight": "600",
        fill: "#1C1917",
      }, shortName));
    });

    container.appendChild(svg);
  }

  window.StudioCharts = {
    renderDonut,
    renderFunnel,
    renderPareto,
    renderHorizontalBars,
    renderTimeline,
    renderGroupedBars,
  };
})();
