(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  function svgEl(tag, attrs = {}) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    return node;
  }

  function niceTicks(min, max, count = 5) {
    const span = max - min || 1;
    const raw = span / count;
    const magnitude = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * magnitude).find((s) => s >= raw);
    const start = Math.floor(min / step) * step;
    const ticks = [];
    for (let value = start; value <= max + step * 0.5; value += step) ticks.push(Number(value.toFixed(6)));
    return ticks;
  }

  function lineChart(container, options) {
    const { series, labels, formatY, tooltip, marker, highlights = [] } = options;
    const margin = { top: 16, right: 16, bottom: 34, left: 48 };
    let active = null;

    const tip = document.createElement("div");
    tip.className = "chart-tip";
    tip.setAttribute("aria-hidden", "true");

    function draw() {
      const width = Math.max(container.clientWidth, 260);
      const height = Math.round(Math.min(Math.max(width * 0.5, 230), 360));
      const innerWidth = width - margin.left - margin.right;
      const innerHeight = height - margin.top - margin.bottom;

      const values = series.flatMap((item) => item.values);
      const ticks = niceTicks(Math.min(...values), Math.max(...values));
      const yMin = ticks[0];
      const yMax = ticks[ticks.length - 1];
      const count = labels.length;
      const x = (index) => margin.left + (count === 1 ? innerWidth / 2 : (index / (count - 1)) * innerWidth);
      const y = (value) => margin.top + (1 - (value - yMin) / (yMax - yMin)) * innerHeight;

      const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, width, height, role: "presentation" });

      for (const tick of ticks) {
        svg.append(svgEl("line", { class: "grid-line", x1: margin.left, x2: width - margin.right, y1: y(tick), y2: y(tick) }));
        const text = svgEl("text", { x: margin.left - 8, y: y(tick) + 4, "text-anchor": "end" });
        text.textContent = formatY(tick);
        svg.append(text);
      }

      svg.append(svgEl("line", { class: "axis-line", x1: margin.left, x2: width - margin.right, y1: margin.top + innerHeight, y2: margin.top + innerHeight }));
      const every = innerWidth / count < 22 ? 2 : 1;
      labels.forEach((label, index) => {
        if (index % every !== 0 && index !== count - 1) return;
        const text = svgEl("text", { x: x(index), y: height - 12, "text-anchor": "middle" });
        text.textContent = label;
        svg.append(text);
      });
      const axisTitle = svgEl("text", { x: margin.left + innerWidth / 2, y: height - 0, "text-anchor": "middle" });
      axisTitle.textContent = "Epoch";
      svg.append(axisTitle);

      if (marker) {
        const position = (x(marker.after - 1) + x(marker.after)) / 2;
        svg.append(svgEl("line", { class: "marker-line", x1: position, x2: position, y1: margin.top, y2: margin.top + innerHeight }));
        const text = svgEl("text", { x: position + 6, y: margin.top + 10 });
        text.textContent = marker.label;
        svg.append(text);
      }

      for (const item of series) {
        const path = item.values.map((value, index) => `${index === 0 ? "M" : "L"}${x(index).toFixed(1)} ${y(value).toFixed(1)}`).join(" ");
        svg.append(svgEl("path", { class: "series", d: path, stroke: item.color }));
      }

      for (const highlight of highlights) {
        const item = series[highlight.series];
        svg.append(svgEl("circle", { cx: x(highlight.index), cy: y(item.values[highlight.index]), r: 6, fill: "none", stroke: "#171717", "stroke-width": 2 }));
      }

      const hoverLine = svgEl("line", { class: "hover-line", y1: margin.top, y2: margin.top + innerHeight, visibility: "hidden" });
      svg.append(hoverLine);
      const dots = series.map((item) => {
        const dot = svgEl("circle", { r: 4, fill: item.color, stroke: "#F9F9F9", "stroke-width": 1.5, visibility: "hidden" });
        svg.append(dot);
        return dot;
      });

      function show(index) {
        active = index;
        const position = x(index);
        hoverLine.setAttribute("x1", position);
        hoverLine.setAttribute("x2", position);
        hoverLine.setAttribute("visibility", "visible");
        series.forEach((item, seriesIndex) => {
          dots[seriesIndex].setAttribute("cx", position);
          dots[seriesIndex].setAttribute("cy", y(item.values[index]));
          dots[seriesIndex].setAttribute("visibility", "visible");
        });
        tip.replaceChildren(...tooltip(index).map((line) => {
          const row = document.createElement("div");
          row.textContent = line;
          return row;
        }));
        tip.dataset.open = "true";
        const tipWidth = tip.offsetWidth;
        tip.style.left = `${Math.min(Math.max(position + 12, 0), width - tipWidth)}px`;
        tip.style.top = `${margin.top}px`;
      }

      function hide() {
        active = null;
        hoverLine.setAttribute("visibility", "hidden");
        dots.forEach((dot) => dot.setAttribute("visibility", "hidden"));
        tip.dataset.open = "false";
      }

      const overlay = svgEl("rect", { x: margin.left, y: margin.top, width: innerWidth, height: innerHeight, fill: "transparent" });
      overlay.addEventListener("pointermove", (event) => {
        const box = svg.getBoundingClientRect();
        const relative = (event.clientX - box.left) / box.width * width;
        const index = Math.round(((relative - margin.left) / innerWidth) * (count - 1));
        show(Math.min(Math.max(index, 0), count - 1));
      });
      overlay.addEventListener("pointerleave", hide);
      svg.append(overlay);

      container.replaceChildren(svg, tip);
      container.onkeydown = (event) => {
        if (event.key === "ArrowRight") show(Math.min((active ?? -1) + 1, count - 1));
        else if (event.key === "ArrowLeft") show(Math.max((active ?? count) - 1, 0));
        else if (event.key === "Escape") hide();
        else return;
        event.preventDefault();
      };
      container.onblur = hide;
      if (active !== null) show(Math.min(active, count - 1));
    }

    draw();
    let frame = 0;
    let lastWidth = container.clientWidth;
    new ResizeObserver(() => {
      if (container.clientWidth === lastWidth) return;
      lastWidth = container.clientWidth;
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(draw);
    }).observe(container);
  }

  window.ShipCharts = { lineChart };
})();
