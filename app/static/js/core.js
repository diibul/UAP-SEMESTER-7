(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  const store = {
    get(key) {
      try { return window.localStorage.getItem(key); } catch { return null; }
    },
    set(key, value) {
      try { window.localStorage.setItem(key, value); } catch { /* storage unavailable */ }
    },
  };

  function el(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = value;
      else if (key === "dataset") Object.assign(node.dataset, value);
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? "" : value);
    }
    for (const child of children.flat()) {
      if (child !== null && child !== undefined) node.append(child);
    }
    return node;
  }

  function icon(name, size) {
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "1.6");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    if (size) {
      svg.setAttribute("width", size);
      svg.setAttribute("height", size);
    }
    const use = document.createElementNS(SVG_NS, "use");
    use.setAttribute("href", `#i-${name}`);
    svg.append(use);
    return svg;
  }

  function toast(message) {
    const host = document.getElementById("toasts");
    if (!host) return;
    const node = el("div", { class: "toast", role: "status" }, icon("check"), el("span", { text: message }));
    host.append(node);
    window.setTimeout(() => node.remove(), 3600);
  }

  const pct = (value, digits = 1) => `${(value * 100).toFixed(digits)}%`;

  function refreshScrollRegions() {
    document.querySelectorAll(".table-wrap").forEach((wrap) => {
      const scrolls = wrap.scrollWidth > wrap.clientWidth + 1;
      if (scrolls) {
        const heading = wrap.closest("section")?.querySelector("h2, h3");
        wrap.tabIndex = 0;
        wrap.setAttribute("role", "region");
        wrap.setAttribute("aria-label", `${heading ? heading.textContent.trim() : "Data"} table, scrollable`);
      } else {
        wrap.removeAttribute("tabindex");
        wrap.removeAttribute("role");
        wrap.removeAttribute("aria-label");
      }
    });
  }

  window.ShipUI = { el, icon, toast, pct, store, refreshScrollRegions };

  const app = document.getElementById("app");
  const sidebar = document.getElementById("sidebar");
  const main = document.querySelector(".main");
  const collapseButton = document.getElementById("collapse-btn");
  const menuButton = document.getElementById("menu-btn");
  const backdrop = document.getElementById("backdrop");
  const mobile = window.matchMedia("(max-width: 900px)");

  function setCollapsed(collapsed) {
    app.dataset.collapsed = String(collapsed);
    collapseButton.setAttribute("aria-pressed", String(collapsed));
    collapseButton.dataset.tip = collapsed ? "Expand sidebar" : "Collapse sidebar";
    store.set("sidebar-collapsed", String(collapsed));
  }

  function syncInert() {
    const closed = app.dataset.drawer !== "open";
    sidebar.inert = mobile.matches && closed;
    main.inert = mobile.matches && !closed;
  }

  function setDrawer(open) {
    app.dataset.drawer = open ? "open" : "closed";
    menuButton.setAttribute("aria-expanded", String(open));
    syncInert();
    if (open) sidebar.querySelector(".nav-item")?.focus();
    else if (document.activeElement === document.body || sidebar.contains(document.activeElement)) menuButton.focus();
  }

  if (store.get("sidebar-collapsed") === "true") setCollapsed(true);
  collapseButton.addEventListener("click", () => setCollapsed(app.dataset.collapsed !== "true"));
  menuButton.addEventListener("click", () => setDrawer(app.dataset.drawer !== "open"));
  backdrop.addEventListener("click", () => setDrawer(false));
  sidebar.addEventListener("click", (event) => {
    if (event.target.closest(".nav-item") && mobile.matches) setDrawer(false);
  });
  mobile.addEventListener("change", () => {
    if (!mobile.matches) app.dataset.drawer = "closed";
    syncInert();
  });
  syncInert();

  const sectionNav = document.querySelector(".section-nav");
  if (sectionNav) {
    const list = sectionNav.querySelector("ul");
    const links = Array.from(sectionNav.querySelectorAll("a"));
    const targets = links.map((link) => document.querySelector(link.getAttribute("href")));
    let queued = false;

    const highlight = () => {
      queued = false;
      let current = 0;
      targets.forEach((target, index) => {
        if (target && target.getClientRects().length && target.getBoundingClientRect().top <= 170) current = index;
      });
      links.forEach((link, index) => {
        if (index === current) link.setAttribute("aria-current", "true");
        else link.removeAttribute("aria-current");
      });
      const active = links[current];
      if (list.scrollWidth > list.clientWidth) {
        list.scrollTo({ left: active.offsetLeft - (list.clientWidth - active.offsetWidth) / 2 });
      }
    };

    const queue = () => {
      if (queued) return;
      queued = true;
      requestAnimationFrame(highlight);
    };
    window.addEventListener("scroll", queue, { passive: true });
    window.addEventListener("resize", queue);
    window.addEventListener("load", queue);
    queue();
  }

  const statusRoot = document.getElementById("status");
  const statusButton = document.getElementById("status-btn");
  const statusPopover = document.getElementById("status-popover");
  const statusText = document.getElementById("status-text");
  const statusList = document.getElementById("status-list");

  function setPopover(open) {
    statusPopover.dataset.open = String(open);
    statusButton.setAttribute("aria-expanded", String(open));
  }

  function formatUptime(seconds) {
    if (seconds < 60) return `${seconds} s`;
    if (seconds < 3600) return `${Math.floor(seconds / 60)} min`;
    return `${Math.floor(seconds / 3600)} h ${Math.floor((seconds % 3600) / 60)} min`;
  }

  function renderStatus(rows) {
    statusList.replaceChildren(
      ...rows.map(([label, value]) => el("div", {}, el("dt", { text: label }), el("dd", { class: "num", text: value })))
    );
  }

  async function refreshStatus() {
    try {
      const response = await fetch("/health", { cache: "no-store" });
      if (!response.ok) throw new Error("Unhealthy");
      const data = await response.json();
      statusRoot.dataset.state = "online";
      statusText.textContent = "Service online";
      renderStatus([
        ["Models loaded", String(data.models.length)],
        ["Predictions served", String(data.predictions)],
        ["Uploads rejected", String(data.rejected)],
        ["Failed predictions", String(data.failed)],
        ["Uptime", formatUptime(data.uptime_seconds)],
      ]);
    } catch {
      statusRoot.dataset.state = "offline";
      statusText.textContent = "Service unreachable";
      renderStatus([["State", "Unreachable"], ["Action", "Check that the server is running"]]);
    }
  }

  statusButton.addEventListener("click", () => {
    const open = statusPopover.dataset.open !== "true";
    setPopover(open);
    if (open) refreshStatus();
  });
  document.addEventListener("click", (event) => {
    if (!statusRoot.contains(event.target)) setPopover(false);
  });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    setPopover(false);
    if (app.dataset.drawer === "open") setDrawer(false);
  });

  window.addEventListener("load", refreshScrollRegions);
  window.addEventListener("resize", refreshScrollRegions);
  refreshStatus();
  window.setInterval(() => { if (!document.hidden) refreshStatus(); }, 30000);
})();
