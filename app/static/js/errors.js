(() => {
  "use strict";

  const { el, icon, toast, pct } = window.ShipUI;

  const MODEL_LABELS = { mobilenet_v2: "MobileNetV2", resnet50: "ResNet50" };
  const ABBREVIATIONS = { Cargo: "Carg", Military: "Mili", Carrier: "Carr", Cruise: "Crui", Tankers: "Tank" };
  const PAGE_SIZE = 10;
  const PAPER = [249, 249, 249];
  const BLACK = [23, 23, 23];
  const ORANGE = [242, 86, 35];
  const MIN_BIN_SIZE = 10;

  const state = {
    model: "mobilenet_v2",
    diagnostics: null,
    records: [],
    filters: { trueClass: "All", predicted: "All", errorsOnly: true, search: "" },
    sort: { key: "conf", direction: "descending" },
    page: 1,
  };

  const $ = (id) => document.getElementById(id);
  const statusBox = $("analysis-status");
  const analysis = $("analysis");
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  const current = () => state.diagnostics.models[state.model];
  const other = () => (state.model === "mobilenet_v2" ? "resnet50" : "mobilenet_v2");

  /* ---------- Loading, empty, and error states ---------- */

  function showLoading() {
    analysis.hidden = true;
    statusBox.replaceChildren(
      el("div", { class: "kpis", "aria-hidden": "true" },
        el("div", { class: "skeleton skeleton--hero" }),
        el("div", { class: "skeleton skeleton--hero" })),
      el("p", { class: "sr-only", role: "status", text: "Loading the error analysis" }),
    );
  }

  function showFailure(title, detail) {
    analysis.hidden = true;
    statusBox.replaceChildren(el("div", { class: "notice", role: "alert" }, icon("alert"),
      el("div", {}, el("p", { text: title }), el("p", { text: detail }),
        el("div", { class: "notice-actions" }, el("button", { class: "btn btn--secondary btn--sm", type: "button", onclick: load }, icon("refresh"), "Try again")))));
  }

  function showUnavailable(reason) {
    analysis.hidden = true;
    statusBox.replaceChildren(el("div", { class: "empty" },
      el("strong", { text: "The error analysis needs the test predictions" }),
      el("span", { text: reason })));
  }

  /* ---------- Colors ---------- */

  const mix = (from, to, amount) => from.map((value, index) => Math.round(value + (to[index] - value) * amount));

  function luminance([r, g, b]) {
    const channel = (value) => {
      const v = value / 255;
      return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
    };
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b);
  }

  function textFor(background) {
    const l = luminance(background);
    const againstBlack = (l + 0.05) / (luminance(BLACK) + 0.05);
    const againstPaper = (luminance(PAPER) + 0.05) / (l + 0.05);
    return againstBlack >= againstPaper ? "#171717" : "#F9F9F9";
  }

  /* ---------- Summary ---------- */

  function renderScope() {
    $("scope-note").textContent = `Test set, ${state.diagnostics.total.toLocaleString()} images that were never used for training or model selection. The numbers come from the Keras models.`;
  }

  function renderKpis() {
    const data = current();
    const scored = data.classes.filter((row) => row.f1 !== null);
    const weakest = scored.reduce((low, row) => (row.f1 < low.f1 ? row : low));
    const pair = data.pairs[0];

    const item = (label, value, sub) => el("div", {}, el("span", { class: "kpi-label", text: label }), el("span", { class: "kpi-value", text: value }), el("span", { class: "kpi-sub", text: sub }));

    $("kpis").replaceChildren(
      el("div", { class: "kpi-hero" },
        el("span", { class: "eyebrow", text: "Error rate" }),
        el("p", { class: "kpi-hero-value" }, (data.error_rate * 100).toFixed(1), el("span", { text: "%" })),
        el("p", { text: `${data.errors} of ${data.total.toLocaleString()} test images were classified incorrectly by ${MODEL_LABELS[state.model]}.` })),
      el("div", { class: "kpi-list" },
        item("Macro F1", data.macro_f1 === null ? "n/a" : data.macro_f1.toFixed(4), "Average of the five classes"),
        item("Weakest class", weakest.class, `F1 ${weakest.f1.toFixed(3)}, recall ${weakest.recall === null ? "n/a" : weakest.recall.toFixed(3)}`),
        item("Top confusion", pair ? `${pair.true} to ${pair.predicted}` : "None", pair ? `${pair.count} images` : "No errors found")),
    );
  }

  /* ---------- Confusion matrix ---------- */

  function labelPair(name) {
    return [el("span", { class: "full", text: name }), el("span", { class: "abbr", text: ABBREVIATIONS[name] ?? name, "aria-hidden": "true" })];
  }

  function renderMatrix() {
    const data = current();
    const classes = state.diagnostics.classes;
    const rows = [
      el("div", { class: "matrix-row" }, el("div", { class: "matrix-head" }), ...classes.map((name) => el("div", { class: "matrix-head", title: name }, ...labelPair(name)))),
    ];

    classes.forEach((trueName, i) => {
      const total = data.matrix[i].reduce((sum, value) => sum + value, 0);
      const cells = data.matrix[i].map((value, j) => {
        const share = total ? value / total : 0;
        const background = value === 0 ? [238, 238, 238] : mix(PAPER, i === j ? BLACK : ORANGE, Math.min(1, Math.sqrt(share)));
        const description = `True ${trueName}, predicted ${classes[j]}: ${value} images, ${pct(share)} of ${trueName}.`;
        const active = state.filters.trueClass === trueName && state.filters.predicted === classes[j];
        const button = el("button", {
          class: "matrix-cell", type: "button", "aria-pressed": String(active), title: description,
          onclick: () => selectPair(trueName, classes[j]),
        }, el("span", {}, String(value), el("small", { text: value ? pct(share, 0) : "" })),
        el("span", { class: "sr-only", text: ` images. ${description} Select to list them.` }));
        button.style.background = `rgb(${background.join(",")})`;
        button.style.color = value === 0 ? "#646464" : textFor(background);
        return button;
      });
      rows.push(el("div", { class: "matrix-row" }, el("div", { class: "matrix-side", title: trueName }, ...labelPair(trueName)), ...cells));
    });

    $("matrix").replaceChildren(
      el("div", { class: "matrix-axis", text: "Predicted class" }),
      el("div", { class: "matrix", role: "group", "aria-label": `Confusion matrix for ${MODEL_LABELS[state.model]}` }, ...rows),
      el("div", { class: "matrix-key" },
        el("span", {}, el("i", { class: "is-correct" }), "Correct predictions"),
        el("span", {}, el("i", { class: "is-error" }), "Errors"),
        el("span", { text: "Shade shows the share of the true class, on a square-root scale. Rows read left to right." })),
    );
  }

  function renderRank() {
    const data = current();
    const top = data.pairs.slice(0, 6);
    const max = top[0]?.count ?? 1;
    const list = $("rank");

    if (!top.length) {
      list.replaceChildren(el("li", { class: "empty", text: "This model made no errors on the test set." }));
      return;
    }

    list.replaceChildren(...top.map((pair, index) => {
      const active = state.filters.trueClass === pair.true && state.filters.predicted === pair.predicted;
      const fill = el("span", { class: "mini-fill is-accent" });
      fill.style.width = `${(pair.count / max) * 100}%`;
      return el("li", {}, el("button", {
        type: "button", "aria-pressed": String(active), title: "Select to list these images",
        onclick: () => selectPair(pair.true, pair.predicted),
      },
        el("span", { class: "rank-index", text: String(index + 1).padStart(2, "0") }),
        el("span", { class: "rank-main" }, el("span", { text: `${pair.true} predicted as ${pair.predicted}` }), el("span", { class: "mini-track", "aria-hidden": "true" }, fill)),
        el("span", { class: "rank-count", text: String(pair.count) })));
    }));

    const notes = state.diagnostics.observations;
    const mine = notes.per_model.find((entry) => entry.model === state.model);
    const lines = [mine.weakest_class, mine.top_confusion, mine.confidence, notes.shared].filter(Boolean);
    $("observed").replaceChildren(el("h3", { text: "Observed in this data" }), el("ul", {}, lines.map((line) => el("li", { text: line }))));
  }

  /* ---------- Per class and confidence ---------- */

  function renderClassTable() {
    const data = current();
    const scored = data.classes.filter((row) => row.f1 !== null);
    const weakest = scored.reduce((low, row) => (row.f1 < low.f1 ? row : low)).class;
    const value = (number) => (number === null ? "n/a" : number.toFixed(3));

    const header = el("tr", {}, el("th", { scope: "col", text: "Class" }), el("th", { scope: "col", class: "num", text: "Precision" }), el("th", { scope: "col", class: "num", text: "Recall" }),
      el("th", { scope: "col", text: "F1-score" }), el("th", { scope: "col", class: "num", text: "Images" }), el("th", { scope: "col", class: "num", text: "Errors" }));

    const body = data.classes.map((row) => {
      const fill = el("span", { class: `mini-fill ${row.class === weakest ? "is-accent" : ""}` });
      fill.style.width = `${(row.f1 ?? 0) * 100}%`;
      return el("tr", { "data-marked": row.class === weakest ? "true" : null },
        el("td", { text: row.class }), el("td", { class: "num", text: value(row.precision) }), el("td", { class: "num", text: value(row.recall) }),
        el("td", {}, el("div", { class: "cell-bar" }, el("span", { text: value(row.f1) }), el("span", { class: "mini-track" }, fill))),
        el("td", { class: "num", text: String(row.support) }), el("td", { class: "num", text: String(row.errors) }));
    });
    $("class-table").replaceChildren(el("thead", {}, header), el("tbody", {}, body));
  }

  function renderCalibration() {
    const { confidence } = current();
    const bins = confidence.correct.map((right, index) => {
      const wrong = confidence.incorrect[index];
      const total = right + wrong;
      return { index, right, wrong, total, rate: total ? wrong / total : null };
    });
    const maxRate = Math.max(0.05, ...bins.filter((bin) => bin.total >= MIN_BIN_SIZE).map((bin) => bin.rate));
    const edge = (index) => (index / confidence.bins).toFixed(1);

    const columns = bins.map((bin) => {
      const description = bin.total
        ? `Confidence ${edge(bin.index)} to ${edge(bin.index + 1)}: ${bin.wrong} errors in ${bin.total} predictions, ${pct(bin.rate)}.`
        : `Confidence ${edge(bin.index)} to ${edge(bin.index + 1)}: no predictions.`;
      const bar = el("span", { class: "calib-bar", "data-weak": bin.total > 0 && bin.total < MIN_BIN_SIZE ? "true" : null, "data-empty": bin.total === 0 ? "true" : null });
      bar.style.height = bin.total ? `${Math.max((bin.rate / maxRate) * 88, 1)}%` : "2px";
      return el("div", { class: "calib-col", title: description },
        el("span", { class: "calib-values", text: bin.total ? pct(bin.rate, 0) : "" }), bar);
    });

    const labels = bins.map((bin) => el("span", {}, edge(bin.index), el("span", { class: "calib-n", text: String(bin.total) })));

    const table = el("table", { class: "sr-only" }, el("caption", { text: "Error rate by confidence range" }),
      el("thead", {}, el("tr", {}, ...["Confidence range", "Predictions", "Errors", "Error rate"].map((text) => el("th", { scope: "col", text })))),
      el("tbody", {}, bins.map((bin) => el("tr", {}, el("td", { text: `${edge(bin.index)} to ${edge(bin.index + 1)}` }), el("td", { text: String(bin.total) }), el("td", { text: String(bin.wrong) }), el("td", { text: bin.total ? pct(bin.rate) : "n/a" })))));

    const share = confidence.confident_error_share;
    $("calibration").replaceChildren(
      el("div", { class: "calib", role: "img", "aria-label": "Bar chart of the error rate in each confidence range. The same values are in the table below." }, ...columns),
      el("div", { class: "calib-labels", "aria-hidden": "true" }, ...labels),
      el("p", { class: "section-note mt-3", text: `Under each bar: the lower edge of the confidence range, then its number of predictions. Hatched bars have fewer than ${MIN_BIN_SIZE} predictions, so their rate is unreliable. Bars share one scale that ends at ${pct(maxRate, 0)}.` }),
      el("div", { class: "callouts" },
        el("div", {}, el("strong", { text: confidence.mean_correct === null ? "n/a" : pct(confidence.mean_correct) }), el("span", { text: "Mean confidence when correct" })),
        el("div", {}, el("strong", { text: confidence.mean_incorrect === null ? "n/a" : pct(confidence.mean_incorrect) }), el("span", { text: "Mean confidence when wrong" })),
        el("div", {}, el("strong", { text: share === null ? "n/a" : `${confidence.confident_errors} (${pct(share, 0)})` }), el("span", { text: `Errors made at ${pct(confidence.threshold, 0)} confidence or more` }))),
      table);
  }

  /* ---------- Agreement ---------- */

  function renderAgreement() {
    const a = state.diagnostics.agreement;
    const [first, second] = a.models.map((name) => MODEL_LABELS[name]);
    const segments = [
      { key: "both_correct", label: "Both correct", color: "#171717" },
      { key: "only_first_correct", label: `Only ${first} correct`, color: "#646464" },
      { key: "only_second_correct", label: `Only ${second} correct`, color: "#A7A7A7" },
      { key: "both_wrong_same_class", label: "Both wrong, same class", color: "#F25623" },
      { key: "both_wrong_different_class", label: "Both wrong, different classes", color: "repeating-linear-gradient(135deg, #F25623 0 4px, #F9F9F9 4px 8px)" },
    ];
    const bar = el("div", { class: "agree-bar", role: "img", "aria-label": segments.map((s) => `${s.label}: ${a[s.key]}`).join(". ") },
      ...segments.map((s) => {
        const part = el("div", { title: `${s.label}: ${a[s.key]}` });
        part.style.flex = `${a[s.key]} 1 0`;
        part.style.background = s.color;
        if (a[s.key] === 0) part.style.display = "none";
        return part;
      }));
    const legend = el("div", { class: "agree-legend" }, ...segments.map((s) => {
      const swatch = el("i");
      swatch.style.background = s.color;
      return el("div", {}, swatch, el("span", { text: s.label }), el("strong", { text: `${a[s.key]}` }));
    }));
    $("agreement").replaceChildren(bar, legend);
  }

  /* ---------- Explorer ---------- */

  function selectPair(trueClass, predicted) {
    const same = state.filters.trueClass === trueClass && state.filters.predicted === predicted;
    state.filters.trueClass = same ? "All" : trueClass;
    state.filters.predicted = same ? "All" : predicted;
    state.filters.errorsOnly = same ? true : trueClass !== predicted;
    state.page = 1;
    syncControls();
    renderPair();
    renderExplorer();
    if (!same) {
      toast(`${filtered().length} images: ${trueClass} predicted as ${predicted}`);
      $("explorer-title").scrollIntoView({ behavior: reduceMotion.matches ? "auto" : "smooth", block: "start" });
    }
  }

  function renderPair() {
    renderMatrix();
    renderRank();
  }

  function syncControls() {
    $("f-true").value = state.filters.trueClass;
    $("f-pred").value = state.filters.predicted;
    $("f-errors").checked = state.filters.errorsOnly;
    $("f-search").value = state.filters.search;
  }

  function filtered() {
    const { trueClass, predicted, errorsOnly, search } = state.filters;
    const needle = search.trim().toLowerCase();
    const rows = state.records.filter((record) => {
      const prediction = record[state.model].pred;
      if (errorsOnly && prediction === record.true) return false;
      if (trueClass !== "All" && record.true !== trueClass) return false;
      if (predicted !== "All" && prediction !== predicted) return false;
      return !needle || record.id.toLowerCase().includes(needle);
    });

    const { key, direction } = state.sort;
    const sign = direction === "ascending" ? 1 : -1;
    const read = {
      id: (r) => r.id,
      true: (r) => r.true,
      pred: (r) => r[state.model].pred,
      conf: (r) => r[state.model].conf,
    }[key];
    return rows.sort((a, b) => {
      const x = read(a);
      const y = read(b);
      const order = typeof x === "number" ? x - y : String(x).localeCompare(String(y), undefined, { numeric: true });
      return sign * order || a.id.localeCompare(b.id, undefined, { numeric: true });
    });
  }

  function renderChips() {
    const { trueClass, predicted, search, errorsOnly } = state.filters;
    const chip = (text, clearFn) => el("button", { class: "chip", type: "button", "aria-label": `Remove filter ${text}`, onclick: clearFn }, text, icon("x"));
    const chips = [];
    if (trueClass !== "All") chips.push(chip(`True: ${trueClass}`, () => { state.filters.trueClass = "All"; refreshExplorer(); }));
    if (predicted !== "All") chips.push(chip(`Predicted: ${predicted}`, () => { state.filters.predicted = "All"; refreshExplorer(); }));
    if (search.trim()) chips.push(chip(`File: ${search.trim()}`, () => { state.filters.search = ""; refreshExplorer(); }));
    if (!errorsOnly) chips.push(chip("All images", () => { state.filters.errorsOnly = true; refreshExplorer(); }));
    $("chips").replaceChildren(...chips);
  }

  function refreshExplorer() {
    state.page = 1;
    syncControls();
    renderPair();
    renderExplorer();
  }

  function sortHeader(label, key, numeric = false) {
    const active = state.sort.key === key;
    const button = el("button", {
      class: "sort-btn", type: "button", "data-sort": active ? state.sort.direction : null,
      onclick: () => {
        state.sort = { key, direction: active && state.sort.direction === "descending" ? "ascending" : "descending" };
        state.page = 1;
        renderExplorer();
      },
    }, label);
    return el("th", { scope: "col", class: numeric ? "num" : null, "aria-sort": active ? state.sort.direction : null }, button);
  }

  function renderExplorer() {
    const rows = filtered();
    const pages = Math.max(1, Math.ceil(rows.length / PAGE_SIZE));
    state.page = Math.min(state.page, pages);
    const start = (state.page - 1) * PAGE_SIZE;
    const visible = rows.slice(start, start + PAGE_SIZE);
    const otherName = other();

    $("result-count").textContent = `${rows.length.toLocaleString()} ${rows.length === 1 ? "image" : "images"} match`;
    renderChips();

    const table = $("records");
    if (!rows.length) {
      table.replaceChildren(el("tbody", {}, el("tr", {}, el("td", { colspan: 6 },
        el("div", { class: "empty" }, el("strong", { text: "No images match these filters" }), el("span", { text: "Remove a filter, or turn off Errors only to include correct predictions." }))))));
    } else {
      table.replaceChildren(
        el("thead", {}, el("tr", {}, el("th", { scope: "col", class: "sr-only", text: "Thumbnail" }), sortHeader("File", "id"), sortHeader("True class", "true"),
          sortHeader(`${MODEL_LABELS[state.model]} predicted`, "pred"), sortHeader("Confidence", "conf"), el("th", { scope: "col", text: `${MODEL_LABELS[otherName]} predicted` }))),
        el("tbody", {}, visible.map((record) => {
          const mine = record[state.model];
          const theirs = record[otherName];
          const thumb = record.thumb
            ? el("img", { class: "thumb", src: `/static/errors/${record.id.replace(/\.[^.]+$/, "")}.jpg`, alt: "", loading: "lazy", width: 56, height: 40 })
            : el("span", { class: "thumb-none", text: "OK", title: "Both models were correct, so no thumbnail was exported" });
          const fill = el("span", { class: `mini-fill ${mine.pred !== record.true ? "is-accent" : ""}` });
          fill.style.width = `${mine.conf * 100}%`;
          return el("tr", {},
            el("td", {}, thumb),
            el("td", {}, el("button", { class: "row-btn", type: "button", onclick: () => openRecord(record) }, record.id)),
            el("td", { text: record.true }),
            el("td", {}, el("span", { class: mine.pred !== record.true ? "pred-wrong" : "", text: mine.pred })),
            el("td", {}, el("div", { class: "cell-bar" }, el("span", { text: pct(mine.conf) }), el("span", { class: "mini-track" }, fill))),
            el("td", { class: theirs.pred !== record.true ? "" : "muted" }, `${theirs.pred} `, el("span", { class: "muted num", text: pct(theirs.conf, 0) })));
        })));
    }

    $("page-info").textContent = rows.length ? `Showing ${start + 1} to ${start + visible.length} of ${rows.length.toLocaleString()}` : "";
    $("prev-btn").disabled = state.page <= 1;
    $("next-btn").disabled = state.page >= pages;
    window.ShipUI.refreshScrollRegions();
  }

  function openRecord(record) {
    const dialog = $("record-dialog");
    $("dialog-title").textContent = record.id;
    $("dialog-sub").textContent = `True class: ${record.true}`;
    $("dialog-image").replaceChildren(record.thumb
      ? el("img", { src: `/static/errors/${record.id.replace(/\.[^.]+$/, "")}.jpg`, alt: `Test image ${record.id}` })
      : el("div", { class: "empty", text: "No thumbnail. Both models classified this image correctly." }));
    $("dialog-preds").replaceChildren(...Object.keys(MODEL_LABELS).map((name) => {
      const entry = record[name];
      const correct = entry.pred === record.true;
      return el("div", {}, el("dt", { text: MODEL_LABELS[name] }),
        el("dd", {}, `${entry.pred} `, el("span", { text: `${pct(entry.conf)} confidence, ${correct ? "correct" : "wrong"}` })));
    }));
    dialog.showModal();
  }

  function exportCsv() {
    const rows = filtered();
    if (!rows.length) {
      toast("There are no rows to export");
      return;
    }
    const otherName = other();
    const escape = (value) => (/[",\n]/.test(String(value)) ? `"${String(value).replace(/"/g, '""')}"` : String(value));
    const header = ["image", "true_class", `${state.model}_predicted`, `${state.model}_confidence`, `${otherName}_predicted`, `${otherName}_confidence`];
    const lines = rows.map((r) => [r.id, r.true, r[state.model].pred, r[state.model].conf, r[otherName].pred, r[otherName].conf].map(escape).join(","));
    const blob = new Blob([[header.join(","), ...lines].join("\n")], { type: "text/csv;charset=utf-8" });
    const link = el("a", { href: URL.createObjectURL(blob), download: `error_analysis_${state.model}.csv` });
    document.body.append(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(link.href);
    toast(`Exported ${rows.length} rows`);
  }

  /* ---------- Setup ---------- */

  function renderAll() {
    renderScope();
    renderKpis();
    renderPair();
    renderClassTable();
    renderCalibration();
    renderAgreement();
    renderExplorer();
  }

  function setupControls() {
    const classes = state.diagnostics.classes;
    for (const id of ["f-true", "f-pred"]) {
      $(id).replaceChildren(el("option", { value: "All", text: "All classes" }), ...classes.map((name) => el("option", { value: name, text: name })));
    }
    $("f-true").addEventListener("change", (event) => { state.filters.trueClass = event.target.value; refreshExplorer(); });
    $("f-pred").addEventListener("change", (event) => { state.filters.predicted = event.target.value; refreshExplorer(); });
    $("f-errors").addEventListener("change", (event) => { state.filters.errorsOnly = event.target.checked; refreshExplorer(); });
    let timer = 0;
    $("f-search").addEventListener("input", (event) => {
      window.clearTimeout(timer);
      timer = window.setTimeout(() => { state.filters.search = event.target.value; refreshExplorer(); }, 180);
    });
    $("prev-btn").addEventListener("click", () => { state.page -= 1; renderExplorer(); });
    $("next-btn").addEventListener("click", () => { state.page += 1; renderExplorer(); });
    $("export-btn").addEventListener("click", exportCsv);
    document.querySelectorAll('input[name="analysis-model"]').forEach((radio) => radio.addEventListener("change", () => {
      state.model = radio.value;
      state.page = 1;
      renderAll();
    }));
    $("dialog-close").addEventListener("click", () => $("record-dialog").close());
    $("record-dialog").addEventListener("click", (event) => { if (event.target === event.currentTarget) event.currentTarget.close(); });
  }

  let ready = false;

  async function load() {
    showLoading();
    try {
      const response = await fetch("/api/errors", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      if (!data.available) {
        showUnavailable(data.reason);
        return;
      }
      state.diagnostics = data.diagnostics;
      state.records = data.records;
      if (!ready) {
        setupControls();
        ready = true;
      }
      statusBox.replaceChildren();
      analysis.hidden = false;
      renderAll();
      window.ShipUI.refreshScrollRegions();
    } catch (error) {
      showFailure("The error analysis could not be loaded.", "The server did not return the diagnostics. Check that the app is running, then try again.");
    }
  }

  load();
})();
