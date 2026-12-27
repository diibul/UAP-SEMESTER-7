(() => {
  "use strict";

  const { el } = window.ShipUI;
  const history = JSON.parse(document.getElementById("history-data").textContent);
  const chart = document.getElementById("training-chart");
  const tableHost = document.getElementById("training-table");
  const note = document.getElementById("curve-note");

  const LABELS = { mobilenet_v2: "MobileNetV2", resnet50: "ResNet50" };

  function selected(name) {
    return document.querySelector(`input[name="${name}"]:checked`).value;
  }

  function render() {
    const model = selected("curve-model");
    const metric = selected("curve-metric");
    const data = history[model];
    const epochs = data.loss.length;
    const labels = Array.from({ length: epochs }, (_, index) => String(index + 1));
    const format = metric === "accuracy" ? (v) => `${(v * 100).toFixed(0)}%` : (v) => v.toFixed(2);
    const precise = metric === "accuracy" ? (v) => `${(v * 100).toFixed(1)}%` : (v) => v.toFixed(3);
    const stageOf = (index) => (data.finetune_start > 0 && index >= data.finetune_start ? "Fine-tuning" : "Frozen base");

    window.ShipCharts.lineChart(chart, {
      labels,
      formatY: format,
      series: [
        { name: "Train", color: "#171717", values: data[metric] },
        { name: "Validation", color: "#F25623", values: data[`val_${metric}`] },
      ],
      marker: data.finetune_start > 0 ? { after: data.finetune_start, label: "Fine-tuning starts" } : null,
      highlights: [{ series: 1, index: data.restored_epoch - 1 }],
      tooltip: (index) => [
        `Epoch ${index + 1}, ${stageOf(index)}`,
        `Train: ${precise(data[metric][index])}`,
        `Validation: ${precise(data[`val_${metric}`][index])}`,
        ...(index + 1 === data.restored_epoch ? ["Restored as the final model"] : []),
      ],
    });

    const tuned = data.finetune_start > 0 ? ` Fine-tuning started after epoch ${data.finetune_start}.` : "";
    note.textContent = `${LABELS[model]}: the ringed epoch ${data.restored_epoch} has the lowest validation loss and is the model that was kept.${tuned}`;

    const header = el("tr", {}, ...["Epoch", "Stage", "Train accuracy", "Val. accuracy", "Train loss", "Val. loss"].map((text, i) => el("th", { scope: "col", class: i > 1 ? "num" : null, text })));
    const rows = labels.map((label, index) => el("tr", { "data-marked": index + 1 === data.restored_epoch ? "true" : null },
      el("td", { class: "num", text: label }), el("td", { text: stageOf(index) }),
      el("td", { class: "num", text: (data.accuracy[index] * 100).toFixed(1) + "%" }),
      el("td", { class: "num", text: (data.val_accuracy[index] * 100).toFixed(1) + "%" }),
      el("td", { class: "num", text: data.loss[index].toFixed(3) }),
      el("td", { class: "num", text: data.val_loss[index].toFixed(3) })));
    tableHost.replaceChildren(el("table", { class: "data-table" }, el("thead", {}, header), el("tbody", {}, rows)));
  }

  document.querySelectorAll('input[name="curve-model"], input[name="curve-metric"]').forEach((input) => input.addEventListener("change", render));
  render();
})();
