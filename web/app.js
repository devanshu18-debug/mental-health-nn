const sample = {
  age: 29,
  sleep_hours: 7.8,
  sleep_quality: 8,
  work_hours_per_week: 38,
  stress_level: 3,
  physical_activity_days: 5,
  screen_time_hours: 4,
  social_support_score: 8,
  caffeine_cups_per_day: 1,
  mood_variability: 2,
  financial_strain: 2,
  mindfulness_minutes_per_day: 25,
};

const form = document.querySelector("#profile-form");
const sampleButton = document.querySelector("#sample-button");
const statusLine = document.querySelector("#model-status");
const placeholder = document.querySelector("#result-placeholder");
const resultContent = document.querySelector("#result-content");
let bundle;

const flatten = (value) => Array.isArray(value[0]) ? value.flatMap(flatten) : value;

function linear(input, prefix) {
  const weights = bundle.model_state_dict[`${prefix}.weight`];
  const bias = bundle.model_state_dict[`${prefix}.bias`];
  return weights.map((row, i) => row.reduce((sum, weight, j) => sum + weight * input[j], bias[i]));
}

function batchNorm(input, prefix) {
  const state = bundle.model_state_dict;
  const gamma = state[`${prefix}.weight`];
  const beta = state[`${prefix}.bias`];
  const mean = state[`${prefix}.running_mean`];
  const variance = state[`${prefix}.running_var`];
  return input.map((value, i) => ((value - mean[i]) / Math.sqrt(variance[i] + 1e-5)) * gamma[i] + beta[i]);
}

function infer(profile) {
  const scaled = bundle.feature_columns.map((name, i) => (profile[name] - bundle.scaler_mean[i]) / bundle.scaler_scale[i]);
  let hidden = linear(scaled, "network.0");
  hidden = batchNorm(hidden, "network.1").map((x) => Math.max(0, x));
  hidden = linear(hidden, "network.4");
  hidden = batchNorm(hidden, "network.5").map((x) => Math.max(0, x));
  hidden = linear(hidden, "network.8").map((x) => Math.max(0, x));
  const logits = linear(hidden, "network.10");
  const max = Math.max(...logits);
  const exp = logits.map((x) => Math.exp(x - max));
  const sum = exp.reduce((a, b) => a + b, 0);
  return exp.map((x) => x / sum);
}

function showScores(scores) {
  const ranked = scores.map((score, index) => ({ name: bundle.class_names[index], score })).sort((a, b) => b.score - a.score);
  document.querySelector("#prediction-name").textContent = ranked[0].name;
  const scoreList = document.querySelector("#score-list");
  scoreList.replaceChildren(...ranked.map(({ name, score }) => {
    const row = document.createElement("div");
    row.className = "score-row";
    const caption = document.createElement("div");
    caption.className = "score-caption";
    const label = document.createElement("strong");
    label.textContent = name;
    const percentage = document.createElement("span");
    percentage.textContent = `${(score * 100).toFixed(1)}%`;
    caption.append(label, percentage);
    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = `${(score * 100).toFixed(2)}%`;
    track.append(fill);
    row.append(caption, track);
    return row;
  }));
  placeholder.hidden = true;
  resultContent.hidden = false;
}

sampleButton.addEventListener("click", () => {
  for (const [name, value] of Object.entries(sample)) form.elements.namedItem(name).value = value;
  form.requestSubmit();
});

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (!bundle || !form.reportValidity()) return;
  const profile = Object.fromEntries(bundle.feature_columns.map((name) => [name, Number(form.elements.namedItem(name).value)]));
  showScores(infer(profile));
});

fetch("./model.json", { cache: "no-store" })
  .then((response) => {
    if (!response.ok) throw new Error("Model weights could not be loaded.");
    return response.json();
  })
  .then((data) => {
    bundle = data;
    statusLine.textContent = "Model loaded · inputs stay in this browser";
  })
  .catch(() => {
    statusLine.textContent = "Couldn’t load the model. Refresh to try again.";
    statusLine.classList.add("error");
    form.querySelector("button[type=submit]").disabled = true;
    sampleButton.disabled = true;
  });
