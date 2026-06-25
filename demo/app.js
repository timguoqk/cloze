// Cloze demo — front-end logic (vanilla ES module, no build step).
// Loads ./clozes.json, renders one passage at a time with inline blanks,
// and runs a small keyboard-friendly quiz with scoring + theming.

const ADVANCE_DELAY = 850; // ms before moving to the next blank

// ---------- Theme ----------------------------------------------------------
const THEME_KEY = "cloze-theme";

function applyTheme(theme) {
  const root = document.documentElement;
  if (theme === "light" || theme === "dark") {
    root.setAttribute("data-theme", theme);
  } else {
    root.removeAttribute("data-theme");
  }
  const toggle = document.getElementById("theme-toggle");
  const isDark =
    theme === "dark" ||
    (theme == null &&
      window.matchMedia("(prefers-color-scheme: dark)").matches);
  toggle.setAttribute("aria-pressed", String(isDark));
}

function initTheme() {
  const stored = localStorage.getItem(THEME_KEY);
  applyTheme(stored);
  document.getElementById("theme-toggle").addEventListener("click", () => {
    const root = document.documentElement;
    const current =
      root.getAttribute("data-theme") ||
      (window.matchMedia("(prefers-color-scheme: dark)").matches
        ? "dark"
        : "light");
    const next = current === "dark" ? "light" : "dark";
    localStorage.setItem(THEME_KEY, next);
    applyTheme(next);
  });
}

// ---------- Utilities ------------------------------------------------------
function shuffle(arr) {
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

// ---------- State ----------------------------------------------------------
const state = {
  clozes: [], // working (possibly shuffled) order
  pIndex: 0, // current passage index
  bIndex: 0, // current blank index within passage
  results: [], // per-blank: null | true | false for the current passage
  locked: false, // input disabled during the advance animation
  totalCorrect: 0,
  totalAttempted: 0,
};

// ---------- DOM refs -------------------------------------------------------
const dom = {};
function cacheDom() {
  [
    "loading",
    "error",
    "error-detail",
    "retry",
    "quiz",
    "passage-pos",
    "blank-pos",
    "progress-bar",
    "passage",
    "choices",
    "complete",
    "complete-score",
    "complete-sub",
    "next-passage",
    "reveal",
    "restart",
    "score-correct",
    "score-attempted",
    "score-accuracy",
  ].forEach((id) => {
    dom[id] = document.getElementById(id);
  });
}

// ---------- Rendering ------------------------------------------------------
function currentPassage() {
  return state.clozes[state.pIndex];
}

function renderPassage() {
  const passage = currentPassage();
  dom.passage.innerHTML = "";

  passage.parts.forEach((part) => {
    if (part.t != null) {
      // Glue means no leading space (punctuation right after a blank).
      const prev = dom.passage.lastChild;
      if (!part.glue && prev) {
        dom.passage.appendChild(document.createTextNode(" "));
      }
      dom.passage.appendChild(document.createTextNode(part.t));
    } else {
      const i = part.blank;
      const slot = el("span", "blank");
      slot.dataset.blank = String(i);
      slot.setAttribute("role", "text");
      slot.setAttribute("aria-label", `blank ${i + 1}`);
      // Separate blanks from preceding text with a space.
      if (dom.passage.lastChild) {
        dom.passage.appendChild(document.createTextNode(" "));
      }
      dom.passage.appendChild(slot);

      const res = state.results[i];
      if (res != null) fillSlot(slot, i, res, false);
    }
  });

  updateActiveSlot();
}

function slotFor(i) {
  return dom.passage.querySelector(`.blank[data-blank="${i}"]`);
}

function fillSlot(slot, i, correct, animate) {
  const blank = currentPassage().blanks[i];
  const chosen = blank._chosen; // the word the user picked (or revealed)
  slot.classList.add("filled");
  slot.classList.remove("active");
  slot.innerHTML = "";

  if (correct) {
    slot.classList.add("correct");
    slot.appendChild(document.createTextNode(chosen));
  } else {
    slot.classList.add("wrong");
    slot.appendChild(el("span", "struck", chosen));
    slot.appendChild(el("span", "fix", blank.answer));
  }
  if (animate) {
    slot.classList.add("just-filled");
    slot.addEventListener(
      "animationend",
      () => slot.classList.remove("just-filled"),
      { once: true }
    );
  }
}

function updateActiveSlot() {
  const passage = currentPassage();
  dom.passage
    .querySelectorAll(".blank.active")
    .forEach((n) => n.classList.remove("active"));
  if (state.bIndex < passage.blanks.length) {
    const slot = slotFor(state.bIndex);
    if (slot && !slot.classList.contains("filled")) {
      slot.classList.add("active");
    }
  }
}

function renderChoices() {
  dom.choices.innerHTML = "";
  const passage = currentPassage();
  if (state.bIndex >= passage.blanks.length) return;

  const blank = passage.blanks[state.bIndex];
  // Shuffle once per blank and remember the order for keyboard mapping.
  if (!blank._order) blank._order = shuffle(blank.choices);

  blank._order.forEach((word, idx) => {
    const btn = el("button", "choice");
    btn.type = "button";
    btn.dataset.word = word;
    btn.setAttribute("aria-label", `Choice ${idx + 1}: ${word}`);
    btn.appendChild(el("span", "key", String(idx + 1)));
    btn.appendChild(el("span", "label", word));
    btn.addEventListener("click", () => choose(word, btn));
    dom.choices.appendChild(btn);
  });
}

function renderMeta() {
  const passage = currentPassage();
  dom["passage-pos"].textContent = `Passage ${state.pIndex + 1} of ${
    state.clozes.length
  }`;
  const done = Math.min(state.bIndex, passage.blanks.length);
  dom["blank-pos"].textContent = `Blank ${Math.min(
    state.bIndex + 1,
    passage.blanks.length
  )} of ${passage.blanks.length}`;

  const overallTotal = state.clozes.reduce(
    (n, c) => n + c.blanks.length,
    0
  );
  const overallDone =
    state.clozes
      .slice(0, state.pIndex)
      .reduce((n, c) => n + c.blanks.length, 0) + done;
  dom["progress-bar"].style.width =
    overallTotal === 0 ? "0%" : `${(overallDone / overallTotal) * 100}%`;
}

function renderScore() {
  dom["score-correct"].textContent = String(state.totalCorrect);
  dom["score-attempted"].textContent = String(state.totalAttempted);
  dom["score-accuracy"].textContent =
    state.totalAttempted === 0
      ? "—"
      : `${Math.round((state.totalCorrect / state.totalAttempted) * 100)}%`;
}

// ---------- Interaction ----------------------------------------------------
function choose(word, btnEl) {
  if (state.locked) return;
  const passage = currentPassage();
  if (state.bIndex >= passage.blanks.length) return;
  const blank = passage.blanks[state.bIndex];

  const correct = word === blank.answer;
  blank._chosen = word;
  state.results[state.bIndex] = correct;
  state.totalAttempted += 1;
  if (correct) state.totalCorrect += 1;
  state.locked = true;

  // Mark choices.
  const buttons = Array.from(dom.choices.querySelectorAll(".choice"));
  buttons.forEach((b) => {
    b.disabled = true;
    const w = b.dataset.word;
    if (w === blank.answer) b.classList.add("correct");
    else if (b === btnEl) b.classList.add("wrong");
    else b.classList.add("dim");
  });

  const slot = slotFor(state.bIndex);
  if (slot) fillSlot(slot, state.bIndex, correct, true);

  renderScore();
  setTimeout(advance, ADVANCE_DELAY);
}

function reveal() {
  if (state.locked) return;
  const passage = currentPassage();
  if (state.bIndex >= passage.blanks.length) return;
  const blank = passage.blanks[state.bIndex];

  // A reveal counts as an attempt but not as correct.
  blank._chosen = blank.answer;
  state.results[state.bIndex] = false;
  state.totalAttempted += 1;
  state.locked = true;

  const buttons = Array.from(dom.choices.querySelectorAll(".choice"));
  buttons.forEach((b) => {
    b.disabled = true;
    if (b.dataset.word === blank.answer) b.classList.add("correct");
    else b.classList.add("dim");
  });

  const slot = slotFor(state.bIndex);
  if (slot) {
    // Show the answer in the slot, styled as the revealed (correct) word.
    slot.classList.add("filled", "correct");
    slot.classList.remove("active");
    slot.innerHTML = "";
    slot.appendChild(document.createTextNode(blank.answer));
    slot.classList.add("just-filled");
  }

  renderScore();
  setTimeout(advance, ADVANCE_DELAY);
}

function advance() {
  state.locked = false;
  const passage = currentPassage();
  state.bIndex += 1;
  if (state.bIndex >= passage.blanks.length) {
    showComplete();
  } else {
    renderChoices();
    updateActiveSlot();
    renderMeta();
  }
}

function showComplete() {
  const passage = currentPassage();
  dom.choices.innerHTML = "";
  const correct = state.results.filter((r) => r === true).length;
  const total = passage.blanks.length;
  dom["complete-score"].textContent = `${correct} / ${total} correct`;
  let msg;
  const pct = total ? correct / total : 0;
  if (pct === 1) msg = "Flawless — every blank right.";
  else if (pct >= 0.5) msg = "Nicely done.";
  else msg = "Tricky one. Keep going!";

  const isLast = state.pIndex >= state.clozes.length - 1;
  dom["complete-sub"].textContent = isLast
    ? `${msg} That was the last passage.`
    : msg;
  dom["next-passage"].textContent = isLast
    ? "↺ Start over"
    : "Next passage →";

  dom.complete.classList.remove("hidden");
  dom["next-passage"].focus();
  renderMeta();
}

function nextPassage() {
  dom.complete.classList.add("hidden");
  if (state.pIndex >= state.clozes.length - 1) {
    // Wrap around and reshuffle for a fresh run.
    restart();
    return;
  }
  state.pIndex += 1;
  startPassage();
}

function startPassage() {
  const passage = currentPassage();
  state.bIndex = 0;
  state.results = new Array(passage.blanks.length).fill(null);
  // Reset per-blank cached order/choice from any previous run.
  passage.blanks.forEach((b) => {
    delete b._order;
    delete b._chosen;
  });
  dom.complete.classList.add("hidden");
  renderPassage();
  renderChoices();
  renderMeta();
  renderScore();
}

function restart() {
  state.clozes = shuffle(state.clozes);
  state.pIndex = 0;
  state.totalCorrect = 0;
  state.totalAttempted = 0;
  startPassage();
}

// ---------- Keyboard -------------------------------------------------------
function onKey(e) {
  if (e.target instanceof HTMLInputElement) return;
  // Number keys pick a choice.
  if (["1", "2", "3", "4"].includes(e.key)) {
    const idx = Number(e.key) - 1;
    const buttons = dom.choices.querySelectorAll(".choice");
    if (buttons[idx] && !buttons[idx].disabled) {
      e.preventDefault();
      buttons[idx].click();
    }
    return;
  }
  // Enter / ArrowRight advances when the complete panel is showing.
  if ((e.key === "Enter" || e.key === "ArrowRight") &&
      !dom.complete.classList.contains("hidden")) {
    e.preventDefault();
    nextPassage();
    return;
  }
  if (e.key.toLowerCase() === "r" && (e.ctrlKey || e.metaKey)) return;
}

// ---------- Boot -----------------------------------------------------------
function showError(detail) {
  dom.loading.classList.add("hidden");
  dom.quiz.classList.add("hidden");
  dom.error.classList.remove("hidden");
  dom["error-detail"].textContent = detail || "";
}

async function load() {
  dom.error.classList.add("hidden");
  dom.loading.classList.remove("hidden");
  dom.quiz.classList.add("hidden");
  try {
    const res = await fetch("./clozes.json", { cache: "no-cache" });
    if (!res.ok) throw new Error(`HTTP ${res.status} fetching clozes.json`);
    const data = await res.json();
    const clozes = (data && data.clozes) || [];
    if (!Array.isArray(clozes) || clozes.length === 0) {
      throw new Error("No clozes found in clozes.json");
    }
    state.clozes = shuffle(clozes);
    state.pIndex = 0;
    state.totalCorrect = 0;
    state.totalAttempted = 0;
    dom.loading.classList.add("hidden");
    dom.quiz.classList.remove("hidden");
    startPassage();
  } catch (err) {
    showError(String(err && err.message ? err.message : err));
  }
}

function init() {
  cacheDom();
  initTheme();
  dom.retry.addEventListener("click", load);
  dom["next-passage"].addEventListener("click", nextPassage);
  dom.reveal.addEventListener("click", reveal);
  dom.restart.addEventListener("click", restart);
  document.addEventListener("keydown", onKey);
  load();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
