const $ = (selector, root = document) => root.querySelector(selector);
const clone = id => $(id).content.firstElementChild.cloneNode(true);
const two = n => String(n).padStart(2, "0");
const rate = cut.rate;
const clips = cut.clips;

function time(samples, precise = false) {
  const ms = Math.round(1000 * samples / rate);
  return two(Math.floor(ms / 60000)) + ":" + two(Math.floor(ms / 1000) % 60) +
    (precise ? "." + String(ms % 1000).padStart(3, "0") : "");
}

let toast;
function announce(message) {
  $("#message").textContent = message;
  clearTimeout(toast);
  toast = setTimeout(() => { $("#message").textContent = ""; }, 3600);
}

// Decode once at the sample rate of the cut, even on a 44.1 or 48 kHz device.
let context, decoding, active;
async function decodedTrack() {
  const encoded = $("#track").textContent;
  const binary = atob(encoded);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; ++i) bytes[i] = binary.charCodeAt(i);
  const decoder = new OfflineAudioContext(1, 1, rate);
  const audio = await decoder.decodeAudioData(bytes.buffer);
  if (audio.length !== cut.samples || audio.sampleRate !== rate || audio.numberOfChannels !== 1) {
    throw new Error("The decoded recording does not match the timeline.");
  }
  $("#track").remove();
  return audio;
}

function position(session) {
  if (!session.node) return session.player.sample;
  const elapsed = Math.max(0, context.currentTime - session.when);
  return Math.min(session.player.end, session.from + Math.round(elapsed * rate * session.speed));
}

function pause() {
  if (!active) return;
  const session = active;
  active = null;
  cancelAnimationFrame(session.frame);
  const sample = position(session);
  if (session.node) {
    session.node.onended = null;
    session.node.stop();
    session.node.disconnect();
  }
  session.player.render(sample);
  session.player.playing(false);
}

async function play(player) {
  pause();
  if (player.sample === player.end) player.render(player.start);
  const session = {player, from: player.sample, speed: Number(player.speed.value)};
  active = session;
  player.playing(true);
  try {
    context ??= new AudioContext();
    const resume = context.resume();
    decoding ??= decodedTrack();
    const [audio] = await Promise.all([decoding, resume]);
    if (active !== session) return;
    const node = context.createBufferSource();
    session.node = node;
    node.buffer = audio;
    node.playbackRate.value = session.speed;
    node.connect(context.destination);
    node.onended = () => {
      if (active !== session) return;
      active = null;
      cancelAnimationFrame(session.frame);
      node.disconnect();
      player.render(player.end);
      player.playing(false);
    };
    // Stop on the audio clock. A stalled or hidden tab cannot spill into the next clip.
    session.when = context.currentTime + 0.02;
    node.start(session.when, session.from / rate);
    node.stop(session.when + (player.end - session.from) / (rate * session.speed));
    function tick() {
      if (session !== active) return;
      player.render(position(session));
      session.frame = requestAnimationFrame(tick);
    }
    tick();
  } catch (error) {
    if (session !== active) return;
    pause();
    decoding = undefined;
    const message = "Playback failed. Open this file in a browser with Web Audio and FLAC support.";
    $(".caption", player.root).hidden = false;
    $(".caption", player.root).textContent = message;
    console.error(error);
  }
}

// Keep the original chapter and ID for shot dispatch. Only the visible section
// label and the twelve progress marks belong to the long cut.
function draw(stage, cue, clip, sample) {
  const shot = {...cue, start: cue.start / rate, end: cue.end / rate,
    speech: cue.speech / rate, stop: cue.stop / rate};
  stage.innerHTML = film.draw(shot, sample / rate);
  const svg = stage.firstElementChild;
  svg.setAttribute("aria-hidden", "true");
  const title = svg.querySelector(':scope > text[x="257"], :scope > text[x="255"]');
  if (title?.textContent.startsWith("§")) {
    const figure = title.textContent.includes("Figure 1.") ? "    ·    Figure 1" : "";
    title.textContent = "§ " + clip.section + "    " + clip.heading + figure;
  }
  for (const mark of svg.querySelectorAll(':scope > rect[y="39"][width="13"][height="5"]')) mark.remove();
}

class Player {
  constructor(group, name) {
    this.group = group;
    this.start = group[0].start;
    this.end = group.at(-1).end;
    this.root = clone("#screen");
    this.root.setAttribute("aria-label", name);
    this.name = name;
    this.stage = $(".stage", this.root);
    this.toggle = $(".toggle", this.root);
    this.caption = $(".caption", this.root);
    this.cc = $(".cc", this.root);
    this.speed = $("select", this.root);
    this.counter = $("output", this.root);
    this.range = $("input", this.root);
    this.range.max = this.end - this.start;
    this.range.setAttribute("aria-label", "Seek " + name);
    this.range.oninput = () => this.seek(this.start + this.range.valueAsNumber);
    this.range.onkeydown = event => {
      const step = {ArrowLeft: -5, ArrowRight: 5, ArrowUp: 5, ArrowDown: -5}[event.key];
      if (step) {
        event.preventDefault();
        this.seek(this.sample + step * rate);
      }
    };
    this.toggle.onclick = this.stage.onclick = () => active?.player === this ? pause() : play(this);
    this.speed.onchange = () => { if (active?.player === this) play(this); };
    this.cc.onclick = () => {
      this.caption.hidden = !this.caption.hidden;
      this.cc.setAttribute("aria-pressed", String(!this.caption.hidden));
    };
    const expand = $(".expand", this.root);
    expand.hidden = !document.fullscreenEnabled || !this.root.requestFullscreen;
    expand.onclick = async () => {
      try {
        if (document.fullscreenElement) await document.exitFullscreen();
        else await this.root.requestFullscreen();
      } catch { announce("Full screen is unavailable in this window."); }
    };
    this.playing(false);
    this.render(this.start);
  }

  playing(on) {
    const label = (on ? "Pause " : "Play ") + this.name;
    for (const el of [this.stage, this.toggle]) el.setAttribute("aria-label", label);
    this.root.dataset.playing = String(on);
    const path = on ? "M5 4h5v16H5zm9 0h5v16h-5z" : "M5 3v18l15-9z";
    this.toggle.innerHTML = '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="' + path + '"/></svg>';
  }

  seek(sample, resume = active?.player === this) {
    pause();
    this.render(Math.min(this.end, Math.max(this.start, sample)));
    if (resume && this.sample < this.end) play(this);
  }

  render(sample) {
    this.sample = sample;
    const at = Math.min(sample, this.end - 1);
    const clip = this.group.find(c => at < c.end);
    const cue = clip.cues.find(c => at < c.end);
    const frame = Math.floor(at * 24 / rate);
    if (frame !== this.frame) {
      this.frame = frame;
      draw(this.stage, cue, clip, frame * (rate / 24));
    }
    if (this.root.dataset.cue !== cue.id) {
      this.root.dataset.cue = cue.id;
      if (this.group.length > 1) $("#film-title").textContent = two(clips.indexOf(clip)+1) + " · " + clip.title;
    }
    const phrase = (cue.captions.find(p => at < p.until) || cue.captions.at(-1)).text;
    if (this.caption.textContent !== phrase) this.caption.textContent = phrase;
    this.range.value = sample - this.start;
    const clock = time(sample - this.start) + " / " + time(this.end - this.start);
    if (this.counter.textContent !== clock) {
      this.counter.textContent = clock;
      this.range.setAttribute("aria-valuetext", clock);
    }
  }
}

const cinema = $("#cinema");
const movie = new Player(clips, "film");
cinema.append(movie.root);
$("#watch").onclick = () => {
  cinema.showModal();
  play(movie);
};
cinema.onclose = () => { if (active?.player === movie) pause(); };
for (const dialog of document.querySelectorAll("dialog")) $(".close", dialog).onclick = () => dialog.close();
window.addEventListener("pagehide", pause);
$("#duration").textContent = time(cut.samples);
$("#notice").hidden = !cut.fixture;

// Suggestions are separate from the captions and from every extended review.
const views = [];
const byCue = new Map();
const navTitles = ["Behavior", "Probes", "Half-turn", "Mixtures", "Fingerprint", "Training"];
function warn(message) {
  $("#problem").hidden = false;
  $("#problem").textContent = message;
}

function feedbackFor(clip, row) {
  const legacyKey = "muat-paper1-short-" + (cut.fixture ? "test-" : "") + clip.id;
  const key = clip.scriptId ? legacyKey + "-" + clip.scriptId : legacyKey;
  // Keep the prior draft in its original key. Its wording is available only
  // through an explicit download and never pre-fills the revised script.
  if (clip.scriptId) {
    let previous;
    try {
      const saved = JSON.parse(localStorage.getItem(legacyKey));
      const lines = saved && JSON.parse(saved.defaults);
      if (Array.isArray(lines) && lines.length === clip.cues.length &&
          lines.every((pair, i) => Array.isArray(pair) && pair.length === 2 &&
            pair[0] === clip.cues[i].id && typeof pair[1] === "string") &&
          typeof saved.note === "string" && saved.edits && typeof saved.edits === "object" &&
          !Array.isArray(saved.edits) && Object.entries(saved.edits).every(([id, value]) =>
            clip.cues.some(c => c.id === id) && typeof value === "string") &&
          (saved.note || Object.keys(saved.edits).length)) previous = saved;
    } catch { /* Leave unreadable history untouched. */ }
    if (previous) {
      const button = document.createElement("button");
      button.className = "link hint previous-feedback";
      button.type = "button";
      button.textContent = "Download previous feedback";
      button.onclick = () => download(JSON.stringify(previous, null, 2) + "\n",
        "MUAT-clip-01-previous-feedback.json", "application/json");
      $(".local", row).after(button);
    }
  }
  const defaults = JSON.stringify(clip.cues.map(c => [c.id, c.text]));
  let writable = true;
  let data = {defaults, note: "", edits: {}};
  try {
    const raw = localStorage.getItem(key);
    if (raw !== null) {
      const stored = JSON.parse(raw);
      if (stored.defaults !== defaults || typeof stored.note !== "string" ||
          !stored.edits || typeof stored.edits !== "object" || Array.isArray(stored.edits) ||
          !Object.entries(stored.edits).every(([id, text]) =>
            clip.cues.some(c => c.id === id) && typeof text === "string")) {
        throw new Error("Incompatible feedback");
      }
      data = stored;
    }
  } catch {
    writable = false;
    warn("Some saved feedback is unavailable or belongs to another script. Export your work before closing.");
  }
  function save() {
    if (writable) {
      try { localStorage.setItem(key, JSON.stringify(data)); }
      catch {
        writable = false;
        warn("Browser storage is unavailable. Copy or download your feedback before closing.");
      }
    }
    return writable;
  }
  return {data, save, available: () => writable};
}

function editClip(row, clip, player, index) {
  const storage = feedbackFor(clip, row);
  const {data} = storage;
  const notes = $(".notes", row);
  const script = $(".script", row);
  const restore = $(".restore", row);
  const toggle = $(".switch", row);
  const hint = $(".local", row);
  const lines = [];
  notes.id = "notes-" + index;
  $("label", row).htmlFor = notes.id;
  notes.setAttribute("aria-label", "Notes for " + clip.title);
  notes.value = data.note;
  notes.onfocus = pause;
  notes.oninput = () => { data.note = notes.value; update(true); };
  script.id = "script-" + index;
  toggle.setAttribute("aria-controls", script.id);
  toggle.setAttribute("aria-label", "Edit script for " + clip.title);
  toggle.onclick = () => {
    script.hidden = !script.hidden;
    row.classList.toggle("editing", !script.hidden);
    toggle.setAttribute("aria-checked", String(!script.hidden));
    if (!script.hidden) {
      pause();
      for (const line of lines) fit(line.field);
    }
  };
  function update(save) {
    if (save) storage.save();
    const count = Object.keys(data.edits).length;
    const changed = !!count || !!data.note;
    restore.hidden = !count;
    row.classList.toggle("changed", changed);
    const state = !storage.available() ? "Export before closing" :
      changed ? "Saved in this browser" : "Private to this browser";
    hint.textContent = state + (count ? " · " + count + (count === 1 ? " script edit" : " script edits") : "");
    for (const {box, cue, original} of lines) {
      const edited = Object.hasOwn(data.edits, cue.id);
      original.hidden = !edited;
      box.classList.toggle("modified", edited);
    }
  }
  for (const cue of clip.cues) {
    const box = document.createElement("div");
    box.className = "line";
    const jump = document.createElement("button");
    jump.className = "timecode link";
    jump.textContent = time(cue.start, true) + " · " + cue.id;
    jump.setAttribute("aria-label", "Play from " + jump.textContent);
    jump.onclick = () => player.seek(cue.start, true);
    const field = document.createElement("textarea");
    field.value = data.edits[cue.id] ?? cue.text;
    field.placeholder = "Proposed cut";
    field.setAttribute("aria-label", "Script for cue " + cue.id);
    field.onfocus = pause;
    field.oninput = () => {
      if (field.value === cue.text) delete data.edits[cue.id];
      else data.edits[cue.id] = field.value;
      fit(field);
      update(true);
    };
    const original = document.createElement("div");
    original.className = "recorded";
    original.textContent = "Original · " + cue.text;
    box.append(jump, field, original);
    script.append(box);
    lines.push({cue, box, field, original});
  }
  restore.onclick = () => {
    pause();
    data.edits = {};
    for (const {field, cue} of lines) { field.value = cue.text; fit(field); }
    update(true);
  };
  update(false);
  return data;
}

function fit(field) {
  field.style.height = "auto";
  field.style.height = field.scrollHeight + 3 + "px";
}

let section;
for (const [i, clip] of clips.entries()) {
  const n = clip.section;
  if (!section || section.id !== "section-" + n) {
    section = document.createElement("section");
    section.id = "section-" + n;
    const head = document.createElement("div");
    head.className = "section-head flex spread";
    head.innerHTML = '<h2><span class="number"></span></h2><span class="meta"></span>';
    $(".number", head).textContent = two(n);
    $("h2", head).append(clip.heading);
    const group = clips.filter(c => c.section === n);
    $(".meta", head).textContent = group.length + " clips · " + time(group.at(-1).end - clip.start);
    section.append(head);
    $("#review").append(section);
    const link = document.createElement("a");
    link.href = "#" + section.id;
    link.setAttribute("aria-label", n + ". " + clip.heading);
    link.title = clip.heading;
    link.innerHTML = "<b>" + two(n) + "</b><span>" + navTitles[n-1] + "</span>";
    $("#sections").append(link);
  }
  const row = clone("#clip");
  const name = "clip-" + two(i+1);
  row.setAttribute("aria-labelledby", name);
  $("h3", row).id = name;
  $("h3", row).textContent = clip.title;
  $(".label", row).textContent = "Clip " + two(i+1);
  $(".label", row).href = "#" + clip.id;
  $(".meta", row).textContent = time(clip.start) + " – " + time(clip.end);
  const player = new Player([clip], clip.title);
  row.insertBefore(player.root, $(".review", row));
  const feedback = editClip(row, clip, player, i);
  views.push({row, player, clip, feedback});
  for (const cue of clip.cues) byCue.set(cue.id, {row, player, cue});
  section.append(row);
}

function exportText() {
  const lines = ["# From Observations to Weights", "", "MUAT Paper 1 · Short film feedback", ""];
  for (const [index, {clip, feedback}] of views.entries()) {
    if (!feedback.note && !Object.keys(feedback.edits).length) continue;
    lines.push("## Clip " + two(index+1) + " · " + clip.title, "",
      time(clip.start, true) + "–" + time(clip.end, true) + " · " + clip.heading, "");
    if (feedback.note) lines.push("Notes", "", feedback.note, "");
    for (const cue of clip.cues) {
      if (!Object.hasOwn(feedback.edits, cue.id)) continue;
      const text = feedback.edits[cue.id];
      lines.push("### " + time(cue.start, true) + " · " + cue.id, "", "Original", "", cue.text, "",
        ...(text.trim() ? ["Suggested script", "", text] : ["Remove this line."]), "");
    }
  }
  if (lines.length === 4) lines.push("No notes or script changes yet.", "");
  return lines.join("\n");
}

$(".copy").onclick = async () => {
  const text = exportText();
  try {
    await navigator.clipboard.writeText(text);
    announce("Feedback copied. Paste it into chat.");
  } catch {
    const field = $("#manual textarea");
    field.value = text;
    $("#manual").showModal();
    field.select();
  }
};
function download(text, filename, type) {
  const url = URL.createObjectURL(new Blob([text], {type: type + ";charset=utf-8"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 3000);
}
$(".download").onclick = () => download(exportText(), "MUAT-short-feedback.md", "text/markdown");

function jump() {
  const target = byCue.get(location.hash.slice(1));
  if (!target) {
    // A bookmark for an omitted line still resolves in the extended film.
    if (cut.extendedIds.includes(location.hash.slice(1))) {
      pause();
      location.replace("extended/index.html" + location.hash);
    }
    return;
  }
  if (cinema.open) cinema.close();
  target.player.seek(target.cue.start, false);
  target.row.scrollIntoView({block: "start"});
}
for (const link of document.querySelectorAll("article .label")) {
  link.onclick = event => {
    if (link.hash === location.hash && !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey) {
      event.preventDefault();
      jump();
    }
  };
}
const sections = [...document.querySelectorAll("main section")];
function currentSection() {
  const current = sections.findLast(s => s.getBoundingClientRect().top <= $("#toolbar").offsetHeight + 32) || sections[0];
  for (const link of $("#sections").children) {
    if (link.hash === "#" + current.id) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}
window.addEventListener("resize", () => {
  for (const field of document.querySelectorAll(".editing .line textarea")) fit(field);
  currentSection();
});
window.addEventListener("scroll", currentSection, {passive: true});
window.addEventListener("hashchange", jump);
jump();
currentSection();
