/* Run against the generated player on file:// with a disposable offline browser. */
const assert = require("node:assert/strict");
const {createHash} = require("node:crypto");
const fs = require("node:fs");
const {join, resolve} = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

const out = resolve(process.argv[2]);
const read = name => fs.readFileSync(join(out, name), "utf8");
const timeline = JSON.parse(read("timeline.json"));
const report = JSON.parse(read("report.json"));
const edit = JSON.parse(fs.readFileSync(join(__dirname, "short.json"), "utf8"));
const index = pathToFileURL(join(out, "dist/index.html")).href;
const summary = {starts: 0, stops: 0, jumps: [], frames: 0, captions: 0, widths: []};
const html = read("dist/index.html");
const source = JSON.parse(read("dist/extended/index.html").match(/const turns=(\[.*?\]);\s*const picture=/s)[1]);
const turns = timeline.clips.flatMap(c => c.cues);

function checkFiles() {
  assert.equal(read("dist/script.txt"), read("SHORT.md"));
  assert.equal(source.length, 181);
  assert.equal(timeline.clips.length, 19);
  assert.equal(turns.length, 64);
  assert.equal(timeline.samples, report.samples);
  assert.equal(timeline.rate, 24000);
  assert.equal(timeline.fixture, report.fixture);
  assert.equal(timeline.fixture, turns.some(c => c.kind === "caption"));
  assert.equal([...html.matchAll(/id="track"/g)].length, 1);
  const encoded = html.match(/id="track"[^>]*>([^<]+)</)[1];
  assert.equal(createHash("sha256").update(Buffer.from(encoded, "base64")).digest("hex"), report.flacSha256);
  for (const href of ["paper.pdf", "selection/fingerprint.html", "extended/index.html", "script.txt"]) {
    assert.ok(html.includes('href="' + href + '"'));
    assert.ok(fs.statSync(join(out, "dist", href)).size);
  }
  let cursor = 0, i = 0, prev = -1;
  for (const [s, [heading, group]] of edit.entries()) {
    for (const {title, ids} of group) {
      const clip = timeline.clips[i++];
      assert.equal(clip.section, s+1);
      assert.equal(clip.heading, heading);
      assert.equal(clip.title, title);
      assert.equal(clip.start, cursor);
      assert.deepEqual(clip.cues.map(t => t.id), ids);
      for (const t of clip.cues) {
        const idx = source.findIndex(c => c.id === t.id);
        assert.ok(idx > prev);
        prev = idx;
        const original = source[idx];
        assert.equal(t.text, original.text);
        assert.equal(t.chapter, original.chapter);
        assert.equal(t.title, original.title);
        assert.equal(t.start, cursor);
        assert.equal(t.sourceStart, Math.round(original.start * timeline.rate));
        for (const k of ["start", "speech", "stop", "end"]) {
          assert.equal(t[k] - cursor, Math.round(original[k] * timeline.rate) - t.sourceStart);
        }
        assert.equal(t.captions.map(p => p.text).join(" "), t.text);
        assert.equal(t.captions.at(-1).until, t.stop);
        assert.ok(read("SHORT.md").includes("`" + t.id + "` " + t.text));
        cursor = t.end;
      }
      assert.equal(clip.end, cursor);
    }
  }
  assert.equal(cursor, timeline.samples);
  assert.ok(cursor / timeline.rate >= 300 && cursor / timeline.rate <= 600);
}

async function layout(page) {
  for (const [width, height] of [[1366,768], [1024,768], [768,1024], [390,844], [320,700]]) {
    await page.setViewportSize({width, height});
    const errors = await page.evaluate(() => {
      const failures = [];
      if (document.documentElement.scrollWidth > innerWidth) failures.push("horizontal overflow");
      if (document.querySelectorAll("main section").length !== 6) failures.push("section count");
      if (document.querySelectorAll("article").length !== 19) failures.push("clip count");
      if (getComputedStyle($("#toolbar")).position !== "sticky") failures.push("navigation");
      for (const [i, {row, player}] of views.entries()) {
        const stage = player.stage.getBoundingClientRect();
        const screen = player.root.getBoundingClientRect();
        const notes = $(".notes", row).getBoundingClientRect();
        if (Math.abs(stage.height - stage.width * 9 / 16) > 1) failures.push("aspect " + i);
        if (innerWidth <= 740 ? notes.top < screen.bottom : notes.left < screen.right) failures.push("order " + i);
        if (stage.width < 250 || player.range.clientWidth < 30) failures.push("width " + i);
        if ($(".transport", row).scrollWidth > player.root.clientWidth + 1) failures.push("controls " + i);
        if (i === 0 && stage.top > innerHeight * .75) failures.push("first row");
      }
      return failures;
    });
    assert.deepEqual(errors, [], width + " " + errors.join(", "));
    summary.widths.push(width);
  }
  await page.setViewportSize({width:1280, height:850});
}

async function controls(page) {
  const rows = page.locator("article");
  const button = (i, cls = ".toggle") => rows.nth(i).locator(cls);
  for (let i = 0; i < 19; ++i) {
    const clip = timeline.clips[i];
    const start = await page.evaluate(i => {
      const {player} = views[i];
      return [player.sample, player.root.dataset.cue, player.range.valueAsNumber];
    }, i);
    assert.deepEqual(start, [clip.start, clip.id, 0]);
    await button(i, ".stage").click();
    await page.waitForFunction(i => active?.node && active.player === views[i].player &&
      active.player.sample > active.player.start, i);
    assert.deepEqual(await page.evaluate(() => [active.from, active.node.buffer.length,
      document.querySelectorAll('[data-playing=true]').length]), [clip.start, timeline.samples, 1]);
    summary.starts++;
    await page.evaluate(i => {
      const {range} = views[i].player;
      range.value = Number(range.max) - 2400;
      range.dispatchEvent(new Event("input"));
    }, i);
    await page.waitForFunction(i => !active && views[i].player.sample === views[i].clip.end, i);
    const stop = await page.evaluate(i => {
      const {player} = views[i];
      return [player.sample, player.root.dataset.cue, player.range.valueAsNumber, player.root.dataset.playing];
    }, i);
    assert.deepEqual(stop, [clip.end, clip.cues.at(-1).id, clip.end - clip.start, "false"]);
    summary.stops++;
  }
  const browserPcm = await page.evaluate(async () => {
    const audio = await decoding;
    const floats = audio.getChannelData(0);
    const pcm = new Int16Array(floats.length);
    // Chromium normalizes positive and negative signed PCM against their respective extrema.
    for (let i = 0; i < floats.length; ++i) {
      pcm[i] = Math.round(floats[i] * (floats[i] > 0 ? 32767 : 32768));
    }
    const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", pcm.buffer));
    return Array.from(hash, b => b.toString(16).padStart(2, "0")).join("");
  });
  assert.equal(browserPcm, report.pcmSha256, "browser and FFmpeg decoded different samples");
  summary.decodedSamples = timeline.samples;
  await button(0).click();
  await page.waitForFunction(() => views[0].player.sample < rate);
  await button(1).click();
  await page.waitForFunction(() => active?.node && active.player === views[1].player);
  assert.equal(await page.locator('[data-playing=true]').count(), 1);
  const before = await page.evaluate(() => views[0].player.sample);
  await button(1, "select").selectOption("1.5");
  await page.waitForFunction(() => active?.node?.playbackRate.value === 1.5);
  await button(1).click();
  assert.equal(await page.evaluate(() => views[0].player.sample), before);
  await button(1, ".cc").click();
  assert.equal(await button(1, ".caption").isVisible(), false);
  await button(1, ".cc").click();
  assert.equal(await button(1, ".caption").isVisible(), true);
  await page.click("#watch");
  await page.waitForFunction(() => active?.player === movie && movie.sample > 0);
  assert.equal(await page.locator("#cinema").isVisible(), true);
  await page.evaluate(() => {
    movie.range.value = clips[0].end - 6000;
    movie.range.dispatchEvent(new Event("input"));
  });
  await page.waitForFunction(() => active?.node && movie.sample < clips[0].end);
  const node = await page.evaluateHandle(() => active.node);
  await page.waitForFunction(() => movie.sample > clips[0].end && movie.root.dataset.cue === clips[1].id);
  assert.ok(await page.evaluate(node => active.node === node, node), "discontinuous audio at clip boundary");
  await node.dispose();
  await page.click("#cinema .toggle");
  await page.locator("#cinema input").press("ArrowRight");
  assert.ok(await page.evaluate(() => movie.sample >= clips[1].start + 5*rate && !active));
  await page.evaluate(() => movie.seek(clips[14].start));
  assert.equal(await page.locator("#cinema .player").getAttribute("data-cue"), "5.19");
  await page.click("#cinema .toggle");
  await page.waitForFunction(() => active?.node && movie.sample > clips[14].start);
  await page.keyboard.press("Escape");
  await page.waitForFunction(() => !active && !cinema.open);
  summary.continuous = summary.seek = summary.singleSource = true;
}

async function links(page) {
  for (const id of ["5.11", "5.19", "6.15", "6.19"]) {
    await page.goto("about:blank");
    await page.goto(index + "#" + id);
    await page.waitForFunction(id => byCue.get(id).player.sample === byCue.get(id).cue.start &&
      byCue.get(id).row.getBoundingClientRect().top < innerHeight, id);
    assert.ok(await page.evaluate(id => !active && byCue.get(id).player.root.dataset.cue === id, id));
    summary.jumps.push(id);
  }
  const result = await page.evaluate(async () => {
    let frames = 0, captions = 0, jumps = 0;
    const check = (ok, msg) => { if (!ok) throw new Error(msg); };
    for (const [id, {cue, player, row}] of byCue) {
      const changed = new Promise(resolve => window.addEventListener("hashchange", resolve, {once:true}));
      location.hash = id;
      await changed;
      check(!active && player.sample === cue.start && player.root.dataset.cue === id, "cue link " + id);
      check(row.getBoundingClientRect().top < innerHeight, "cue location " + id);
      ++jumps;
      const clip = player.group[0];
      for (const sample of [cue.start, Math.round((cue.start + cue.end) / 2), cue.end - 1]) {
        player.seek(sample);
        const svg = player.stage.querySelector("svg");
        check(svg?.getAttribute("viewBox") === "0 0 1280 720", "stage " + id);
        check(!/NaN|Infinity|undefined/.test(svg.outerHTML), "invalid frame " + id);
        check(player.root.dataset.cue === id, "sample dispatch " + id);
        if (!["1.01", "1.02"].includes(id)) {
          check(svg.textContent.includes("§ " + clip.section + "    " + clip.heading), "section heading " + id);
        }
        if (id === "1.16") check(svg.textContent.includes("Category theory"), "grid");
        if (id === "5.19") check(svg.textContent.includes("Spoken input"), "spoken word");
        if (id === "12.04") check(svg.textContent.includes("One line, two directions"), "closing");
        ++frames;
      }
      for (const part of cue.captions) {
        player.seek(part.until - 1);
        check(player.caption.textContent === part.text, "caption " + id);
        ++captions;
      }
    }
    return {frames, captions, jumps};
  });
  assert.equal(result.jumps, 64);
  summary.frames = result.frames;
  summary.captions = result.captions;
  summary.cueLinks = result.jumps;
  assert.deepEqual(timeline.extendedIds, source.map(t => t.id).filter(id => !turns.some(t => t.id === id)));
  await page.goto(index + "#1.29");
  await page.waitForURL("**/extended/index.html#1.29");
  await page.waitForFunction(() => media.paused && turns[last]?.id === "1.29");
  summary.extendedJump = true;
}

async function edits(page) {
  await page.goto(index + "#1.01");
  const first = page.locator("article").first();
  const toggle = first.locator(".switch");
  const fields = first.locator(".line textarea");
  const notes = first.locator(".notes");
  const legacyKey = "muat-paper1-short-" + (timeline.fixture ? "test-" : "") + "1.01";
  const nextKey = legacyKey.replace(/1\.01$/, "1.07");
  const old = {
    defaults: JSON.stringify(turns.slice(0, 6).map(t => [t.id, "Old line " + t.id])),
    note: "Earlier opening note", edits: {"1.01":"Earlier suggestion", "1.03":""}
  };
  const next = {defaults: JSON.stringify(timeline.clips[1].cues.map(t => [t.id, t.text])),
    note: "Unrelated note", edits: {"1.07":"Preserve this edit"}};
  assert.equal(await page.locator(".previous-feedback").count(), 0);
  await page.evaluate(([legacyKey, nextKey, old, next]) => {
    localStorage.setItem(legacyKey, JSON.stringify(old));
    localStorage.setItem(nextKey, JSON.stringify(next));
  }, [legacyKey, nextKey, old, next]);
  await page.reload();
  const latest = await page.locator("article").first().locator(".line textarea").evaluateAll(els => els.map(e=>e.value));
  assert.deepEqual(latest, turns.slice(0,6).map(t=>t.text));
  assert.equal(await notes.inputValue(), "");
  assert.equal(await page.locator("#problem").isVisible(), false);
  assert.equal(await page.locator(".previous-feedback").count(), 1);
  assert.equal(await page.locator("article").nth(1).locator(".line textarea").first().inputValue(), next.edits["1.07"]);
  assert.equal(await page.locator("article").nth(1).locator(".notes").inputValue(), next.note);
  assert.doesNotMatch(await page.evaluate(() => exportText()), /Earlier suggestion|Earlier opening note/);
  const previous = async () => {
    const pending = page.waitForEvent("download");
    await first.locator(".previous-feedback").click();
    const asset = await pending;
    assert.equal(asset.suggestedFilename(), "MUAT-clip-01-previous-feedback.json");
    assert.deepEqual(JSON.parse(fs.readFileSync(await asset.path(), "utf8")), old);
    await asset.delete();
    assert.equal(await page.evaluate(k => localStorage.getItem(k), legacyKey), JSON.stringify(old));
  };
  await previous();
  await page.evaluate(() => localStorage.setItem("muat-selection-v4-unrelated", "untouched"));
  await notes.fill("Review the opening.\nCheck the second arrow.");
  await toggle.click();
  assert.equal(await fields.count(), 6);
  await fields.first().fill("An alternative opening.");
  await fields.nth(1).fill("");
  await toggle.click();
  await toggle.click();
  assert.equal(await fields.first().inputValue(), "An alternative opening.");
  await page.reload();
  assert.equal(await notes.inputValue(), "Review the opening.\nCheck the second arrow.");
  await toggle.click();
  assert.equal(await fields.first().inputValue(), "An alternative opening.");
  assert.equal(await fields.nth(1).inputValue(), "");
  await previous();
  assert.equal(await page.evaluate(k => localStorage.getItem(k), nextKey), JSON.stringify(next));
  summary.previousOpening = true;
  assert.equal(await first.locator(".caption").textContent(), turns[0].captions[0].text);
  assert.equal(await first.locator(".recorded").first().textContent(), "Original · " + turns[0].text);
  await page.setViewportSize({width: 360, height: 780});
  await page.waitForFunction(() => Array.from(document.querySelectorAll(".editing .line textarea"))
    .every(t => t.scrollWidth <= t.clientWidth + 1 && t.scrollHeight <= t.clientHeight + 1));
  await first.locator(".timecode").nth(1).click();
  await page.waitForFunction(() => active?.node && active.player.root.dataset.cue === "1.02");
  await fields.first().focus();
  await page.waitForFunction(() => !active);
  await page.locator("article").nth(1).locator(".notes").fill("Keep this figure.");
  await page.click(".copy");
  const text = await page.evaluate(() => window.copied);
  const ms = Math.round(turns[1].start / 24);
  const secondTime = "00:" + String(Math.floor(ms / 1000)).padStart(2, "0") + "." + String(ms % 1000).padStart(3, "0");
  for (const expected of ["Clip 01", "00:00.000", secondTime, "1.01", "1.02", "Remove this line.",
    turns[0].text, "An alternative opening.", "Review the opening.", "Clip 02", "Keep this figure."]) {
    assert.ok(text.includes(expected), "missing export text " + expected);
  }
  const downloaded = page.waitForEvent("download");
  await page.click(".download");
  const file = await downloaded;
  assert.equal(file.suggestedFilename(), "MUAT-short-feedback.md");
  assert.equal(fs.readFileSync(await file.path(), "utf8"), text);
  await file.delete();
  await page.evaluate(() => { window.rejectCopy = true; });
  await page.click(".copy");
  assert.equal(await page.inputValue("#manual textarea"), text);
  await page.keyboard.press("Escape");
  await first.locator(".restore").click();
  await page.reload();
  await toggle.click();
  assert.equal(await fields.first().inputValue(), turns[0].text);
  assert.equal(await fields.nth(1).inputValue(), turns[1].text);
  assert.ok((await notes.inputValue()).includes("Review the opening."));
  assert.equal(await page.evaluate(() => localStorage.getItem("muat-selection-v4-unrelated")), "untouched");
  summary.reload = summary.restore = summary.copy = summary.download = true;
  await previous();
  const staleKey = await page.evaluate(() => {
    const key = Object.keys(localStorage).find(k => k.endsWith("-" + clips[0].scriptId));
    if (!key) throw new Error("Missing current opening draft");
    localStorage.setItem(key, JSON.stringify({defaults:"Earlier script", note:"Earlier note", edits:{}}));
    return key;
  });
  await page.reload();
  await notes.fill("A separate comment.");
  assert.equal(await page.evaluate(key => JSON.parse(localStorage.getItem(key)).note, staleKey), "Earlier note");
  assert.ok(await page.locator("#problem").isVisible());
  assert.ok((await page.evaluate(() => exportText())).includes("A separate comment."));
  summary.protectedOldDraft = true;
}

async function main() {
  checkFiles();
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM || undefined, headless: true,
    args: ["--disable-background-networking", "--disable-component-update", "--disable-sync",
           "--disable-gpu", "--mute-audio", "--no-first-run", "--no-default-browser-check"]
  });
  try {
    const context = await browser.newContext({offline:true, serviceWorkers:"block"});
    const errors = [];
    context.on("request", r => { if (/^https?:/.test(r.url())) errors.push("external request"); });
    const page = await context.newPage();
    page.setDefaultTimeout(6000);
    page.on("pageerror", e => errors.push(String(e)));
    page.on("console", m => { if (m.type() === "error") errors.push(m.text().slice(0, 240)); });
    await page.addInitScript(() => Object.defineProperty(navigator, "clipboard", {value: {
      async writeText(text) {
        if (window.rejectCopy) throw new Error("Clipboard unavailable");
        window.copied = text;
      }
    }}));
    await page.goto(index);
    assert.deepEqual(await page.evaluate(() => cut), timeline);
    await layout(page);
    await controls(page);
    await links(page);
    await edits(page);
    assert.deepEqual(errors, []);
    summary.browser = browser.version();
    summary.fixture = timeline.fixture;
    fs.writeFileSync(join(out, "browser.json"), JSON.stringify(summary, null, 2) + "\n");
    console.log(summary);
    await context.close();
  } finally { await browser.close(); }
}

main().catch(error => { console.error(String(error.stack).slice(0, 1800)); process.exitCode = 1; });
