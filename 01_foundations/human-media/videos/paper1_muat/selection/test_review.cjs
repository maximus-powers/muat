// Optional end-to-end smoke test. Only file and data URLs, no HTTP server.
const assert = require("node:assert/strict");
const { pathToFileURL } = require("node:url");
const { resolve } = require("node:path");
const puppeteer = require("puppeteer-core");

async function test() {
  const browser = await puppeteer.launch({
    executablePath: process.env.CHROMIUM || "chromium-headless-shell",
    pipe: true,
    args: process.getuid() === 0 ? ["--no-sandbox"] : [],
  });
  try {
    for (const width of [728, 390]) {
      const context = await browser.createBrowserContext();
      const page = await context.newPage();
      const failures = [];
      page.on("pageerror", (err) => failures.push(String(err)));
      await page.setViewport({ width, height: 1120 });
      await page.goto(pathToFileURL(resolve(process.argv[2])).href, { waitUntil: "load" });
      await page.waitForFunction(
        "document.getElementById('media').readyState >= 1 || document.getElementById('media').error",
      );
      assert.deepEqual(failures, []);
      const info = await page.evaluate(() => [
        media.error?.message,
        media.duration,
        turns.at(-1).end,
        document.body.scrollWidth,
        document.body.scrollHeight,
      ]);
      assert.ok(!info[0], String(info[0]));
      assert.ok(Math.abs(info[1] - info[2]) < 0.1);
      assert.ok(info[3] <= width);
      const single = await page.evaluate(() => chapters.length === 1);
      if (single) {
        const section = await page.evaluate(() => turns[0].chapter);
        assert.equal(await page.$eval("#chapters", (el) => el.value), String(section));
        assert.equal(await page.$$eval(".row", (els) => els.length), await page.evaluate(() => turns.length));
        await page.click(".jump");
        await page.waitForFunction("!media.paused && media.currentTime>.15");
        await page.click(".row textarea");
        await page.type(".row textarea", " edit");
        assert.ok(await page.evaluate(() => media.paused && markdown(false).includes(" edit")));
        await page.click(".undo");
        await page.evaluate(() => {
          const lastLine = document.querySelector(".row:last-child .jump");
          lastLine.click();
        });
        await page.waitForFunction("turns[last].id === turns.at(-1).id && !media.paused");
        assert.deepEqual(failures, []);
        await context.close();
        console.log(width + "px: section " + section + " playback, editing, restore and final jump passed");
        continue;
      }
      if (await page.evaluate(() => Boolean(archive))) {
        await page.click(".jump");
        await page.waitForFunction("!media.paused && !archive.paused && archive.currentTime>.1");
        await page.evaluate(() => media.pause());
      }
      await page.select("#chapters", "5");
      await page.click(".jump");
      await page.waitForFunction(
        "!media.paused && media.currentTime>turns.find(t=>t.chapter===5).start+0.2",
      );
      assert.equal(await page.$eval(".active", (el) => el.id), "line-5.01");
      await page.click(".row textarea");
      assert.ok(await page.$eval("#media", (el) => el.paused));
      await page.type(".row textarea", "***");
      await page.evaluate(() => {
        $("detail").open = true;
      });
      await page.type("#notes", "Check the slope");
      await page.reload({ waitUntil: "load" });
      await page.select("#chapters", "5");
      assert.ok((await page.$eval(".row textarea", (el) => el.value)).includes("***"));
      assert.equal(await page.$eval("#notes", (el) => el.value), "Check the slope");
      await page.evaluate(() => {
        const el = document.querySelector(".row textarea");
        el.value = "";
        el.dispatchEvent(new Event("input"));
      });
      const feedback = await page.evaluate(() => markdown(false));
      assert.match(feedback, /Check the slope/);
      assert.match(feedback, /Remove this line/);
      await page.click(".undo");
      assert.ok(await page.evaluate(() => turns.length === 99 && turns.every(t => lineText(t) === t.text)));
      const box = await page.evaluate(async () => {
        const errors = [];
        for (const cue of turns) {
          const ended = new Promise((resolve) => media.addEventListener("seeked", resolve, { once: true }));
          seek(cue, false);
          await ended;
          if (turns[last]?.id !== cue.id || document.querySelector(".active")?.id !== "line-" + cue.id)
            errors.push("Seek mismatch at " + cue.id);
        }
        for (const c of chapters) {
          show(c.chapter);
          for (const b of scriptBox.querySelectorAll("textarea")) {
            if (b.scrollHeight > b.clientHeight + 1 || b.scrollWidth > b.clientWidth + 1)
              errors.push(b.getAttribute("aria-label"));
          }
        }
        if (archive) {
          for (const c of turns.slice(4)) {
            $("frame").innerHTML=film.draw(c,c.start+.8*(c.end-c.start),picture,still);
            for (const el of $("frame").querySelectorAll("text")) {
              const r=el.getBoundingClientRect(), b=$("stage").getBoundingClientRect();
              if (r.left<b.left-1 || r.right>b.right+1 || r.bottom>b.bottom+1) errors.push(c.id+" "+el.textContent);
            }
          }
        }
        seek(turns[0], false);
        return errors;
      });
      assert.deepEqual(box, []);
      if (process.env.CAPTURE)
        await page.screenshot({ path: process.env.CAPTURE + "-" + width + ".png", fullPage: true });
      await page.select("#chapters", "9");
      await page.click(".jump");
      await page.waitForFunction(
        "!media.paused && media.currentTime>turns.find(t=>t.chapter===9).start+0.2",
      );
      assert.equal(await page.$eval(".active", (el) => el.id), "line-9.01");
      await page.evaluate(() => {
        media.pause();
        localStorage.removeItem(key);
      });
      assert.deepEqual(failures, []);
      console.log(
        width +
          "px: " +
          info[1].toFixed(3) +
          "s, layout, playback, seeks, pause, persistence, export and restore passed",
      );
      await context.close();
    }
  } finally {
    await browser.close();
  }
}
test().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
