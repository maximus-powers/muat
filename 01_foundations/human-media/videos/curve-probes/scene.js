"use strict";
const { paint, ease, clamp } = require("./kit.js");
const { guided } = require("./guide.js");
const timeline = require("./timing.json");
const shots = { wave: require("./wave.js").shots, fingerprint: require("./fingerprint.js").shots };
const AT = Object.fromEntries(timeline.map(t => [t.draw, t]));
const key = (m, j) => m + "." + j;
function address(at) {
  const i = at.indexOf(".");
  return [at.slice(0, i), Number(at.slice(i + 1))];
}
/* What a shot knows about the moment: `m` and `k` are its module and the cue being spoken. */
function shotContext(cue, seconds, m, k) {
  const talk = Math.max(0.001, cue.stop - cue.speech);
  const sp = clamp((seconds - cue.speech) / talk);
  const where = (j, phrase) => {
    const turn = AT[key(m, j)];
    if (!turn) throw Error("No cue is drawn as " + key(m, j));
    const i = turn.text.indexOf(phrase);
    if (i < 0) throw Error("Cue " + turn.id + " (drawn as " + key(m, j) + ') lacks the words "' + phrase + '"');
    return i / turn.text.length;
  };
  const lin = (j, x, y) => (j < k ? 1 : j > k ? 0 : clamp((sp - x) / Math.max(1e-3, y - x)));
  return {
    k, sp, talk, now: seconds,
    t: seconds - cue.start, since: seconds - cue.speech, hold: Math.max(0, seconds - cue.stop),
    is: (j) => j === k, past: (j) => k > j, from: (j) => k >= j,
    /* 0 to 1 once `phrase` of cue j is spoken, over `span` seconds. Stays 1 afterward. */
    on: (j, phrase, span = 0.5) => {
      const x = where(j, phrase);
      return j < k ? 1 : j > k ? 0 : ease(((sp - x) * talk) / span);
    },
    /* Linear 0 to 1 between two phrases of cue j: from its start, or to its end, when one is left out. */
    run: (j, a, b) => lin(j, a == null ? 0 : where(j, a), b == null ? 1 : where(j, b)),
    /* Linear 0 to 1 through the speech of cue j. */
    cue: (j) => lin(j, 0, 1),
    /* 0 to 1 at the start of cue j. */
    in: (j, span = 0.5) => (j < k ? 1 : j > k ? 0 : ease((seconds - cue.speech) / span)),
    /* 0 to 1 once the speech of cue j has ended. */
    after: (j, span = 0.5) => (j < k ? 1 : j > k ? 0 : ease((seconds - cue.stop) / span)),
  };
}


function frame(cue, seconds) {
  // Freeze the completed drawing before its fade, then resume the scene clock.
  if (cue.stillFrame != null) {
    const start = cue.stillFrame / 24;
    if (seconds >= start) seconds = Math.max(start, seconds - 1);
    cue = { ...cue, end: cue.end - 1 };
  }
  const [name, number] = address(cue.draw);
  const shot = shots[name].find(item => item.cues.includes(number));
  const context = shotContext(cue, seconds, name, number);
  const enter = number === shot.cues[0] ? ease((seconds - cue.speech + 0.2) / 0.4) : 1;
  const leave = number === shot.cues.at(-1) ? ease((cue.end - seconds) / 0.25) : 1;
  const svg = paint(d => d.fade(Math.min(enter, leave), () => shot.draw(d, context)));
  return guided(svg, Number(cue.id.split(".")[0]));
}

module.exports = { timeline, frame };
