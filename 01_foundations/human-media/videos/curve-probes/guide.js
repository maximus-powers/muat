"use strict";
const { paint, ease, C, PI, sin, cos } = require("./kit.js");

const labels = ["The copy", "Three errors", "Blends", "Probes", "Size", "Signs", "Activations", "Averages"];
const ink = [C.blue, C.coral, C.green, C.gold, C.green, C.violet, C.violet, C.coral];
const widths = [158, 192, 141, 149, 117, 128, 193, 174];

/** Draw a small version of the mathematical picture used for this question. */
function symbol(d, topic, x, y, color) {
  const wave = (f, c = color) => d.plot(f, 0, 1, (t, a) => [x - 12 + 24*t, y - a*8], c, 2.2, "", 1, 26);
  switch (topic) {
    case 1: wave(t => sin(2*PI*t)); break;
    case 2: [6,12,19].forEach((h,i) => d.fill(x-11+8*i,y+9-h,5,h,color,1)); break;
    case 3: wave(t => cos(PI*t)); wave(t => -cos(PI*t)); d.line(x-12,y,x+12,y,color,1.8); break;
    case 4: wave(t => sin(2*PI*t)); for (const f of [-1,1]) d.dot(x+6*f,y+8*f,3.4,color); break;
    case 5: for (const a of [-9,0,9]) d.rect(x+a-2.5,y-8,5,16,color,1.6,1); break;
    case 6: d.line(x-13,y,x-3,y,color,2.3); d.line(x-8,y-5,x-8,y+5,color,2.3); d.line(x+3,y,x+13,y,color,2.3); break;
    case 7: wave(t => cos(PI*t)); d.line(x-12,y,x+12,y,color,1.4,"3 3"); d.dot(x,y,3.2,color); break;
    case 8: wave(t => 1.95*Math.exp(-155*(t-.62)**2)-.85); break;
  }
}

/** Use the full canvas until the table of contents. Fade the header in with
 * its first diagram. Standalone proof excerpts start with the guide visible. */
function guided(svg, topic, secondsFromOverview = Infinity) {
  if (secondsFromOverview < 0) return svg;
  const inner = svg.replace(/^[\s\S]*?<svg[^>]*>/,"").replace(/<\/svg>\s*$/,"");
  return paint(d => {
    d.move(48,54,.925,()=>d.raw(inner));
    d.fade(ease(secondsFromOverview / 0.32), () => {
      let x = 14;
      d.line(x,51,1266,51,"#283343",1.5);
      labels.forEach((label,i) => {
        const active = i+1 === topic || topic === 0;
        const color = active ? ink[i] : "#73849C";
        const center = x+widths[i]/2;
        if (active) d.line(x+10,51,x+widths[i]-10,51,color,3.2);
        symbol(d,i+1,center-6-5.2*label.length,26,color);
        d.text(center+16,34,label,22,active ? C.ink : "#8190A7",active?"sb":"s");
        x += widths[i];
      });
    });
  });
}

module.exports = { guided, ink, labels, symbol };
