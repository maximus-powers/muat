# From a few readings to a curve

These are the two curve sequences from the first two sections of
[The Behavioral Fingerprint](../../../../05_papers/paper1_muat/main.pdf).
The blue trace is the subject network's output. The gold points are the
measurements a second network can use to write the weights of a copy.

For a function on [0, 1] with values in [0, 1.15] and Lipschitz constant at
most 3, each reading at a point p confines the value at x to within
3 |x − p| of the reading. Intersect these intervals at every x to get the
gold boxes. The panels with 3, 7, 13 and 25 probes keep all earlier readings.
A finite panel can still leave more than one curve possible.

The hook and the explanations of universal approximation and Yoneda’s lemma
use the whole canvas. The guide appears with the table of contents and stays
visible for both of these excerpts. It names eight questions. The bright
label and underline follow the current question. These excerpts cover the
opening example and the first of the three errors.

The wave example has a different obstruction. The output is the square of
cos(x − θ). Its heights at 0° and 45° determine the entire output curve.
Sliding θ by 180° preserves the output but reverses the hidden cosine.
For an output model with one linear unit on (cos x, sin x) followed by
squaring, no single continuous choice of its weights copies this whole family
exactly from the two output readings. Two signed activations at those same
inputs recover the coefficients directly.

## Render

Use Node.js 20 or later. Run these commands here to check the examples and
write numbered SVG frames to new directories. The sequences are silent.
The timing file contains the matching narration excerpts and their positions
in the film, in seconds. The renderer skips gaps between excerpts.
When a cue has a `stillFrame`, that frame is held for one extra second at
24 fps. The original fade follows the pause.

```sh
node --test curves.test.js
node render.js fingerprint /tmp/fingerprint-frames
node render.js wave /tmp/wave-frames
```

To encode a silent clip with FFmpeg built with librsvg and libx264, run

```sh
ffmpeg -framerate 24 -c:v librsvg -width 1280 -height 720 \
  -i /tmp/fingerprint-frames/%05d.svg -c:v libx264 -pix_fmt yuv420p \
  -movflags +faststart /tmp/fingerprint.mp4
```
