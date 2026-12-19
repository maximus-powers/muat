# From Observations to Weights

*A Meta Universal Approximation Theorem* · MUAT Paper 1 · 09:00.375

## 1. From behavior to weights

### 01. An exact copy? · 00:00.000–00:38.833

- `00:00.000` · `1.01` How many questions would you have to ask a neural network before you could build a copy with the exact same behavior?
- `00:06.333` · `1.02` With enough questions, can neural networks be fingerprinted, merged, and edited across modalities and architectures?
- `00:13.583` · `1.03` Imagine a subject model. You can probe it with any input you like and record the activations inside the network.
- `00:20.083` · `1.04` Instead of encoding the subject's weights directly, you can train a hypernetwork to reconstruct the model from the activations caused by your probes.
- `00:27.375` · `1.05` How well does the output model match the subject model's behavior on new inputs?
- `00:32.458` · `1.06` We propose a Meta Universal Approximation Theorem to establish when this is possible and when it is not.

### 02. A function becomes a network · 00:38.833–01:11.792

- `00:38.833` · `1.07` Figure 1 brings two questions together. How do we turn a function into weights? And how do we know which function to build?
- `00:46.458` · `1.08` Start with the arrow on the left. Pick an input, follow the rule, and you get one point on this curve.
- `00:53.833` · `1.09` Keep the input and output in place. Put a neural network between them. With enough rectified linear units, we can follow any continuous curve on this interval as closely as we like.
- `01:06.417` · `1.10` That gives us weights for a function we already know. What if all we have are observations?

### 03. What a probe reveals · 01:11.792–01:53.333

- `01:11.792` · `1.11` In category theory, we can study an object through the arrows that point into it. Think of each arrow as a probe.
- `01:18.917` · `1.12` Start at the object, and follow the dashed arrow. Suppose we’ve chosen a value there. What does each probe see?
- `01:26.125` · `1.13` Follow the other route. Each probe gets a view of that value. If we reach the same probe in two steps, the answers have to agree.
- `01:34.625` · `1.14` Could two different values give all the same answers? One of the probes is the identity. It shows us the original value.
- `01:42.667` · `1.15` That’s the Yoneda lemma. Every consistent assignment comes from exactly one value. Now look at the empty corner. What would it take to close that loop with a neural network?

### 04. The missing corner · 01:53.333–02:17.667

- `01:53.333` · `1.16` Put the subject model where the object was. The dashed arrow tells us what we want the output model to do.
- `01:59.583` · `1.17` Take the long way around. Ask two questions. Give the answers and our request to a hypernetwork. Run the output model with the weights it writes.
- `02:08.708` · `1.18` Upstairs, the routes agree exactly. Down here, we only asked two questions. How close can the answers be, even on inputs we never tried?

## 2. What must the probes reveal?

### 05. Two probes to copy · 02:17.667–02:39.375

- `02:17.667` · `1.19` Here’s a family of subject models. Each graph has two straight segments that meet at the origin. The slopes can vary independently.
- `02:25.667` · `1.20` To copy the model, probe it at minus one and at one. Each answer pins down one side of the graph.
- `02:32.500` · `1.21` Take away the probe on the right. All of these models look identical to the hypernetwork. Which one should it copy?

### 06. One probe to edit · 02:39.375–02:50.917

- `02:39.375` · `1.22` Now change the request. Keep the left side, and make the right side flat.
- `02:45.125` · `1.23` One probe is enough. Every model that agrees on the left now calls for exactly the same output.

## 3. When a perfect fingerprint fails

### 07. A line has two directions · 02:50.917–03:26.583

- `02:50.917` · `1.27` Now give the hypernetwork every answer the subject model could ever give. Could copying still be impossible?
- `02:58.000` · `1.28` A continuous hypernetwork has to turn small changes in what it observes into small changes in the weights it writes.
- `03:04.542` · `1.30` Here’s the family. Pick a direction on the unit circle. Project an input onto that direction, and square the result.
- `03:12.333` · `1.31` Flip the arrow. The projection changes sign, and the square stays exactly the same.
- `03:18.458` · `1.32` We give the hypernetwork the entire projection matrix. It knows the line, so it can predict the subject model’s answer for every input.

### 08. The half-turn · 03:26.583–04:02.542

- `03:26.583` · `1.33` All we want back is one weight vector for the output model. Watch what happens as the arrow makes half a turn.
- `03:33.167` · `1.34` The matrix comes back to where it started. The hypernetwork sees exactly the same input, so it has to return the same vector.
- `03:40.458` · `1.35` Take the dot product of that weight vector with the moving arrow. Whatever value you start with, you finish with its negative.
- `03:47.750` · `1.36` If the weights vary continuously, that dot product has to pass through zero somewhere along the way.
- `03:54.417` · `1.37` Stop right there. Use the arrow itself as the input. The subject model gives one. The output model gives zero.

### 09. One more row · 04:02.542–04:25.375

- `04:02.542` · `1.39` Now let the output model add two squares. The hypernetwork can simply return the two rows of the projection matrix.
- `04:10.000` · `1.40` The squared responses add up to the squared length of the projection. That’s exactly the answer we wanted, all the way around.
- `04:18.875` · `1.41` We kept every measurement the same. We gave the output model one more row, and the obstruction disappeared.

## 4. A test for universal weight generation

### 10. Three behaviors, one triangle · 04:25.375–04:57.958

- `04:25.375` · `3.02` Take three functions. Give the hypernetwork three percentages that add up to a hundred. Each number says how much of one function to use.
- `04:34.333` · `3.03` At a corner we want just one function. Halfway along an edge we want the average of two. Inside the triangle we want a blend of all three.
- `04:42.583` · `3.04` Take one input. Mix the three answers. Now find one set of weights that gives the right blend on every input.
- `04:50.125` · `3.05` A single output architecture has to cover the whole triangle. Slide the proportions around. Its weights have to move continuously.

### 11. The finite-mixture test · 04:57.958–05:30.083

- `04:57.958` · `3.06` Here’s our Meta Universal Approximation Theorem. Take a compact family of tasks with continuous readings and targets. Ask when the readings alone set the limit.
- `05:08.917` · `3.07` We reach that limit on every such problem if and only if we can pass every finite mixture test, to any accuracy. We may choose the architecture for each list and tolerance.
- `05:20.792` · `3.15` There’s a simple way to pass. Approximate the functions separately, run those networks in parallel, and scale their output layers by the proportions.

## 5. A fingerprint in motion

### 12. Nine parameters, two readings · 05:30.083–06:00.292

- `05:30.083` · `5.11` Let’s look at the actual weights. This subject model has three rectified linear units. Each has an input weight, a bias and an output weight.
- `05:39.292` · `5.12` At one, the curve reaches eight tenths. At two, it reaches three tenths. Those two answers locate a single point on the square.
- `05:50.250` · `5.13` One linear hypernetwork serves the whole square. Each coordinate scales a fixed direction. Adding the two vectors gives three output weights on this plane.

### 13. Rescale the weights or edit the curve · 06:00.292–06:20.500

- `06:00.292` · `5.14` Watch the hidden units. Multiply the incoming weight and bias by a positive number, and divide the outgoing weight by that number. The weights change. The curve stays still.
- `06:10.500` · `5.15` Move the second coordinate to nine tenths. Watch the output curve rise on the right. Every answer from zero to one stays exactly where it was.

### 14. The missing direction · 06:20.500–06:50.917

- `06:20.500` · `5.16` Undo the edit. Now change the subject just beyond the second probe. Both readings stay the same. At three, the copy misses by seven tenths.
- `06:30.042` · `5.17` Add a third probe there, and give the hypernetwork a third direction. The weights lift off the plane. The curves agree everywhere again.
- `06:38.958` · `5.18` Why did two numbers ever suffice? The decoder already contained the two directions shared by the whole family. Here they were chosen by hand. Learning them is a separate question.

### 15. A shared behavioral space · 06:50.917–07:11.833

- `06:50.917` · `5.19` Meta Universal Approximation Theory studies neural network weights through the behavior they produce. Consider a spoken word and the same word in writing.
- `07:01.042` · `5.20` When probes measure the same quantities, models of different lineages, architectures, and modalities can be encoded in the same behavioral weight space.

## 6. From theory to training

### 16. Six bits, three ways to ask · 07:11.833–07:52.958

- `07:11.833` · `6.15` When can we ask each question? Imagine a subject model that chooses one bit after every possible prefix. The goal is to recover its next six bits.
- `07:23.583` · `6.16` Follow the answers and six questions suffice. Submit every question in advance, and the worst case requires all sixty-three prefixes.
- `07:32.792` · `6.17` Ask for the next bit and probe both possible branches for the bit after that. Each round gives us two bits. Three rounds take nine questions.
- `07:42.333` · `6.18` Each answer at a prefix counts as one reading. A single pass can score many supplied prefixes together. Following a new answer can require another pass.

### 17. One block at a time · 07:52.958–08:11.750

- `07:52.958` · `6.19` Does the whole model have to fit in memory? With a fixed panel, load one block, move every probe through it, then release the block.
- `08:01.625` · `6.20` Look back at the mixture in the proof. When its terms are separately accessible, multiply each output by its share, add it to a running sum, and release it.

### 18. Gradients by replay · 08:11.750–08:32.000

- `08:11.750` · `6.21` Even during training, the generated weights can be discarded. Save the block inputs, then regenerate each block on the way back. Deterministic replay gives the same gradient.
- `08:22.917` · `6.22` The training state, saved activations and largest local computation still need room. Saving fewer activations trades memory for more computation.

### 19. Before training · 08:32.000–09:00.375

- `08:32.000` · `12.01` Think back to the two questions we asked a subject model. Before you add another probe, find two tasks that look the same through the probes you have.
- `08:40.917` · `12.02` Can one answer serve both? Can the output model express it? Can the hypernetwork choose the weights continuously across the family?
- `08:50.125` · `12.04` On the circle we had every answer. What did we need? One more row, so we could give the output model the line itself.
