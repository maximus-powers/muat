# From Observations to Weights

*A Meta Universal Approximation Theorem* · MUAT Paper 1 · 09:01.833

## 1. From behavior to weights

### 01. A working copy · 00:00.000–00:40.292

- `00:00.000` · `1.01` How many questions would you have to ask a neural network before you could build a working copy?
- `00:06.000` · `1.02` What if editing it took even fewer questions?
- `00:08.875` · `1.03` Imagine a subject model whose weights are hidden. You can try any input you like and see how the model responds.
- `00:15.208` · `1.04` A hypernetwork combines those answers with your request, then writes the weights of an output model.
- `00:21.000` · `1.05` Now take the subject model away. How well does the output model work on inputs you never tried?
- `00:27.167` · `1.06` Can we generate the weights of one neural network from the behavior of another? We propose a Meta Universal Approximation Theorem. It gives us a way to decide when that’s possible and when it’s impossible.

### 02. A function becomes a network · 00:40.292–01:13.250

- `00:40.292` · `1.07` Figure 1 brings two questions together. How do we turn a function into weights? And how do we know which function to build?
- `00:47.917` · `1.08` Start with the arrow on the left. Pick an input, follow the rule, and you get one point on this curve.
- `00:55.292` · `1.09` Keep the input and output in place. Put a neural network between them. With enough rectified linear units, we can follow any continuous curve on this interval as closely as we like.
- `01:07.875` · `1.10` That gives us weights for a function we already know. What if all we have are observations?

### 03. What a probe reveals · 01:13.250–01:54.792

- `01:13.250` · `1.11` In category theory, we can study an object through the arrows that point into it. Think of each arrow as a probe.
- `01:20.375` · `1.12` Start at the object, and follow the dashed arrow. Suppose we’ve chosen a value there. What does each probe see?
- `01:27.583` · `1.13` Follow the other route. Each probe gets a view of that value. If we reach the same probe in two steps, the answers have to agree.
- `01:36.083` · `1.14` Could two different values give all the same answers? One of the probes is the identity. It shows us the original value.
- `01:44.125` · `1.15` That’s the Yoneda lemma. Every consistent assignment comes from exactly one value. Now look at the empty corner. What would it take to close that loop with a neural network?

### 04. The missing corner · 01:54.792–02:19.125

- `01:54.792` · `1.16` Put the subject model where the object was. The dashed arrow tells us what we want the output model to do.
- `02:01.042` · `1.17` Take the long way around. Ask two questions. Give the answers and our request to a hypernetwork. Run the output model with the weights it writes.
- `02:10.167` · `1.18` Upstairs, the routes agree exactly. Down here, we only asked two questions. How close can the answers be, even on inputs we never tried?

## 2. What must the probes reveal?

### 05. Two probes to copy · 02:19.125–02:40.833

- `02:19.125` · `1.19` Here’s a family of subject models. Each graph has two straight segments that meet at the origin. The slopes can vary independently.
- `02:27.125` · `1.20` To copy the model, probe it at minus one and at one. Each answer pins down one side of the graph.
- `02:33.958` · `1.21` Take away the probe on the right. All of these models look identical to the hypernetwork. Which one should it copy?

### 06. One probe to edit · 02:40.833–02:52.375

- `02:40.833` · `1.22` Now change the request. Keep the left side, and make the right side flat.
- `02:46.583` · `1.23` One probe is enough. Every model that agrees on the left now calls for exactly the same output.

## 3. When a perfect fingerprint fails

### 07. A line has two directions · 02:52.375–03:28.042

- `02:52.375` · `1.27` Now give the hypernetwork every answer the subject model could ever give. Could copying still be impossible?
- `02:59.458` · `1.28` A continuous hypernetwork has to turn small changes in what it observes into small changes in the weights it writes.
- `03:06.000` · `1.30` Here’s the family. Pick a direction on the unit circle. Project an input onto that direction, and square the result.
- `03:13.792` · `1.31` Flip the arrow. The projection changes sign, and the square stays exactly the same.
- `03:19.917` · `1.32` We give the hypernetwork the entire projection matrix. It knows the line, so it can predict the subject model’s answer for every input.

### 08. The half-turn · 03:28.042–04:04.000

- `03:28.042` · `1.33` All we want back is one weight vector for the output model. Watch what happens as the arrow makes half a turn.
- `03:34.625` · `1.34` The matrix comes back to where it started. The hypernetwork sees exactly the same input, so it has to return the same vector.
- `03:41.917` · `1.35` Take the dot product of that weight vector with the moving arrow. Whatever value you start with, you finish with its negative.
- `03:49.208` · `1.36` If the weights vary continuously, that dot product has to pass through zero somewhere along the way.
- `03:55.875` · `1.37` Stop right there. Use the arrow itself as the input. The subject model gives one. The output model gives zero.

### 09. One more row · 04:04.000–04:26.833

- `04:04.000` · `1.39` Now let the output model add two squares. The hypernetwork can simply return the two rows of the projection matrix.
- `04:11.458` · `1.40` The squared responses add up to the squared length of the projection. That’s exactly the answer we wanted, all the way around.
- `04:20.333` · `1.41` We kept every measurement the same. We gave the output model one more row, and the obstruction disappeared.

## 4. A test for universal weight generation

### 10. Three behaviors, one triangle · 04:26.833–04:59.417

- `04:26.833` · `3.02` Take three functions. Give the hypernetwork three percentages that add up to a hundred. Each number says how much of one function to use.
- `04:35.792` · `3.03` At a corner we want just one function. Halfway along an edge we want the average of two. Inside the triangle we want a blend of all three.
- `04:44.042` · `3.04` Take one input. Mix the three answers. Now find one set of weights that gives the right blend on every input.
- `04:51.583` · `3.05` A single output architecture has to cover the whole triangle. Slide the proportions around. Its weights have to move continuously.

### 11. The finite-mixture test · 04:59.417–05:31.542

- `04:59.417` · `3.06` Here’s our Meta Universal Approximation Theorem. Take a compact family of tasks with continuous readings and targets. Ask when the readings alone set the limit.
- `05:10.375` · `3.07` We reach that limit on every such problem if and only if we can pass every finite mixture test, to any accuracy. We may choose the architecture for each list and tolerance.
- `05:22.250` · `3.15` There’s a simple way to pass. Approximate the functions separately, run those networks in parallel, and scale their output layers by the proportions.

## 5. A fingerprint in motion

### 12. Nine parameters, two readings · 05:31.542–06:01.750

- `05:31.542` · `5.11` Let’s look at the actual weights. This subject model has three rectified linear units. Each has an input weight, a bias and an output weight.
- `05:40.750` · `5.12` At one, the curve reaches eight tenths. At two, it reaches three tenths. Those two answers locate a single point on the square.
- `05:51.708` · `5.13` One linear hypernetwork serves the whole square. Each coordinate scales a fixed direction. Adding the two vectors gives three output weights on this plane.

### 13. Rescale the weights or edit the curve · 06:01.750–06:21.958

- `06:01.750` · `5.14` Watch the hidden units. Multiply the incoming weight and bias by a positive number, and divide the outgoing weight by that number. The weights change. The curve stays still.
- `06:11.958` · `5.15` Move the second coordinate to nine tenths. Watch the output curve rise on the right. Every answer from zero to one stays exactly where it was.

### 14. The missing direction · 06:21.958–06:52.375

- `06:21.958` · `5.16` Undo the edit. Now change the subject just beyond the second probe. Both readings stay the same. At three, the copy misses by seven tenths.
- `06:31.500` · `5.17` Add a third probe there, and give the hypernetwork a third direction. The weights lift off the plane. The curves agree everywhere again.
- `06:40.417` · `5.18` Why did two numbers ever suffice? The decoder already contained the two directions shared by the whole family. Here they were chosen by hand. Learning them is a separate question.

### 15. A shared behavioral space · 06:52.375–07:13.292

- `06:52.375` · `5.19` Meta Universal Approximation Theory studies neural network weights through the behavior they produce. Consider a spoken word and the same word in writing.
- `07:02.500` · `5.20` When probes measure the same quantities, models of different lineages, architectures, and modalities can be encoded in the same behavioral weight space.

## 6. From theory to training

### 16. Six bits, three ways to ask · 07:13.292–07:54.417

- `07:13.292` · `6.15` When can we ask each question? Imagine a subject model that chooses one bit after every possible prefix. The goal is to recover its next six bits.
- `07:25.042` · `6.16` Follow the answers and six questions suffice. Submit every question in advance, and the worst case requires all sixty-three prefixes.
- `07:34.250` · `6.17` Ask for the next bit and probe both possible branches for the bit after that. Each round gives us two bits. Three rounds take nine questions.
- `07:43.792` · `6.18` Each answer at a prefix counts as one reading. A single pass can score many supplied prefixes together. Following a new answer can require another pass.

### 17. One block at a time · 07:54.417–08:13.208

- `07:54.417` · `6.19` Does the whole model have to fit in memory? With a fixed panel, load one block, move every probe through it, then release the block.
- `08:03.083` · `6.20` Look back at the mixture in the proof. When its terms are separately accessible, multiply each output by its share, add it to a running sum, and release it.

### 18. Gradients by replay · 08:13.208–08:33.458

- `08:13.208` · `6.21` Even during training, the generated weights can be discarded. Save the block inputs, then regenerate each block on the way back. Deterministic replay gives the same gradient.
- `08:24.375` · `6.22` The training state, saved activations and largest local computation still need room. Saving fewer activations trades memory for more computation.

### 19. Before training · 08:33.458–09:01.833

- `08:33.458` · `12.01` Think back to the two questions we asked a subject model. Before you add another probe, find two tasks that look the same through the probes you have.
- `08:42.375` · `12.02` Can one answer serve both? Can the output model express it? Can the hypernetwork choose the weights continuously across the family?
- `08:51.583` · `12.04` On the circle we had every answer. What did we need? One more row, so we could give the output model the line itself.
