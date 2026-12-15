# From Observations to Weights

*A Meta Universal Approximation Theorem* · MUAT Paper 1

> The source retains the 14 December 2026 timecodes and uses placeholders for new lines in Sections 5 and 6. Each recorded build replaces them with measured times.

## 1. When can one network generate another?

- `00:00.000` How many questions would you have to ask a neural network before you could build a working copy?
- `00:06.000` What if editing it took even fewer questions?
- `00:08.875` Imagine I give you a subject model. You can try any input you like, but you can’t see its weights.
- `00:15.417` A hypernetwork combines those answers with your request, then writes the weights of an output model.
- `00:21.208` Then I take the subject model away. How well does the output model work on inputs you never tried?
- `00:28.125` I propose a Meta Universal Approximation Theorem. I want to know when the behavior of one neural network gives me enough information to generate the weights of another, even if their architectures differ.
- `00:42.125` Figure 1 brings two questions together. How do we turn a function into weights? And how do we know which function to build?
- `00:49.750` Start with the arrow on the left. Pick an input, follow the rule, and you get one point on this curve.
- `00:57.125` Keep the input and output in place. Put a neural network between them. With enough rectified linear units, we can follow any continuous curve on this interval as closely as we like.
- `01:09.708` That gives us weights for a function we already know. What if all we have are observations?
- `01:15.083` In category theory, we can study an object through the arrows that point into it. Think of each arrow as a probe.
- `01:22.208` Start at the object, and follow the dashed arrow. Suppose we’ve chosen a value there. What does each probe see?
- `01:29.417` Follow the other route. Each probe gets a view of that value. If we reach the same probe in two steps, the answers have to agree.
- `01:37.917` Could two different values give all the same answers? One of the probes is the identity. It shows us the original value.
- `01:45.958` That’s the Yoneda lemma. Every consistent assignment comes from exactly one value. Now look at the empty corner. What would it take to close that loop with a neural network?
- `01:56.625` Put the subject model where the object was. The dashed arrow tells us what we want the output model to do.
- `02:02.875` Take the long way around. Ask two questions. Give the answers and our request to a hypernetwork. Run the output model with the weights it writes.
- `02:12.000` Upstairs, the routes agree exactly. Down here, we only asked two questions. How close can the answers be, even on inputs we never tried?
- `02:20.958` Here’s a family of subject models. Each graph has two straight segments that meet at the origin. The slopes can vary independently.
- `02:28.958` To copy the model, probe it at minus one and at one. Each answer pins down one side of the graph.
- `02:35.792` Take away the probe on the right. All of these models look identical to the hypernetwork. Which one should it copy?
- `02:42.667` Now change the request. Keep the left side, and make the right side flat.
- `02:48.417` One probe is enough. Every model that agrees on the left now calls for exactly the same output.
- `02:54.208` That gives us a test we can run before training. For the same request, two models that agree on our probes must get the same weights.
- `03:01.917` To keep the error below epsilon on both, their requested outputs must differ by less than twice epsilon, everywhere.
- `03:09.250` For continuous readings and targets on a compact family, I can also prove when this test is sufficient. I’ll use a rich bank of features and a generated final layer.
- `03:21.625` Now give the hypernetwork every answer the subject model could ever give. Could copying still be impossible?
- `03:28.708` A continuous hypernetwork has to turn small changes in what it observes into small changes in the weights it writes.
- `03:35.250` To see why that matters, we only need a line and an arrow.
- `03:39.333` Here’s the family. Pick a direction on the unit circle. Project an input onto that direction, and square the result.
- `03:47.125` Flip the arrow. The projection changes sign, and the square stays exactly the same.
- `03:53.250` I give the hypernetwork the entire projection matrix. It knows the line, so it can predict the subject model’s answer for every input.
- `04:01.375` All we want back is one weight vector for the output model. Watch what happens as the arrow makes half a turn.
- `04:07.958` The matrix comes back to where it started. The hypernetwork sees exactly the same input, so it has to return the same vector.
- `04:15.250` Take the dot product of that weight vector with the moving arrow. Whatever value you start with, you finish with its negative.
- `04:22.542` If the weights vary continuously, that dot product has to pass through zero somewhere along the way.
- `04:29.208` Stop right there. Use the arrow itself as the input. The subject model gives one. The output model gives zero.
- `04:37.333` That’s as bad, in the worst case, as giving up and returning zero every time.
- `04:43.250` Now let the output model add two squares. The hypernetwork can simply return the two rows of the projection matrix.
- `04:50.708` The squared responses add up to the squared length of the projection. That’s exactly the answer we wanted, all the way around.
- `04:59.583` I kept every measurement the same. I gave the output model one more row, and the obstruction disappeared.

## 2. Three errors for one task

- `05:06.083` One line. Two ways to point along it. We could copy any one model perfectly. What failed when we asked for all of them?
- `05:14.917` Look again at the bottom row of the grid. On the left, we choose weights to approximate a single function.
- `05:21.875` On the right, we want one hypernetwork to choose weights for a whole family. Where could the two routes around that square come apart?
- `05:30.708` I’ll keep the task fixed, add one constraint at a time, and track the smallest possible worst-case error.
- `05:37.875` First, let a predictor answer freely. If two subject models look identical through our probes, how far apart can their target answers be?
- `05:46.708` Next, ask what the output model can express. At each reading, we have to find one set of weights that works for every subject model giving that reading.
- `05:56.125` Finally, ask for a continuous choice of weights across readings. Every hypernetwork built from continuous operations faces that constraint, however large we make it.
- `06:06.167` Watch which number changes. One square can copy any line, yet the continuous choice costs a full unit of error. A second square brings just that last number down to zero.

## 3. The finite mixture criterion

- `06:19.083` When two answers both work, any blend of their predictions works too. Can a hypernetwork give us weights for the blend?
- `06:26.917` Take three functions. Give the hypernetwork three percentages that add up to a hundred. Each number says how much of one function to use.
- `06:35.875` At a corner we want just one function. Halfway along an edge we want the average of two. Inside the triangle we want a blend of all three.
- `06:44.125` Take one input. Mix the three answers. Now find one set of weights that gives the right blend on every input.
- `06:51.667` A single output architecture has to cover the whole triangle. Slide the proportions around. Its weights have to move continuously.
- `06:59.500` Here’s the Meta Universal Approximation Theorem I propose. For continuous readings and targets on a compact task space, when can I reach the limit set by the readings?
- `07:10.458` I prove that this is possible on every such problem exactly when the output family passes every finite mixture test to any accuracy. I can choose one architecture per list and tolerance.
- `07:22.333` And the converse holds. Mixing is itself a problem with perfect information. The proportions tell us exactly which function we want.
- `07:30.625` Why should passing these tests be enough? Cover each reading with an answer that works there, leaving a little room for error.
- `07:38.125` Assume the readings and the targets vary continuously. If an answer works here with room to spare, it still works nearby.
- `07:45.208` By compactness, finitely many answers cover all the readings. In the overlap, fade one out as the next fades in. Every answer in the blend still works.
- `07:55.875` Watch those proportions. With three answers, they tell us where we are in the triangle. We already know how to generate weights for every point in it.
- `08:05.583` And if the test fails by a little? Fix the list. Compare against a predictor that can freely mix those same functions.
- `08:13.333` Take the largest possible extra error across all tasks. It equals the best uniform error on the mixture test for this list. The triangle itself shows the bound is sharp.
- `08:24.500` There’s a simple way to pass. Approximate the functions separately, run those networks in parallel, and scale their output layers by the proportions.
- `08:33.792` Can we get away with testing just pairs? Consider a model whose weight is a complex number, and whose output is its square.
- `08:41.792` Along any one segment we can choose a square root continuously. Now take three equally spaced points on the unit circle and trace a circle inside their triangle.
- `08:51.833` One trip around the circle takes a square root only halfway around. On this triangle, even the best continuous rule misses by exactly a half.

## 4. When two tasks settle the question

- `09:01.958` How far apart do the readings have to be? Draw a line from zero to one. These are the answers two tasks require.
- `09:09.750` I’ll allow a tenth of error on each. That still leaves a gap of eight tenths between the closest acceptable predictions.
- `09:16.500` Say our probe readings are only one hundredth apart. To cross that gap, the prediction needs a slope of at least eighty.
- `09:24.917` Here we’re measuring sensitivity of the final behavior to the readings. A bound on the weights alone answers a different question.
- `09:32.458` Now allow each reading to move by five thousandths in either direction. The two ranges touch.
- `09:38.292` At that shared reading, even a free predictor must miss by at least a half on one task. We already know this panel can’t meet our goal.
- `09:46.292` Try a second probe with readings that differ by point one one. With the same noise, a tenth of separation survives.
- `09:53.833` We still have to cover eight tenths. This time we have a tenth of space to do it. A slope of eight is enough.
- `10:00.833` Read the picture in three pieces. The error we allow on the left, the change the predictor can make, and the error we allow on the right. Can they span the gap?
- `10:11.417` For bounded measurement boxes and maximum coordinate error, checking every pair is enough to settle the question for a free predictor.
- `10:18.708` One failing pair rules out the guarantee. Passing on your design cases only certifies those cases. We still have to check the output model.

## 5. When continuous weights cost nothing

- `10:28.250` When can I blend the weights themselves? I’ll freeze the features and have the hypernetwork write a linear output layer. Now averaging the weights averages the answers.
- `10:38.042` Suppose two weight settings both work at a reading, with a little room to spare. Every blend of them works there too.
- `10:44.875` For continuous readings and targets, each choice still works nearby. Compactness lets us cover all the readings with a finite list of these neighborhoods.
- `10:53.500` Fade between the choices where they overlap. The weights now move continuously, at arbitrarily little extra error.
- `11:00.292` Try the same move with the two arrows from the opening. Average the answers and the function stays exactly right. Average the arrows and the function vanishes.
- `11:11.083` Now suppose finite linear combinations of the features can approximate any continuous function. Assume our hypernetworks can approximate any continuous map to the coefficients.
- `11:21.417` Under the paper’s compactness assumptions and maximum norm, there’s an exact test for a fixed set of probes.
- `11:28.375` Can two tasks with identical readings have targets at least twice the tolerance apart? If so, no shared answer can get strictly inside the tolerance.
- `11:37.500` If every such pair is closer, a finite bank of features and one hypernetwork suffice. The bank may need to grow as we tighten the tolerance.
- `11:45.708` What if we could choose from infinitely many probes? If they distinguish every pair that needs different answers, a finite selection suffices for each positive tolerance.
- `11:47.000` Let me show you the weights themselves. I’ve built a subject model with three rectified linear units. Each unit has an input weight, a bias and an output weight.
- `11:48.000` I ask for the heights at one and two. I get eight tenths and three tenths. Those two answers place the subject at a point on this square.
- `11:49.000` I use one linear hypernetwork for the whole square. Each coordinate scales a fixed direction. Their sum gives me three output weights on this plane.
- `11:50.000` Watch the subject as I rescale its hidden units. I divide each outgoing weight by the same factor. The weights move, but the curve and the fingerprint stay still.
- `11:51.000` Now I change the second coordinate to nine tenths. The output curve lifts on the right. Every answer from zero to one stays exactly where it was.
- `11:52.000` I’ll undo the edit and change the subject beyond the last probe. Both readings stay the same. The copy now misses by seven tenths at three.
- `11:53.000` I add a third probe there and give the hypernetwork a third direction. The weights leave the plane. The curves agree everywhere again.
- `11:54.000` I built these directions into the decoder. Two readings worked because I knew which shapes were possible. A learned decoder would have to discover that structure.

## 6. How many probes and weights?

- `11:56.625` A hundred measurements go into a sum. One number comes out. Can we get away with measuring just one thing?
- `12:03.542` Take a subject vector in the unit ball. Both the readings and the requested answer are linear functions of that vector. Measure error by Euclidean distance.
- `12:12.500` I can design the output map, but every detail about the subject has to pass through one continuous code.
- `12:18.667` Three numbers settle this problem. First, how big an answer can hide in a direction the probes miss?
- `12:25.042` Second, how far can the target reach outside the space of allowed outputs?
- `12:30.000` Third, order the strengths of the target’s independent directions. After we fill the code, how strong is the next direction?
- `12:37.750` Take the largest of the three numbers. A single linear rule meets all three limits at once. That’s why we take the maximum, even if we allow a nonlinear continuous code.
- `12:49.458` For example, add a hundred coordinates and divide by ten. We can send that answer in one number.
- `12:55.708` If we can measure the sum directly, one probe is enough. What if a probe can read just one coordinate?
- `13:02.542` Miss one coordinate, and the error is a tenth. Miss two, and it’s already larger. We need ninety-nine probes to send a single number at this accuracy.
- `13:12.208` One number could label the three corners of a triangle. Now fill it in. Could one continuous coordinate still identify every mixture?
- `13:21.083` Some vertex must share its code with a point on the opposite edge. One answer has to serve both.
- `13:27.375` The closest such pair is separated by the shortest altitude. Project onto a line halfway across that strip, and you pay exactly half that distance.
- `13:36.708` More generally, start with known proportions and give the code one coordinate fewer than the dimension of the simplex. Find the closest two blends with no ingredients in common. Half their distance is the exact error.
- `13:39.000` I also need to decide when I can ask each question. Imagine a subject model that chooses one bit after every possible prefix. I want its next six bits.
- `13:40.000` If I follow its answers, I ask six questions. If I have to submit the entire panel in advance, I need all sixty-three prefixes in the worst case.
- `13:41.000` I ask for the next bit and probe both possible branches for the bit after that. Each round gives me two bits. Three rounds take nine questions.
- `13:42.000` I’m counting answers at prefixes. A single pass can score many supplied prefixes together. Following a new answer can require another pass.
- `13:43.000` What has to fit in memory? With a fixed panel, I load one block, move all the probes through it, then release the block.
- `13:44.000` The mixture in my proof works the same way. When I can read the terms separately, I multiply each output by its share and add it to a running sum.
- `13:45.000` Even in training, I can save the inputs to each block, then regenerate its weights in reverse order. With deterministic replay I recover the same gradient.
- `13:46.000` I still need room for the training state, saved activations and the largest local computation. I can trade more computation for fewer saved activations.

## 7. The exact cost of mixing squares

- `13:52.125` How many lines do I need to see the problem from the opening? I’ll start with three, sixty degrees apart. Each subject model squares a projection onto its line.
- `14:02.708` Give the hypernetwork the exact proportions. Ask for a mixture of the three answers, using just one squared projection in the output model.
- `14:11.958` Every corner is easy. Point an arrow along its line. Either sign works, because squaring erases the sign.
- `14:18.750` Take two corners alone. Pick their arrows sixty degrees apart. As the mixture changes, average those arrows in the same proportions.
- `14:27.333` The gap between the average of the squares and the square of the average is a variance. On this edge, the worst error is one quarter.
- `14:36.417` Now join the edges. They share a corner, so they have to share the arrow we chose there. Point it to the right, and pick the closer arrow on each of the other two lines.
- `14:47.042` Those last two arrows are now a hundred and twenty degrees apart. Flipping either one just moves the problem to another edge.
- `14:54.333` Here’s the exact rule for any list. Choose signs to make the farthest pair of arrow tips as close as possible.
- `15:01.625` Square the longest distance and divide by four. Averaging the arrows attains that error. Why can’t we beat it? Use the direction of the longest chord as input. A better rule would have to change sign, passing through zero.
- `15:15.625` On our triangle, the readings tell us everything. The observation error is zero.
- `15:20.583` Right at the center, the target is a half in every direction. Any single arrow gives zero on a perpendicular input.
- `15:27.917` That half is enough if we choose weights separately for each mixture. Requiring one continuous choice raises it to three quarters. The extra quarter comes from having to agree at the corners.
- `15:39.583` Add more lines, equally spaced through half a turn. Even with perfect readings, the best error approaches one. We’re back at the opening circle.

## 8. The cost of generating a factor

- `15:49.000` I fixed the half turn in the plane by adding one row. How many rows do I need in higher dimensions? And what if the readings themselves are uncertain?
- `15:58.333` Keep the line perfectly visible. Multiply the answer by a gain between zero and one. We read one half, with an uncertainty of one tenth.
- `16:08.083` Four tenths and six tenths could both give us this reading. Where should we aim? Right in the middle. At five tenths, our worst error is a tenth.
- `16:19.375` Now cap the output model at point six. For a subject model with gain one, we fall short by at least point four.
- `16:27.042` Clipping the estimate at the cap achieves that bound. For each line separately, one weighted square is enough.
- `16:33.333` What if one continuous hypernetwork has to supply the weights? Say the input has n coordinates, and the output model adds r squares, with no bias.
- `16:43.500` At full gain, evaluate all the rows on the moving arrow, before squaring. Reversing the arrow negates every response.
- `16:52.542` The Borsuk–Ulam theorem says that when there are fewer rows than input coordinates, all those responses must vanish together somewhere.
- `17:02.250` Read the three numbers again. A tenth from the observations. Four tenths after the cap. One for a continuous choice. Which part of the system would you change?
- `17:13.000` Give the output model one row per input coordinate. Cap our estimate first. Then multiply every row of the projection matrix by its square root.
- `17:23.125` Now the last error drops to four tenths. To get down to one tenth, we also need to raise the cap to at least point nine.
- `17:30.333` Here’s another way. Ask for the matrix directly, and evaluate the quadratic form. We can even keep the same rank limit.
- `17:38.167` At rank one, the two formats express exactly the same functions. The matrix remembers the line. A single factor has to pick an arrow.
- `17:46.667` The same obstruction applies when generating both factors of a low-rank update for this entire family of projections.
- `17:53.292` A finite list of prompts, or a prompt that tells you which way the arrow points, changes the problem.

## 9. What an average can hide

- `18:00.167` The worst error is one. How easily could we miss it? Take one square in three dimensions, with full gain and perfect observations.
- `18:09.875` Pick a direction uniformly on the sphere. For each direction, test the worst input. Then average those errors over directions.
- `18:18.542` Here’s the hypernetwork I’ll test. I take the first row of the projection matrix and normalize it, with a small floor on the divisor.
- `18:25.958` It’s exact outside a thin band around the equator. As we lower the floor, the band shrinks. The error right on the equator stays at one.
- `18:34.125` Set the floor to point zero one. Only one percent of directions give any error at all.
- `18:39.750` Test a hundred independent directions. There’s about a thirty-seven percent chance that every single test comes back perfect.
- `18:47.000` For this particular rule, how many random directions give us a ninety-five percent chance of seeing any error at all? Two hundred and ninety-nine.
- `18:56.250` Or try one point on the equator. We know exactly where this rule fails, so one test finds the full error.
- `19:02.542` How thin can the bad region get? Limit how fast the generated weights can move as the matrix changes. Call that limit L.
- `19:10.667` Near a zero, the responses need room to grow. On every spherical slice of the right dimension, that leaves a patch of large error.
- `19:19.083` Average over the slices. Below the width threshold, every extra row adds one to the exponent. For fixed dimensions and large sensitivity budgets, that power gives the exact rate.
- `19:32.667` So a low average can coexist with a full unit of worst-case error. It matters which of those two promises you’re making.

## 10. A probe needed for copying can be discarded for editing

- `19:41.417` Back to the lower right corner. Change just the dashed arrow, from copying to editing. Can we ask fewer questions? And does that buy us any accuracy?
- `19:53.292` Here’s a subject model defined on two line segments. The value at each tip tells us one number. Call them u and v.
- `20:00.667` Hide the first tip. We can’t tell whether its value is zero or one. Copying now costs at least half a unit of error.
- `20:08.042` But suppose we’re asked to set that first value to a half, and keep the second response intact. Why measure the number we’re replacing?
- `20:15.333` In this output model, the first weight scales both inputs. To keep the second response fixed, we have to adjust the second weight too.
- `20:23.792` Give each reading an uncertainty of a tenth. Copying costs a tenth, and so does editing. We saved a probe. The uncertainty on the other segment is still there.
- `20:34.375` I’ll use the same two numbers in a different architecture. One input can now see both numbers and their product. What happens to the error if I edit the first number?
- `20:44.750` Give each reading a possible error of one tenth. At the same reported values, both true numbers could be point eight, or both could be one.
- `20:56.167` On the all-ones input with zero offset, the two answers are three point two four and four. Half that gap is point three eight.
- `21:05.417` Center each coefficient in its own range, including the product. For the edit, replace the first number by a half. Only the second reading can now be wrong.
- `21:16.125` A tenth from that reading, plus five hundredths from the product. The error falls to point one five. Both edits save a probe. Only this one lowers the error.

## 11. Relation to earlier work and scope

- `21:26.917` I use two questions to compare this work with earlier results. What does the system observe? What must it produce? Optimal recovery starts from the readings. Approximation theory also asks how to choose parameters continuously.
- `21:41.833` Deep operator networks already turn samples into coefficients. HyperDeepONet reads those coefficients as final-layer weights and extends that idea to deeper layers.
- `21:52.583` Earlier work on matrix approximation gives the linear sizing formula. The sphere argument explains why a continuous nonlinear code can’t do better.
- `22:01.833` Robert Jenkinson Alvarez proved an earlier result about transmitting projections. The threshold for the number of rows without noise follows from his theorem.
- `22:10.750` I fix a family of output architectures. When can it use everything the readings tell us? I reduce that question to generating weights for finite mixtures.
- `22:21.125` These are limits on what’s possible. How much data we need, and whether training finds the weights, are separate questions.

## 12. What a guarantee requires

- `22:29.083` Before I train a hypernetwork, I look for two tasks that my probes can’t tell apart. Then I ask three questions.
- `22:38.000` Can one answer serve both? Can the output model express it? Can the hypernetwork choose the weights continuously across the family?
- `22:47.208` To settle this for every compact task family with continuous readings and targets, one test suffices. Can we generate weights continuously for every blend of every finite list, to any accuracy?
- `23:00.042` On the circle, I had every answer. One extra row let me give the output model the line itself.
