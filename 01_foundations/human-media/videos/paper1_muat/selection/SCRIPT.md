# From Observations to Weights

*A Meta Universal Approximation Theorem* · MUAT Paper 1

## 1. When can one network generate another?

- `00:00.000` How many questions would you have to ask a neural network before you could build a working copy?
- `00:06.000` What if editing it took even fewer questions?
- `00:08.875` Imagine a subject model whose weights are hidden. You can try any input you like and see how the model responds.
- `00:15.208` A hypernetwork combines those answers with your request, then writes the weights of an output model.
- `00:21.000` Now take the subject model away. How well does the output model work on inputs you never tried?
- `00:27.167` Can we generate the weights of one neural network from the behavior of another? We propose a Meta Universal Approximation Theorem. It gives us a way to decide when that’s possible and when it’s impossible.
- `00:40.292` Figure 1 brings two questions together. How do we turn a function into weights? And how do we know which function to build?
- `00:47.917` Start with the arrow on the left. Pick an input, follow the rule, and you get one point on this curve.
- `00:55.292` Keep the input and output in place. Put a neural network between them. With enough rectified linear units, we can follow any continuous curve on this interval as closely as we like.
- `01:07.875` That gives us weights for a function we already know. What if all we have are observations?
- `01:13.250` In category theory, we can study an object through the arrows that point into it. Think of each arrow as a probe.
- `01:20.375` Start at the object, and follow the dashed arrow. Suppose we’ve chosen a value there. What does each probe see?
- `01:27.583` Follow the other route. Each probe gets a view of that value. If we reach the same probe in two steps, the answers have to agree.
- `01:36.083` Could two different values give all the same answers? One of the probes is the identity. It shows us the original value.
- `01:44.125` That’s the Yoneda lemma. Every consistent assignment comes from exactly one value. Now look at the empty corner. What would it take to close that loop with a neural network?
- `01:54.792` Put the subject model where the object was. The dashed arrow tells us what we want the output model to do.
- `02:01.042` Take the long way around. Ask two questions. Give the answers and our request to a hypernetwork. Run the output model with the weights it writes.
- `02:10.167` Upstairs, the routes agree exactly. Down here, we only asked two questions. How close can the answers be, even on inputs we never tried?
- `02:19.125` Here’s a family of subject models. Each graph has two straight segments that meet at the origin. The slopes can vary independently.
- `02:27.125` To copy the model, probe it at minus one and at one. Each answer pins down one side of the graph.
- `02:33.958` Take away the probe on the right. All of these models look identical to the hypernetwork. Which one should it copy?
- `02:40.833` Now change the request. Keep the left side, and make the right side flat.
- `02:46.583` One probe is enough. Every model that agrees on the left now calls for exactly the same output.
- `02:52.375` That gives us a test we can run before training. For the same request, two models that agree on our probes must get the same weights.
- `03:00.083` To keep the error below epsilon on both, their requested outputs must differ by less than twice epsilon, everywhere.
- `03:07.417` For a compact task family with continuous readings and targets, this test can also tell us when we’ll succeed. We’ll prove that for a sufficiently rich bank of features and a generated final layer.
- `03:19.792` Now give the hypernetwork every answer the subject model could ever give. Could copying still be impossible?
- `03:26.875` A continuous hypernetwork has to turn small changes in what it observes into small changes in the weights it writes.
- `03:33.417` To see why that matters, we only need a line and an arrow.
- `03:37.500` Here’s the family. Pick a direction on the unit circle. Project an input onto that direction, and square the result.
- `03:45.292` Flip the arrow. The projection changes sign, and the square stays exactly the same.
- `03:51.417` We give the hypernetwork the entire projection matrix. It knows the line, so it can predict the subject model’s answer for every input.
- `03:59.542` All we want back is one weight vector for the output model. Watch what happens as the arrow makes half a turn.
- `04:06.125` The matrix comes back to where it started. The hypernetwork sees exactly the same input, so it has to return the same vector.
- `04:13.417` Take the dot product of that weight vector with the moving arrow. Whatever value you start with, you finish with its negative.
- `04:20.708` If the weights vary continuously, that dot product has to pass through zero somewhere along the way.
- `04:27.375` Stop right there. Use the arrow itself as the input. The subject model gives one. The output model gives zero.
- `04:35.500` That’s as bad, in the worst case, as giving up and returning zero every time.
- `04:41.417` Now let the output model add two squares. The hypernetwork can simply return the two rows of the projection matrix.
- `04:48.875` The squared responses add up to the squared length of the projection. That’s exactly the answer we wanted, all the way around.
- `04:57.750` We kept every measurement the same. We gave the output model one more row, and the obstruction disappeared.

## 2. Three errors for one task

- `05:04.250` One line. Two ways to point along it. We could copy any one model perfectly. What failed when we asked for all of them?
- `05:13.083` Look again at the bottom row of the grid. On the left, we choose weights to approximate a single function.
- `05:20.042` On the right, we want one hypernetwork to choose weights for a whole family. Where could the two routes around that square come apart?
- `05:28.875` Keep the task fixed. We’ll give the predictor one more constraint at a time, and track the best worst-case error.
- `05:36.042` First, let a predictor answer freely. If two subject models look identical through our probes, how far apart can their target answers be?
- `05:44.875` Next, ask what the output model can express. At each reading, we have to find one set of weights that works for every subject model giving that reading.
- `05:54.292` Finally, ask for a continuous choice of weights across readings. Every hypernetwork built from continuous operations faces that constraint, however large we make it.
- `06:04.333` Watch which number changes. One square can copy any line, yet the continuous choice costs a full unit of error. A second square brings just that last number down to zero.

## 3. The finite mixture criterion

- `06:17.250` When two answers both work, any blend of their predictions works too. Can a hypernetwork give us weights for the blend?
- `06:25.083` Take three functions. Give the hypernetwork three percentages that add up to a hundred. Each number says how much of one function to use.
- `06:34.042` At a corner we want just one function. Halfway along an edge we want the average of two. Inside the triangle we want a blend of all three.
- `06:42.292` Take one input. Mix the three answers. Now find one set of weights that gives the right blend on every input.
- `06:49.833` A single output architecture has to cover the whole triangle. Slide the proportions around. Its weights have to move continuously.
- `06:57.667` Here’s our Meta Universal Approximation Theorem. Take a compact family of tasks with continuous readings and targets. Ask when the readings alone set the limit.
- `07:08.625` We reach that limit on every such problem if and only if we can pass every finite mixture test, to any accuracy. We may choose the architecture for each list and tolerance.
- `07:20.500` And the converse holds. Mixing is itself a problem with perfect information. The proportions tell us exactly which function we want.
- `07:28.792` Why should passing these tests be enough? Cover each reading with an answer that works there, leaving a little room for error.
- `07:36.292` Assume the readings and the targets vary continuously. If an answer works here with room to spare, it still works nearby.
- `07:43.375` By compactness, finitely many answers cover all the readings. In the overlap, fade one out as the next fades in. Every answer in the blend still works.
- `07:54.042` Watch those proportions. With three answers, they tell us where we are in the triangle. We already know how to generate weights for every point in it.
- `08:03.750` And if the test fails by a little? Fix the list. Compare against a predictor that can freely mix those same functions.
- `08:11.500` Take the largest possible extra error across all tasks. It equals the best uniform error on the mixture test for this list. The triangle itself shows the bound is sharp.
- `08:22.667` There’s a simple way to pass. Approximate the functions separately, run those networks in parallel, and scale their output layers by the proportions.
- `08:31.958` Can we get away with testing just pairs? Consider a model whose weight is a complex number, and whose output is its square.
- `08:39.958` Along any one segment we can choose a square root continuously. Now take three equally spaced points on the unit circle and trace a circle inside their triangle.
- `08:50.000` One trip around the circle takes a square root only halfway around. On this triangle, even the best continuous rule misses by exactly a half.

## 4. When two tasks settle the question

- `09:00.125` How far apart do the readings have to be? Draw a line from zero to one. These are the answers two tasks require.
- `09:07.917` We’ll accept a tenth of error on each. That still leaves a gap of eight tenths between the closest acceptable predictions.
- `09:14.667` Say our probe readings are only one hundredth apart. To cross that gap, the prediction needs a slope of at least eighty.
- `09:23.083` Here we’re measuring sensitivity of the final behavior to the readings. A bound on the weights alone answers a different question.
- `09:30.625` Now allow each reading to move by five thousandths in either direction. The two ranges touch.
- `09:36.458` At that shared reading, even a free predictor must miss by at least a half on one task. We already know this panel can’t meet our goal.
- `09:44.458` Try a second probe with readings that differ by point one one. With the same noise, a tenth of separation survives.
- `09:52.000` We still have to cover eight tenths. This time we have a tenth of space to do it. A slope of eight is enough.
- `09:59.000` Read the picture in three pieces. The error we allow on the left, the change the predictor can make, and the error we allow on the right. Can they span the gap?
- `10:09.583` For bounded measurement boxes and maximum coordinate error, checking every pair is enough to settle the question for a free predictor.
- `10:16.875` One failing pair rules out the guarantee. Passing on your design cases only certifies those cases. We still have to check the output model.

## 5. When continuous weights cost nothing

- `10:26.417` When can we blend the weights themselves? Freeze the features and let the hypernetwork write a linear output layer. Now averaging the weights averages the answers.
- `10:36.208` Suppose two weight settings both work at a reading, with a little room to spare. Every blend of them works there too.
- `10:43.042` For continuous readings and targets, each choice still works nearby. Compactness lets us cover all the readings with a finite list of these neighborhoods.
- `10:51.667` Fade between the choices where they overlap. The weights now move continuously, at arbitrarily little extra error.
- `10:58.458` Try the same move with the two arrows from the opening. Average the answers and the function stays exactly right. Average the arrows and the function vanishes.
- `11:09.250` Now suppose finite linear combinations of the features can approximate any continuous function. Assume our hypernetworks can approximate any continuous map to the coefficients.
- `11:19.583` Under the paper’s compactness assumptions and maximum norm, there’s an exact test for a fixed set of probes.
- `11:26.542` Can two tasks with identical readings have targets at least twice the tolerance apart? If so, no shared answer can get strictly inside the tolerance.
- `11:35.667` If every such pair is closer, a finite bank of features and one hypernetwork suffice. The bank may need to grow as we tighten the tolerance.
- `11:43.875` What if we could choose from infinitely many probes? If they distinguish every pair that needs different answers, a finite selection suffices for each positive tolerance.
- `11:54.792` Let’s look at the actual weights. This subject model has three rectified linear units. Each has an input weight, a bias and an output weight.
- `12:04.000` At one, the curve reaches eight tenths. At two, it reaches three tenths. Those two answers locate a single point on the square.
- `12:14.958` One linear hypernetwork serves the whole square. Each coordinate scales a fixed direction. Adding the two vectors gives three output weights on this plane.
- `12:25.000` Watch the hidden units. Multiply the incoming weight and bias by a positive number, and divide the outgoing weight by that number. The weights change. The curve stays still.
- `12:35.208` Move the second coordinate to nine tenths. Watch the output curve rise on the right. Every answer from zero to one stays exactly where it was.
- `12:45.208` Undo the edit. Now change the subject just beyond the second probe. Both readings stay the same. At three, the copy misses by seven tenths.
- `12:54.750` Add a third probe there, and give the hypernetwork a third direction. The weights lift off the plane. The curves agree everywhere again.
- `13:03.667` Why did two numbers ever suffice? The decoder already contained the two directions shared by the whole family. Here they were chosen by hand. Learning them is a separate question.
- `13:15.625` Meta Universal Approximation Theory studies neural network weights through the behavior they produce. Consider a spoken word and the same word in writing.
- `13:25.750` When probes measure the same quantities, models of different lineages, architectures, and modalities can be encoded in the same behavioral weight space.

## 6. How many probes and weights?

- `13:36.542` A hundred measurements go into a sum. One number comes out. Can we get away with measuring just one thing?
- `13:43.458` Take a subject vector in the unit ball. Both the readings and the requested answer are linear functions of that vector. Measure error by Euclidean distance.
- `13:52.417` We can design the output map, but all the information about the subject has to pass through one continuous code.
- `13:58.583` Three numbers settle this problem. First, how big an answer can hide in a direction the probes miss?
- `14:04.958` Second, how far can the target reach outside the space of allowed outputs?
- `14:09.917` Third, order the strengths of the target’s independent directions. After we fill the code, how strong is the next direction?
- `14:17.667` Take the largest of the three numbers. A single linear rule meets all three limits at once. That’s why we take the maximum, even if we allow a nonlinear continuous code.
- `14:29.375` For example, add a hundred coordinates and divide by ten. We can send that answer in one number.
- `14:35.625` If we can measure the sum directly, one probe is enough. What if a probe can read just one coordinate?
- `14:42.458` Miss one coordinate, and the error is a tenth. Miss two, and it’s already larger. We need ninety-nine probes to send a single number at this accuracy.
- `14:52.125` One number could label the three corners of a triangle. Now fill it in. Could one continuous coordinate still identify every mixture?
- `15:01.000` Some vertex must share its code with a point on the opposite edge. One answer has to serve both.
- `15:07.292` The closest such pair is separated by the shortest altitude. Project onto a line halfway across that strip, and you pay exactly half that distance.
- `15:16.625` More generally, start with known proportions and give the code one coordinate fewer than the dimension of the simplex. Find the closest two blends with no ingredients in common. Half their distance is the exact error.
- `15:32.042` When can we ask each question? Imagine a subject model that chooses one bit after every possible prefix. The goal is to recover its next six bits.
- `15:43.792` Follow the answers and six questions suffice. Submit every question in advance, and the worst case requires all sixty-three prefixes.
- `15:53.000` Ask for the next bit and probe both possible branches for the bit after that. Each round gives us two bits. Three rounds take nine questions.
- `16:02.542` Each answer at a prefix counts as one reading. A single pass can score many supplied prefixes together. Following a new answer can require another pass.
- `16:13.167` Does the whole model have to fit in memory? With a fixed panel, load one block, move every probe through it, then release the block.
- `16:21.833` Look back at the mixture in the proof. When its terms are separately accessible, multiply each output by its share, add it to a running sum, and release it.
- `16:31.958` Even during training, the generated weights can be discarded. Save the block inputs, then regenerate each block on the way back. Deterministic replay gives the same gradient.
- `16:43.125` The training state, saved activations and largest local computation still need room. Saving fewer activations trades memory for more computation.

## 7. The exact cost of mixing squares

- `16:52.208` How many lines does it take to see the problem from the opening? Start with just three, sixty degrees apart. Each subject model squares a projection onto its line.
- `17:02.792` Give the hypernetwork the exact proportions. Ask for a mixture of the three answers, using just one squared projection in the output model.
- `17:12.042` Every corner is easy. Point an arrow along its line. Either sign works, because squaring erases the sign.
- `17:18.833` Take two corners alone. Pick their arrows sixty degrees apart. As the mixture changes, average those arrows in the same proportions.
- `17:27.417` The gap between the average of the squares and the square of the average is a variance. On this edge, the worst error is one quarter.
- `17:36.500` Now join the edges. They share a corner, so they have to share the arrow we chose there. Point it to the right, and pick the closer arrow on each of the other two lines.
- `17:47.125` Those last two arrows are now a hundred and twenty degrees apart. Flipping either one just moves the problem to another edge.
- `17:54.417` Here’s the exact rule for any list. Choose signs to make the farthest pair of arrow tips as close as possible.
- `18:01.708` Square the longest distance and divide by four. Averaging the arrows attains that error. Why can’t we beat it? Use the direction of the longest chord as input. A better rule would have to change sign, passing through zero.
- `18:15.708` On our triangle, the readings tell us everything. The observation error is zero.
- `18:20.667` Right at the center, the target is a half in every direction. Any single arrow gives zero on a perpendicular input.
- `18:28.000` That half is enough if we choose weights separately for each mixture. Requiring one continuous choice raises it to three quarters. The extra quarter comes from having to agree at the corners.
- `18:39.667` Add more lines, equally spaced through half a turn. Even with perfect readings, the best error approaches one. We’re back at the opening circle.

## 8. The cost of generating a factor

- `18:49.083` We know how to fix the half turn in the plane. How many rows will we need in higher dimensions? And what if the readings themselves are uncertain?
- `18:58.417` Keep the line perfectly visible. Multiply the answer by a gain between zero and one. We read one half, with an uncertainty of one tenth.
- `19:08.167` Four tenths and six tenths could both give us this reading. Where should we aim? Right in the middle. At five tenths, our worst error is a tenth.
- `19:19.458` Now cap the output model at point six. For a subject model with gain one, we fall short by at least point four.
- `19:27.125` Clipping the estimate at the cap achieves that bound. For each line separately, one weighted square is enough.
- `19:33.417` What if one continuous hypernetwork has to supply the weights? Say the input has n coordinates, and the output model adds r squares, with no bias.
- `19:43.583` At full gain, evaluate all the rows on the moving arrow, before squaring. Reversing the arrow negates every response.
- `19:52.625` The Borsuk–Ulam theorem says that when there are fewer rows than input coordinates, all those responses must vanish together somewhere.
- `20:02.333` Read the three numbers again. A tenth from the observations. Four tenths after the cap. One for a continuous choice. Which part of the system would you change?
- `20:13.083` Give the output model one row per input coordinate. Cap our estimate first. Then multiply every row of the projection matrix by its square root.
- `20:23.208` Now the last error drops to four tenths. To get down to one tenth, we also need to raise the cap to at least point nine.
- `20:30.417` Here’s another way. Ask for the matrix directly, and evaluate the quadratic form. We can even keep the same rank limit.
- `20:38.250` At rank one, the two formats express exactly the same functions. The matrix remembers the line. A single factor has to pick an arrow.
- `20:46.750` The same obstruction applies when generating both factors of a low-rank update for this entire family of projections.
- `20:53.375` A finite list of prompts, or a prompt that tells you which way the arrow points, changes the problem.

## 9. What an average can hide

- `21:00.250` The worst error is one. How easily could we miss it? Take one square in three dimensions, with full gain and perfect observations.
- `21:09.958` Pick a direction uniformly on the sphere. For each direction, test the worst input. Then average those errors over directions.
- `21:18.625` Here’s a continuous hypernetwork. Take the first row of the projection matrix and normalize it, with a small floor on the divisor.
- `21:26.042` It’s exact outside a thin band around the equator. As we lower the floor, the band shrinks. The error right on the equator stays at one.
- `21:34.208` Set the floor to point zero one. Only one percent of directions give any error at all.
- `21:39.833` Test a hundred independent directions. There’s about a thirty-seven percent chance that every single test comes back perfect.
- `21:47.083` For this particular rule, how many random directions give us a ninety-five percent chance of seeing any error at all? Two hundred and ninety-nine.
- `21:56.333` Or try one point on the equator. We know exactly where this rule fails, so one test finds the full error.
- `22:02.625` How thin can the bad region get? Limit how fast the generated weights can move as the matrix changes. Call that limit L.
- `22:10.750` Near a zero, the responses need room to grow. On every spherical slice of the right dimension, that leaves a patch of large error.
- `22:19.167` Average over the slices. Below the width threshold, every extra row adds one to the exponent. For fixed dimensions and large sensitivity budgets, that power gives the exact rate.
- `22:32.750` So a low average can coexist with a full unit of worst-case error. It matters which of those two promises you’re making.

## 10. A probe needed for copying can be discarded for editing

- `22:41.500` Back to the lower right corner. Change just the dashed arrow, from copying to editing. Can we ask fewer questions? And does that buy us any accuracy?
- `22:53.375` Here’s a subject model defined on two line segments. The value at each tip tells us one number. Call them u and v.
- `23:00.750` Hide the first tip. We can’t tell whether its value is zero or one. Copying now costs at least half a unit of error.
- `23:08.125` But suppose we’re asked to set that first value to a half, and keep the second response intact. Why measure the number we’re replacing?
- `23:15.417` In this output model, the first weight scales both inputs. To keep the second response fixed, we have to adjust the second weight too.
- `23:23.875` Give each reading an uncertainty of a tenth. Copying costs a tenth, and so does editing. We saved a probe. The uncertainty on the other segment is still there.
- `23:34.458` Now let one input see both numbers and their product. Their errors can add up. This time, could an edit save us a probe and improve accuracy?
- `23:44.833` Give each reading a possible error of one tenth. At the same reported values, both true numbers could be point eight, or both could be one.
- `23:56.250` On the all-ones input with zero offset, the two answers are three point two four and four. Half that gap is point three eight.
- `24:05.500` Center each coefficient in its own range, including the product. For the edit, replace the first number by a half. Only the second reading can now be wrong.
- `24:16.208` A tenth from that reading, plus five hundredths from the product. The error falls to point one five. Both edits save a probe. Only this one lowers the error.

## 11. Relation to earlier work and scope

- `24:27.000` Two questions locate the paper in earlier work. What does the system observe? What must it produce? Optimal recovery starts from the readings. Approximation theory also asks how to choose parameters continuously.
- `24:41.917` Deep operator networks already turn samples into coefficients. HyperDeepONet reads those coefficients as final-layer weights and extends that idea to deeper layers.
- `24:52.667` Earlier work on matrix approximation gives the linear sizing formula. The sphere argument explains why a continuous nonlinear code can’t do better.
- `25:01.917` Robert Jenkinson Alvarez proved an earlier result about transmitting projections. The threshold for the number of rows without noise follows from his theorem.
- `25:10.833` We fix a family of output architectures. When can it use everything the readings tell us? Our theorem reduces that question to generating weights for finite mixtures.
- `25:21.208` These are limits on what’s possible. How much data we need, and whether training finds the weights, are separate questions.

## 12. What a guarantee requires

- `25:29.167` Think back to the two questions we asked a subject model. Before you add another probe, find two tasks that look the same through the probes you have.
- `25:38.083` Can one answer serve both? Can the output model express it? Can the hypernetwork choose the weights continuously across the family?
- `25:47.292` To settle this for every compact task family with continuous readings and targets, one test suffices. Can we generate weights continuously for every blend of every finite list, to any accuracy?
- `26:00.125` On the circle we had every answer. What did we need? One more row, so we could give the output model the line itself.
