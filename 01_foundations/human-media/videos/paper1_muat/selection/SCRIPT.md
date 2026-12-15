# From Observations to Weights

*A Meta Universal Approximation Theorem* · MUAT Paper 1

## 1. When can one network generate another?

- `00:00.000` How many questions would you have to ask a neural network before you could build a copy with the exact same behavior?
- `00:06.333` With enough questions, can neural networks be fingerprinted, merged, and edited across modalities and architectures?
- `00:13.583` Imagine a subject model. You can probe it with any input you like and record the activations inside the network.
- `00:20.083` Instead of encoding the subject's weights directly, you can train a hypernetwork to reconstruct the model from the activations caused by your probes.
- `00:27.375` How well does the output model match the subject model's behavior on new inputs?
- `00:32.458` We propose a Meta Universal Approximation Theorem to establish when this is possible and when it is not.
- `00:38.833` Figure 1 brings two questions together. How do we turn a function into weights? And how do we know which function to build?
- `00:46.458` Start with the arrow on the left. Pick an input, follow the rule, and you get one point on this curve.
- `00:53.833` Keep the input and output in place. Put a neural network between them. With enough rectified linear units, we can follow any continuous curve on this interval as closely as we like.
- `01:06.417` That gives us weights for a function we already know. What if all we have are observations?
- `01:11.792` In category theory, we can study an object through the arrows that point into it. Think of each arrow as a probe.
- `01:18.917` Start at the object, and follow the dashed arrow. Suppose we’ve chosen a value there. What does each probe see?
- `01:26.125` Follow the other route. Each probe gets a view of that value. If we reach the same probe in two steps, the answers have to agree.
- `01:34.625` Could two different values give all the same answers? One of the probes is the identity. It shows us the original value.
- `01:42.667` That’s the Yoneda lemma. Every consistent assignment comes from exactly one value. Now look at the empty corner. What would it take to close that loop with a neural network?
- `01:53.333` Put the subject model where the object was. The dashed arrow tells us what we want the output model to do.
- `01:59.583` Take the long way around. Ask two questions. Give the answers and our request to a hypernetwork. Run the output model with the weights it writes.
- `02:08.708` Upstairs, the routes agree exactly. Down here, we only asked two questions. How close can the answers be, even on inputs we never tried?
- `02:17.667` Here’s a family of subject models. Each graph has two straight segments that meet at the origin. The slopes can vary independently.
- `02:25.667` To copy the model, probe it at minus one and at one. Each answer pins down one side of the graph.
- `02:32.500` Take away the probe on the right. All of these models look identical to the hypernetwork. Which one should it copy?
- `02:39.375` Now change the request. Keep the left side, and make the right side flat.
- `02:45.125` One probe is enough. Every model that agrees on the left now calls for exactly the same output.
- `02:50.917` That gives us a test we can run before training. For the same request, two models that agree on our probes must get the same weights.
- `02:58.625` To keep the error below epsilon on both, their requested outputs must differ by less than twice epsilon, everywhere.
- `03:05.958` For a compact task family with continuous readings and targets, this test can also tell us when we’ll succeed. We’ll prove that for a sufficiently rich bank of features and a generated final layer.
- `03:18.333` Now give the hypernetwork every answer the subject model could ever give. Could copying still be impossible?
- `03:25.417` A continuous hypernetwork has to turn small changes in what it observes into small changes in the weights it writes.
- `03:31.958` To see why that matters, we only need a line and an arrow.
- `03:36.042` Here’s the family. Pick a direction on the unit circle. Project an input onto that direction, and square the result.
- `03:43.833` Flip the arrow. The projection changes sign, and the square stays exactly the same.
- `03:49.958` We give the hypernetwork the entire projection matrix. It knows the line, so it can predict the subject model’s answer for every input.
- `03:58.083` All we want back is one weight vector for the output model. Watch what happens as the arrow makes half a turn.
- `04:04.667` The matrix comes back to where it started. The hypernetwork sees exactly the same input, so it has to return the same vector.
- `04:11.958` Take the dot product of that weight vector with the moving arrow. Whatever value you start with, you finish with its negative.
- `04:19.250` If the weights vary continuously, that dot product has to pass through zero somewhere along the way.
- `04:25.917` Stop right there. Use the arrow itself as the input. The subject model gives one. The output model gives zero.
- `04:34.042` That’s as bad, in the worst case, as giving up and returning zero every time.
- `04:39.958` Now let the output model add two squares. The hypernetwork can simply return the two rows of the projection matrix.
- `04:47.417` The squared responses add up to the squared length of the projection. That’s exactly the answer we wanted, all the way around.
- `04:56.292` We kept every measurement the same. We gave the output model one more row, and the obstruction disappeared.

## 2. Three errors for one task

- `05:02.792` One line. Two ways to point along it. We could copy any one model perfectly. What failed when we asked for all of them?
- `05:11.625` Look again at the bottom row of the grid. On the left, we choose weights to approximate a single function.
- `05:18.583` On the right, we want one hypernetwork to choose weights for a whole family. Where could the two routes around that square come apart?
- `05:27.417` Keep the task fixed. We’ll give the predictor one more constraint at a time, and track the best worst-case error.
- `05:34.583` First, let a predictor answer freely. If two subject models look identical through our probes, how far apart can their target answers be?
- `05:43.417` Next, ask what the output model can express. At each reading, we have to find one set of weights that works for every subject model giving that reading.
- `05:52.833` Finally, ask for a continuous choice of weights across readings. Every hypernetwork built from continuous operations faces that constraint, however large we make it.
- `06:02.875` Watch which number changes. One square can copy any line, yet the continuous choice costs a full unit of error. A second square brings just that last number down to zero.

## 3. The finite mixture criterion

- `06:15.792` When two answers both work, any blend of their predictions works too. Can a hypernetwork give us weights for the blend?
- `06:23.625` Take three functions. Give the hypernetwork three percentages that add up to a hundred. Each number says how much of one function to use.
- `06:32.583` At a corner we want just one function. Halfway along an edge we want the average of two. Inside the triangle we want a blend of all three.
- `06:40.833` Take one input. Mix the three answers. Now find one set of weights that gives the right blend on every input.
- `06:48.375` A single output architecture has to cover the whole triangle. Slide the proportions around. Its weights have to move continuously.
- `06:56.208` Here’s our Meta Universal Approximation Theorem. Take a compact family of tasks with continuous readings and targets. Ask when the readings alone set the limit.
- `07:07.167` We reach that limit on every such problem if and only if we can pass every finite mixture test, to any accuracy. We may choose the architecture for each list and tolerance.
- `07:19.042` And the converse holds. Mixing is itself a problem with perfect information. The proportions tell us exactly which function we want.
- `07:27.333` Why should passing these tests be enough? Cover each reading with an answer that works there, leaving a little room for error.
- `07:34.833` Assume the readings and the targets vary continuously. If an answer works here with room to spare, it still works nearby.
- `07:41.917` By compactness, finitely many answers cover all the readings. In the overlap, fade one out as the next fades in. Every answer in the blend still works.
- `07:52.583` Watch those proportions. With three answers, they tell us where we are in the triangle. We already know how to generate weights for every point in it.
- `08:02.292` And if the test fails by a little? Fix the list. Compare against a predictor that can freely mix those same functions.
- `08:10.042` Take the largest possible extra error across all tasks. It equals the best uniform error on the mixture test for this list. The triangle itself shows the bound is sharp.
- `08:21.208` There’s a simple way to pass. Approximate the functions separately, run those networks in parallel, and scale their output layers by the proportions.
- `08:30.500` Can we get away with testing just pairs? Consider a model whose weight is a complex number, and whose output is its square.
- `08:38.500` Along any one segment we can choose a square root continuously. Now take three equally spaced points on the unit circle and trace a circle inside their triangle.
- `08:48.542` One trip around the circle takes a square root only halfway around. On this triangle, even the best continuous rule misses by exactly a half.

## 4. When two tasks settle the question

- `08:58.667` How far apart do the readings have to be? Draw a line from zero to one. These are the answers two tasks require.
- `09:06.458` We’ll accept a tenth of error on each. That still leaves a gap of eight tenths between the closest acceptable predictions.
- `09:13.208` Say our probe readings are only one hundredth apart. To cross that gap, the prediction needs a slope of at least eighty.
- `09:21.625` Here we’re measuring sensitivity of the final behavior to the readings. A bound on the weights alone answers a different question.
- `09:29.167` Now allow each reading to move by five thousandths in either direction. The two ranges touch.
- `09:35.000` At that shared reading, even a free predictor must miss by at least a half on one task. We already know this panel can’t meet our goal.
- `09:43.000` Try a second probe with readings that differ by point one one. With the same noise, a tenth of separation survives.
- `09:50.542` We still have to cover eight tenths. This time we have a tenth of space to do it. A slope of eight is enough.
- `09:57.542` Read the picture in three pieces. The error we allow on the left, the change the predictor can make, and the error we allow on the right. Can they span the gap?
- `10:08.125` For bounded measurement boxes and maximum coordinate error, checking every pair is enough to settle the question for a free predictor.
- `10:15.417` One failing pair rules out the guarantee. Passing on your design cases only certifies those cases. We still have to check the output model.

## 5. When continuous weights cost nothing

- `10:24.958` When can we blend the weights themselves? Freeze the features and let the hypernetwork write a linear output layer. Now averaging the weights averages the answers.
- `10:34.750` Suppose two weight settings both work at a reading, with a little room to spare. Every blend of them works there too.
- `10:41.583` For continuous readings and targets, each choice still works nearby. Compactness lets us cover all the readings with a finite list of these neighborhoods.
- `10:50.208` Fade between the choices where they overlap. The weights now move continuously, at arbitrarily little extra error.
- `10:57.000` Try the same move with the two arrows from the opening. Average the answers and the function stays exactly right. Average the arrows and the function vanishes.
- `11:07.792` Now suppose finite linear combinations of the features can approximate any continuous function. Assume our hypernetworks can approximate any continuous map to the coefficients.
- `11:18.125` Under the paper’s compactness assumptions and maximum norm, there’s an exact test for a fixed set of probes.
- `11:25.083` Can two tasks with identical readings have targets at least twice the tolerance apart? If so, no shared answer can get strictly inside the tolerance.
- `11:34.208` If every such pair is closer, a finite bank of features and one hypernetwork suffice. The bank may need to grow as we tighten the tolerance.
- `11:42.417` What if we could choose from infinitely many probes? If they distinguish every pair that needs different answers, a finite selection suffices for each positive tolerance.
- `11:53.333` Let’s look at the actual weights. This subject model has three rectified linear units. Each has an input weight, a bias and an output weight.
- `12:02.542` At one, the curve reaches eight tenths. At two, it reaches three tenths. Those two answers locate a single point on the square.
- `12:13.500` One linear hypernetwork serves the whole square. Each coordinate scales a fixed direction. Adding the two vectors gives three output weights on this plane.
- `12:23.542` Watch the hidden units. Multiply the incoming weight and bias by a positive number, and divide the outgoing weight by that number. The weights change. The curve stays still.
- `12:33.750` Move the second coordinate to nine tenths. Watch the output curve rise on the right. Every answer from zero to one stays exactly where it was.
- `12:43.750` Undo the edit. Now change the subject just beyond the second probe. Both readings stay the same. At three, the copy misses by seven tenths.
- `12:53.292` Add a third probe there, and give the hypernetwork a third direction. The weights lift off the plane. The curves agree everywhere again.
- `13:02.208` Why did two numbers ever suffice? The decoder already contained the two directions shared by the whole family. Here they were chosen by hand. Learning them is a separate question.
- `13:14.167` Meta Universal Approximation Theory studies neural network weights through the behavior they produce. Consider a spoken word and the same word in writing.
- `13:24.292` When probes measure the same quantities, models of different lineages, architectures, and modalities can be encoded in the same behavioral weight space.

## 6. How many probes and weights?

- `13:35.083` A hundred measurements go into a sum. One number comes out. Can we get away with measuring just one thing?
- `13:42.000` Take a subject vector in the unit ball. Both the readings and the requested answer are linear functions of that vector. Measure error by Euclidean distance.
- `13:50.958` We can design the output map, but all the information about the subject has to pass through one continuous code.
- `13:57.125` Three numbers settle this problem. First, how big an answer can hide in a direction the probes miss?
- `14:03.500` Second, how far can the target reach outside the space of allowed outputs?
- `14:08.458` Third, order the strengths of the target’s independent directions. After we fill the code, how strong is the next direction?
- `14:16.208` Take the largest of the three numbers. A single linear rule meets all three limits at once. That’s why we take the maximum, even if we allow a nonlinear continuous code.
- `14:27.917` For example, add a hundred coordinates and divide by ten. We can send that answer in one number.
- `14:34.167` If we can measure the sum directly, one probe is enough. What if a probe can read just one coordinate?
- `14:41.000` Miss one coordinate, and the error is a tenth. Miss two, and it’s already larger. We need ninety-nine probes to send a single number at this accuracy.
- `14:50.667` One number could label the three corners of a triangle. Now fill it in. Could one continuous coordinate still identify every mixture?
- `14:59.542` Some vertex must share its code with a point on the opposite edge. One answer has to serve both.
- `15:05.833` The closest such pair is separated by the shortest altitude. Project onto a line halfway across that strip, and you pay exactly half that distance.
- `15:15.167` More generally, start with known proportions and give the code one coordinate fewer than the dimension of the simplex. Find the closest two blends with no ingredients in common. Half their distance is the exact error.
- `15:30.583` When can we ask each question? Imagine a subject model that chooses one bit after every possible prefix. The goal is to recover its next six bits.
- `15:42.333` Follow the answers and six questions suffice. Submit every question in advance, and the worst case requires all sixty-three prefixes.
- `15:51.542` Ask for the next bit and probe both possible branches for the bit after that. Each round gives us two bits. Three rounds take nine questions.
- `16:01.083` Each answer at a prefix counts as one reading. A single pass can score many supplied prefixes together. Following a new answer can require another pass.
- `16:11.708` Does the whole model have to fit in memory? With a fixed panel, load one block, move every probe through it, then release the block.
- `16:20.375` Look back at the mixture in the proof. When its terms are separately accessible, multiply each output by its share, add it to a running sum, and release it.
- `16:30.500` Even during training, the generated weights can be discarded. Save the block inputs, then regenerate each block on the way back. Deterministic replay gives the same gradient.
- `16:41.667` The training state, saved activations and largest local computation still need room. Saving fewer activations trades memory for more computation.

## 7. The exact cost of mixing squares

- `16:50.750` How many lines does it take to see the problem from the opening? Start with just three, sixty degrees apart. Each subject model squares a projection onto its line.
- `17:01.333` Give the hypernetwork the exact proportions. Ask for a mixture of the three answers, using just one squared projection in the output model.
- `17:10.583` Every corner is easy. Point an arrow along its line. Either sign works, because squaring erases the sign.
- `17:17.375` Take two corners alone. Pick their arrows sixty degrees apart. As the mixture changes, average those arrows in the same proportions.
- `17:25.958` The gap between the average of the squares and the square of the average is a variance. On this edge, the worst error is one quarter.
- `17:35.042` Now join the edges. They share a corner, so they have to share the arrow we chose there. Point it to the right, and pick the closer arrow on each of the other two lines.
- `17:45.667` Those last two arrows are now a hundred and twenty degrees apart. Flipping either one just moves the problem to another edge.
- `17:52.958` Here’s the exact rule for any list. Choose signs to make the farthest pair of arrow tips as close as possible.
- `18:00.250` Square the longest distance and divide by four. Averaging the arrows attains that error. Why can’t we beat it? Use the direction of the longest chord as input. A better rule would have to change sign, passing through zero.
- `18:14.250` On our triangle, the readings tell us everything. The observation error is zero.
- `18:19.208` Right at the center, the target is a half in every direction. Any single arrow gives zero on a perpendicular input.
- `18:26.542` That half is enough if we choose weights separately for each mixture. Requiring one continuous choice raises it to three quarters. The extra quarter comes from having to agree at the corners.
- `18:38.208` Add more lines, equally spaced through half a turn. Even with perfect readings, the best error approaches one. We’re back at the opening circle.

## 8. The cost of generating a factor

- `18:47.625` We know how to fix the half turn in the plane. How many rows will we need in higher dimensions? And what if the readings themselves are uncertain?
- `18:56.958` Keep the line perfectly visible. Multiply the answer by a gain between zero and one. We read one half, with an uncertainty of one tenth.
- `19:06.708` Four tenths and six tenths could both give us this reading. Where should we aim? Right in the middle. At five tenths, our worst error is a tenth.
- `19:18.000` Now cap the output model at point six. For a subject model with gain one, we fall short by at least point four.
- `19:25.667` Clipping the estimate at the cap achieves that bound. For each line separately, one weighted square is enough.
- `19:31.958` What if one continuous hypernetwork has to supply the weights? Say the input has n coordinates, and the output model adds r squares, with no bias.
- `19:42.125` At full gain, evaluate all the rows on the moving arrow, before squaring. Reversing the arrow negates every response.
- `19:51.167` The Borsuk–Ulam theorem says that when there are fewer rows than input coordinates, all those responses must vanish together somewhere.
- `20:00.875` Read the three numbers again. A tenth from the observations. Four tenths after the cap. One for a continuous choice. Which part of the system would you change?
- `20:11.625` Give the output model one row per input coordinate. Cap our estimate first. Then multiply every row of the projection matrix by its square root.
- `20:21.750` Now the last error drops to four tenths. To get down to one tenth, we also need to raise the cap to at least point nine.
- `20:28.958` Here’s another way. Ask for the matrix directly, and evaluate the quadratic form. We can even keep the same rank limit.
- `20:36.792` At rank one, the two formats express exactly the same functions. The matrix remembers the line. A single factor has to pick an arrow.
- `20:45.292` The same obstruction applies when generating both factors of a low-rank update for this entire family of projections.
- `20:51.917` A finite list of prompts, or a prompt that tells you which way the arrow points, changes the problem.

## 9. What an average can hide

- `20:58.792` The worst error is one. How easily could we miss it? Take one square in three dimensions, with full gain and perfect observations.
- `21:08.500` Pick a direction uniformly on the sphere. For each direction, test the worst input. Then average those errors over directions.
- `21:17.167` Here’s a continuous hypernetwork. Take the first row of the projection matrix and normalize it, with a small floor on the divisor.
- `21:24.583` It’s exact outside a thin band around the equator. As we lower the floor, the band shrinks. The error right on the equator stays at one.
- `21:32.750` Set the floor to point zero one. Only one percent of directions give any error at all.
- `21:38.375` Test a hundred independent directions. There’s about a thirty-seven percent chance that every single test comes back perfect.
- `21:45.625` For this particular rule, how many random directions give us a ninety-five percent chance of seeing any error at all? Two hundred and ninety-nine.
- `21:54.875` Or try one point on the equator. We know exactly where this rule fails, so one test finds the full error.
- `22:01.167` How thin can the bad region get? Limit how fast the generated weights can move as the matrix changes. Call that limit L.
- `22:09.292` Near a zero, the responses need room to grow. On every spherical slice of the right dimension, that leaves a patch of large error.
- `22:17.708` Average over the slices. Below the width threshold, every extra row adds one to the exponent. For fixed dimensions and large sensitivity budgets, that power gives the exact rate.
- `22:31.292` So a low average can coexist with a full unit of worst-case error. It matters which of those two promises you’re making.

## 10. A probe needed for copying can be discarded for editing

- `22:40.042` Back to the lower right corner. Change just the dashed arrow, from copying to editing. Can we ask fewer questions? And does that buy us any accuracy?
- `22:51.917` Here’s a subject model defined on two line segments. The value at each tip tells us one number. Call them u and v.
- `22:59.292` Hide the first tip. We can’t tell whether its value is zero or one. Copying now costs at least half a unit of error.
- `23:06.667` But suppose we’re asked to set that first value to a half, and keep the second response intact. Why measure the number we’re replacing?
- `23:13.958` In this output model, the first weight scales both inputs. To keep the second response fixed, we have to adjust the second weight too.
- `23:22.417` Give each reading an uncertainty of a tenth. Copying costs a tenth, and so does editing. We saved a probe. The uncertainty on the other segment is still there.
- `23:33.000` Now let one input see both numbers and their product. Their errors can add up. This time, could an edit save us a probe and improve accuracy?
- `23:43.375` Give each reading a possible error of one tenth. At the same reported values, both true numbers could be point eight, or both could be one.
- `23:54.792` On the all-ones input with zero offset, the two answers are three point two four and four. Half that gap is point three eight.
- `24:04.042` Center each coefficient in its own range, including the product. For the edit, replace the first number by a half. Only the second reading can now be wrong.
- `24:14.750` A tenth from that reading, plus five hundredths from the product. The error falls to point one five. Both edits save a probe. Only this one lowers the error.

## 11. Relation to earlier work and scope

- `24:25.542` Two questions locate the paper in earlier work. What does the system observe? What must it produce? Optimal recovery starts from the readings. Approximation theory also asks how to choose parameters continuously.
- `24:40.458` Deep operator networks already turn samples into coefficients. HyperDeepONet reads those coefficients as final-layer weights and extends that idea to deeper layers.
- `24:51.208` Earlier work on matrix approximation gives the linear sizing formula. The sphere argument explains why a continuous nonlinear code can’t do better.
- `25:00.458` Robert Jenkinson Alvarez proved an earlier result about transmitting projections. The threshold for the number of rows without noise follows from his theorem.
- `25:09.375` We fix a family of output architectures. When can it use everything the readings tell us? Our theorem reduces that question to generating weights for finite mixtures.
- `25:19.750` These are limits on what’s possible. How much data we need, and whether training finds the weights, are separate questions.

## 12. What a guarantee requires

- `25:27.708` Think back to the two questions we asked a subject model. Before you add another probe, find two tasks that look the same through the probes you have.
- `25:36.625` Can one answer serve both? Can the output model express it? Can the hypernetwork choose the weights continuously across the family?
- `25:45.833` To settle this for every compact task family with continuous readings and targets, one test suffices. Can we generate weights continuously for every blend of every finite list, to any accuracy?
- `25:58.667` On the circle we had every answer. What did we need? One more row, so we could give the output model the line itself.
