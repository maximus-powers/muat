# From Observations to Weights

*The Cost of Continuous Weight Selection* · MUAT Paper 1

## 1. A hypernetwork that knows the answer

- `00:00.000` How many questions would you have to ask a neural network before you could build a working copy?
- `00:06.000` What if editing it took even fewer questions?
- `00:08.875` Imagine I give you a subject model. You can try any input you like, but you can’t see its weights.
- `00:15.417` A hypernetwork combines those answers with your request, then writes the weights of an output model.
- `00:21.208` Then I take the subject model away. How well does the output model work on inputs you never tried?
- `00:28.125` The Meta Universal Approximation Theorem tells us when one hypernetwork can reproduce or transform behavior across a whole family of models, to any accuracy we choose.
- `00:39.583` There are two questions here. How do we turn a function into weights? And how do we know which function to build?
- `00:46.542` Start on the left. A function assigns an output to each input. Suppose we want a neural network to draw this curve.
- `00:53.917` By the universal approximation theorem, a sufficiently wide neural network can approximate any continuous function on this interval, to any accuracy we choose.
- `01:05.250` That gives us weights for a function we already know. What if all we have are observations?
- `01:10.625` In category theory, we can study an object through the arrows that point into it. Think of each arrow as a probe.
- `01:17.750` One consequence of the Yoneda lemma is that all those probes, and the ways they fit together, determine the object up to isomorphism.
- `01:27.167` That leaves one corner. If we only get a finite number of probes, what do they need to tell us?
- `01:33.083` Here’s a family of subject models. Each graph has two straight segments that meet at the origin. The slopes can vary independently.
- `01:41.083` To copy the model, probe it at minus one and at one. Each answer pins down one side of the graph.
- `01:47.917` Take away the probe on the right. All of these models look identical to the hypernetwork. Which one should it copy?
- `01:54.792` Now change the request. Keep the left side, and make the right side flat.
- `02:00.542` One probe is enough. Every model that agrees on the left now calls for exactly the same output.
- `02:06.333` That gives us a test we can run before training. For the same request, two models that agree on our probes must get the same weights.
- `02:14.042` To keep the error below epsilon on both, their requested outputs must differ by less than twice epsilon, everywhere.
- `02:21.375` For compact families and continuous transformations, that test is also sufficient if we can choose a rich enough set of features and generate the final layer.
- `02:30.917` What happens if we change the way the output model represents a function?
- `02:35.292` A continuous hypernetwork has to turn small changes in what it observes into small changes in the weights it writes.
- `02:41.833` That one constraint can make the task impossible, even when we know every answer.
- `02:47.083` Here’s the family. Pick a direction on the unit circle. Project an input onto that direction, and square the result.
- `02:54.875` Flip the arrow. The projection changes sign, and the square stays exactly the same.
- `03:01.000` We give the hypernetwork the entire projection matrix. It knows the line, so it can predict the subject model’s answer for every input.
- `03:09.125` All we want back is one weight vector for the output model. Watch what happens as the arrow makes half a turn.
- `03:15.708` The matrix comes back to where it started. The hypernetwork sees exactly the same input, so it has to return the same vector.
- `03:23.000` Take the dot product of that weight vector with the moving arrow. Whatever value you start with, you finish with its negative.
- `03:30.292` If the weights vary continuously, that dot product has to pass through zero somewhere along the way.
- `03:36.958` Stop right there. Use the arrow itself as the input. The subject model gives one. The output model gives zero.
- `03:45.083` That’s as bad, in the worst case, as giving up and returning zero every time.
- `03:51.000` Now let the output model add two squares. The hypernetwork can simply return the two rows of the projection matrix.
- `03:58.458` The squared responses add up to the squared length of the projection. That’s exactly the answer we wanted, all the way around.
- `04:07.333` We kept every measurement the same. We gave the output model one more row, and the obstruction disappeared.

## 2. Three errors for one task

- `04:35.583` How much of a subject model do we need to observe? And what could still prevent us from turning those observations into weights?
- `04:44.125` Look again at the bottom row of the grid. On the left, we choose weights to approximate a single function.
- `04:51.083` On the right, we want one hypernetwork to choose weights for a whole family. Where could the two routes around that square come apart?
- `04:59.917` To see where this can fail, run the same thought experiment three times. Each time, ask for the smallest possible worst-case error.
- `05:08.375` First, let a predictor answer freely. If two subject models look identical through our probes, how far apart can their target answers be?
- `05:17.208` Next, ask what the output model can express. At each reading, we have to find one set of weights that works for every subject model giving that reading.
- `05:26.625` Finally, ask for a continuous choice of weights across readings. Every hypernetwork built from continuous operations faces that constraint, however large we make it.
- `05:36.667` On the circle, the first two errors are zero. With one square, the third is one. With two squares, all three vanish.

## 3. The cost of generating a factor

- `05:45.333` With the right output model, we can recover everything the observations tell us. Let’s see exactly what that takes when the measurements are noisy.
- `05:53.958` Keep the line perfectly visible. Multiply the answer by a gain between zero and one. We read one half, with an uncertainty of one tenth.
- `06:03.708` The true gain could be four tenths or six tenths. Predict five tenths, right in the middle. Your largest possible error is one tenth.
- `06:12.750` Now cap the output model at point six. For a subject model with gain one, we fall short by at least point four.
- `06:20.417` Clipping the estimate at the cap achieves that bound. For each line separately, one weighted square is enough.
- `06:26.708` What if one continuous hypernetwork has to supply the weights? Say the input has n coordinates, and the output model adds r squares, with no bias.
- `06:36.875` At full gain, evaluate all the rows on the moving arrow, before squaring. Reversing the arrow negates every response.
- `06:45.917` The Borsuk–Ulam theorem says that when there are fewer rows than input coordinates, all those responses must vanish together somewhere.
- `06:55.625` So the three errors are one tenth, four tenths, and one. Making the hypernetwork larger leaves that last number exactly where it is.
- `07:05.167` Give the output model one row for each input coordinate. Multiply the projection matrix by the square root of our estimate, after applying the cap.
- `07:14.917` Now the last error drops to four tenths. To get down to one tenth, we also need to raise the cap to at least point nine.
- `07:22.125` Here’s another way. Ask for the matrix directly, and evaluate the quadratic form. We can even keep the same rank limit.
- `07:29.958` At rank one, both formats express the same functions. Only the factored format forces the hypernetwork to choose an orientation for each line.
- `07:39.417` The same obstruction applies when generating both factors of a low-rank update for this entire family of projections.
- `07:46.042` A finite list of prompts, or a prompt that tells you which way the arrow points, changes the problem.

## 4. What an average can hide

- `07:52.917` How small can we make the average error? Take a single square in three dimensions. Set the gain to one and remove all measurement noise.
- `08:01.417` Pick a direction uniformly on the sphere. For each direction, test the worst input. Then average those errors over directions.
- `08:10.083` Here’s a continuous hypernetwork. Take the first row of the projection matrix and normalize it, with a small floor on the divisor.
- `08:17.500` It’s exact outside a thin band around the equator. As we lower the floor, the band shrinks. The error right on the equator stays at one.
- `08:25.667` Set the floor to point zero one. Only one percent of directions give any error at all.
- `08:31.292` Test a hundred independent directions. There’s about a thirty-seven percent chance that every single test comes back perfect.
- `08:38.542` One deliberate test on the equator finds the full error. That’s where this particular hypernetwork fails.
- `08:45.875` How thin can the bad region get? Limit how fast the generated weights can move as the matrix changes. Call that limit L.
- `08:54.000` Near a zero, the responses need room to grow. On every spherical slice of the right dimension, that leaves a patch of large error.
- `09:02.417` Average over those slices. For fixed dimension and width below the threshold, the number of rows gives the exponent in this power law.
- `09:11.875` So a low average can coexist with a full unit of worst-case error. It matters which of those two promises you’re making.

## 5. A test before training

- `09:20.625` We can choose a useful probe before we train the hypernetwork. Suppose two subject models call for answers of zero and one.
- `09:28.958` We’ll accept a tenth of error on each. That still leaves a gap of eight tenths between the closest acceptable predictions.
- `09:35.708` Say our probe readings are only one hundredth apart. To cross that gap, the prediction needs a slope of at least eighty.
- `09:44.125` Here we’re measuring sensitivity of the final behavior to the readings. Earlier, we measured sensitivity of the weights.
- `09:51.208` Now allow each reading to move by five thousandths in either direction. The two ranges touch.
- `09:57.042` At that shared reading, even a free predictor must miss by at least a half on one task. We already know this panel can’t meet our goal.
- `10:05.042` Try a second probe with readings that differ by point one one. With the same noise, a tenth of separation survives.
- `10:12.583` Now a slope of eight suffices. We can work out which probe to add before we spend anything on training.
- `10:19.000` Here’s the rule. Allow the error budget at both ends. The predictor has to cover the remaining difference across the closest possible readings.
- `10:28.125` For bounded measurement boxes and maximum coordinate error, checking every pair is enough to settle the question for a free predictor.
- `10:35.417` One failing pair rules out the guarantee. Passing on your design cases only certifies those cases. We still have to check the output model.

## 6. When continuous weights cost nothing

- `10:44.958` We can design the output model so that choosing weights continuously costs us nothing extra. Freeze the features, and let the hypernetwork write a linear output layer.
- `10:54.083` Suppose two weight settings both work at a reading, with a little room to spare. Every blend of them works there too.
- `11:00.917` For continuous readings and targets, each choice still works nearby. Compactness lets us cover all the readings with a finite list of these neighborhoods.
- `11:09.542` Fade between the choices where they overlap. The weights now move continuously, at arbitrarily little extra error.
- `11:16.333` Try that with the two opposite arrows from the opening. Both are perfect. Halfway between them you get the zero vector.
- `11:22.958` Now suppose finite linear combinations of the features can approximate any continuous function. Assume our hypernetworks can approximate any continuous map to the coefficients.
- `11:33.292` Under the paper’s compactness assumptions and maximum norm, there’s an exact test for a fixed set of probes.
- `11:40.250` Can two tasks with identical readings have targets at least twice the tolerance apart? If so, no shared answer can get strictly inside the tolerance.
- `11:49.375` If every such pair is closer, a finite bank of features and one hypernetwork suffice. The bank may need to grow as we tighten the tolerance.

## 7. A probe needed for copying can be discarded for editing

- `11:58.042` An edit can let us drop a probe entirely. Think back to the two routes around the lower right square.
- `12:04.417` Here’s a subject model defined on two line segments. The value at each tip tells us one number. Call them u and v.
- `12:11.792` Hide the first tip. We can’t tell whether its value is zero or one. Copying now costs at least half a unit of error.
- `12:19.167` But suppose we’re asked to set that first value to a half, and keep the second response intact. Why measure the number we’re replacing?
- `12:26.458` In this output model, the first weight scales both inputs. To keep the second response fixed, we have to adjust the second weight too.
- `12:34.917` So we can throw away one measurement, even though the edit may change both weights.
- `12:39.458` Now give the subject model a term that multiplies the two numbers together. Copying has to carry uncertainty in both through that product.
- `12:46.792` Give each reading a possible error of one tenth. At the same reported values, both true numbers could be point eight, or both could be one.
- `12:58.208` On the all-ones input with zero offset, the two answers are three point two four and four. Half that gap is point three eight.
- `13:07.458` Taking the midpoint of each coefficient’s range achieves that bound. For the edit, fix the first number at a half. Only the second is uncertain.
- `13:17.375` Now the best error is point one five. The first probe can still go away. Those are exact worst-case errors for this model.

## 8. Relation to earlier work and scope

- `13:26.958` Which parts of this argument come from earlier work? Optimal recovery asks what the readings alone determine. Approximation theory has long studied continuous parameter choice.
- `13:37.917` Deep operator networks already turn samples into coefficients. HyperDeepONet reads those coefficients as final-layer weights and extends that idea to deeper layers.
- `13:48.667` Robert Jenkinson Alvarez proved an earlier result about transmitting projections. The threshold for the number of rows without noise follows from his theorem.
- `13:57.583` Fix the observations. Fix the output model. Now we can calculate all three errors together, and work out how much an average can hide.
- `14:06.000` These are limits on what’s possible. How much data we need, and whether training finds the weights, are separate questions.

## 9. Conclusion

- `14:13.958` Before you train a larger hypernetwork, find the two subject models your probes have the hardest time telling apart.
- `14:21.417` Can one answer serve both? Can the output model express it? Can the hypernetwork choose the weights continuously across the family?
- `14:30.625` On the circle, we knew every answer from the start. What finally let the square close? One more row in the output model.
