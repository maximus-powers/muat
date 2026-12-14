# From Observations to Weights

*A Meta Universal Approximation Theorem* · MUAT Paper 1

## 1. When can one network generate another?

- `00:00.000` How many questions would you have to ask a neural network before you could build a working copy?
- `00:06.000` What if editing it took even fewer questions?
- `00:08.875` Imagine I give you a subject model. You can try any input you like, but you can’t see its weights.
- `00:15.417` A hypernetwork combines those answers with your request, then writes the weights of an output model.
- `00:21.208` Then I take the subject model away. How well does the output model work on inputs you never tried?
- `00:28.125` In this paper, we propose a Meta Universal Approximation Theorem. We prove when observations are the only limit on accuracy. We then show how the choice of output model can force an error even when every answer is known.
- `00:42.125` Figure 1 brings two questions together. How do we turn a function into weights? And how do we know which function to build?
- `00:49.750` Start on the left. A function assigns an output to each input. Suppose we want a neural network to draw this curve.
- `00:57.125` By the universal approximation theorem, a sufficiently wide neural network can approximate any continuous function on this interval, to any accuracy we choose.
- `01:08.458` That gives us weights for a function we already know. What if all we have are observations?
- `01:13.833` In category theory, we can study an object through the arrows that point into it. Think of each arrow as a probe.
- `01:20.958` The Yoneda lemma gives an exact correspondence. Choosing a value at the object is equivalent to assigning values to all its probes in a consistent way.
- `01:30.167` In the fourth corner, we ask how closely the two routes can agree. Can a hypernetwork turn the answers to a finite set of probes into weights for the behavior we want?
- `01:41.125` Here’s a family of subject models. Each graph has two straight segments that meet at the origin. The slopes can vary independently.
- `01:49.125` To copy the model, probe it at minus one and at one. Each answer pins down one side of the graph.
- `01:55.958` Take away the probe on the right. All of these models look identical to the hypernetwork. Which one should it copy?
- `02:02.833` Now change the request. Keep the left side, and make the right side flat.
- `02:08.583` One probe is enough. Every model that agrees on the left now calls for exactly the same output.
- `02:14.375` That gives us a test we can run before training. For the same request, two models that agree on our probes must get the same weights.
- `02:22.083` To keep the error below epsilon on both, their requested outputs must differ by less than twice epsilon, everywhere.
- `02:29.417` For compact families and continuous transformations, that test is also sufficient if we can choose a rich enough set of features and generate the final layer.
- `02:38.958` What happens if we change the way the output model represents a function?
- `02:43.333` A continuous hypernetwork has to turn small changes in what it observes into small changes in the weights it writes.
- `02:49.875` That one constraint can make the task impossible, even when we know every answer.
- `02:55.125` Here’s the family. Pick a direction on the unit circle. Project an input onto that direction, and square the result.
- `03:02.917` Flip the arrow. The projection changes sign, and the square stays exactly the same.
- `03:09.042` We give the hypernetwork the entire projection matrix. It knows the line, so it can predict the subject model’s answer for every input.
- `03:17.167` All we want back is one weight vector for the output model. Watch what happens as the arrow makes half a turn.
- `03:23.750` The matrix comes back to where it started. The hypernetwork sees exactly the same input, so it has to return the same vector.
- `03:31.042` Take the dot product of that weight vector with the moving arrow. Whatever value you start with, you finish with its negative.
- `03:38.333` If the weights vary continuously, that dot product has to pass through zero somewhere along the way.
- `03:45.000` Stop right there. Use the arrow itself as the input. The subject model gives one. The output model gives zero.
- `03:53.125` That’s as bad, in the worst case, as giving up and returning zero every time.
- `03:59.042` Now let the output model add two squares. The hypernetwork can simply return the two rows of the projection matrix.
- `04:06.500` The squared responses add up to the squared length of the projection. That’s exactly the answer we wanted, all the way around.
- `04:15.375` We kept every measurement the same. We gave the output model one more row, and the obstruction disappeared.

## 2. Three errors for one task

- `04:21.875` How much of a subject model do we need to observe? And what could still prevent us from turning those observations into weights?
- `04:30.417` Look again at the bottom row of the grid. On the left, we choose weights to approximate a single function.
- `04:37.375` On the right, we want one hypernetwork to choose weights for a whole family. Where could the two routes around that square come apart?
- `04:46.208` To see where this can fail, run the same thought experiment three times. Each time, ask for the smallest possible worst-case error.
- `04:54.667` First, let a predictor answer freely. If two subject models look identical through our probes, how far apart can their target answers be?
- `05:03.500` Next, ask what the output model can express. At each reading, we have to find one set of weights that works for every subject model giving that reading.
- `05:12.917` Finally, ask for a continuous choice of weights across readings. Every hypernetwork built from continuous operations faces that constraint, however large we make it.
- `05:22.958` On the circle, the first two errors are zero. With one square, the third is one. With two squares, all three vanish.

## 3. The finite mixture criterion

- `05:31.625` Suppose we could design the output model from scratch. What would make the readings the only limit on accuracy?
- `05:38.000` Take three functions. Give the hypernetwork three percentages that add up to a hundred. Each number says how much of one function to use.
- `05:46.958` At a corner we want just one function. Halfway along an edge we want the average of two. Inside the triangle we want a blend of all three.
- `05:55.208` For each input, average the answers. Then ask the hypernetwork for one set of weights that gives those answers.
- `06:02.792` The proportions can move anywhere in this triangle. The weights have to move continuously with them.
- `06:08.458` Here’s the Meta Universal Approximation Theorem. Run that test on every finite list of behaviors, to any accuracy you choose.
- `06:16.625` If the family of output models can pass every test, it can match the best prediction allowed by the readings on every problem in our setting.
- `06:24.625` And the converse holds. Mixing is itself a problem with perfect information. The proportions tell us exactly which function we want.
- `06:32.917` Why do finite lists reach so far? Imagine you have a good answer for every reading, with a little room to spare.
- `06:40.375` Assume the readings and the targets vary continuously. If an answer works here with room to spare, it still works nearby.
- `06:47.458` Compactness means a finite number of these neighborhoods will cover the readings. Where they overlap, fade from one answer to the next.
- `06:55.375` The weights in this average are the proportions we just learned to handle. Now a hypernetwork can turn that blend into executable weights.
- `07:02.792` And if the test fails by a little? Fix the list. Compare against a predictor that can freely mix those same functions.
- `07:10.542` The best uniform error on the triangle is the largest extra error we ever have to pay against that predictor. The triangle itself realizes the bound.
- `07:19.833` There’s a simple way to pass. Approximate the functions separately, run those networks in parallel, and scale their output layers by the proportions.
- `07:29.125` Can we get away with testing just pairs? Consider a model whose weight is a complex number, and whose output is its square.
- `07:37.125` Along any one segment we can choose a square root continuously. Now take three equally spaced points on the unit circle and trace a circle inside their triangle.
- `07:47.167` One trip around the circle takes a square root only halfway around. On this triangle, even the best continuous rule misses by exactly a half.

## 4. When two tasks settle the question

- `07:57.292` We can choose a useful probe before we train the hypernetwork. Suppose two subject models call for answers of zero and one.
- `08:05.625` We’ll accept a tenth of error on each. That still leaves a gap of eight tenths between the closest acceptable predictions.
- `08:12.375` Say our probe readings are only one hundredth apart. To cross that gap, the prediction needs a slope of at least eighty.
- `08:20.792` Here we’re measuring sensitivity of the final behavior to the readings. A bound on the weights alone answers a different question.
- `08:28.333` Now allow each reading to move by five thousandths in either direction. The two ranges touch.
- `08:34.167` At that shared reading, even a free predictor must miss by at least a half on one task. We already know this panel can’t meet our goal.
- `08:42.167` Try a second probe with readings that differ by point one one. With the same noise, a tenth of separation survives.
- `08:49.708` Now a slope of eight suffices. We can work out which probe to add before we spend anything on training.
- `08:56.125` Here’s the rule. Allow the error budget at both ends. The predictor has to cover the remaining difference across the closest possible readings.
- `09:05.250` For bounded measurement boxes and maximum coordinate error, checking every pair is enough to settle the question for a free predictor.
- `09:12.542` One failing pair rules out the guarantee. Passing on your design cases only certifies those cases. We still have to check the output model.

## 5. When continuous weights cost nothing

- `09:22.083` We can design the output model so that choosing weights continuously costs us nothing extra. Freeze the features, and let the hypernetwork write a linear output layer.
- `09:31.208` Suppose two weight settings both work at a reading, with a little room to spare. Every blend of them works there too.
- `09:38.042` For continuous readings and targets, each choice still works nearby. Compactness lets us cover all the readings with a finite list of these neighborhoods.
- `09:46.667` Fade between the choices where they overlap. The weights now move continuously, at arbitrarily little extra error.
- `09:53.458` Try that with the two opposite arrows from the opening. Both are perfect. Halfway between them you get the zero vector.
- `10:00.083` Now suppose finite linear combinations of the features can approximate any continuous function. Assume our hypernetworks can approximate any continuous map to the coefficients.
- `10:10.417` Under the paper’s compactness assumptions and maximum norm, there’s an exact test for a fixed set of probes.
- `10:17.375` Can two tasks with identical readings have targets at least twice the tolerance apart? If so, no shared answer can get strictly inside the tolerance.
- `10:26.500` If every such pair is closer, a finite bank of features and one hypernetwork suffice. The bank may need to grow as we tighten the tolerance.
- `10:34.708` What if we could choose from infinitely many probes? If they distinguish every pair that needs different answers, a finite selection suffices for each positive tolerance.

## 6. How many probes and weights?

- `10:45.625` How many probes do we need? And how many numbers must the hypernetwork send to the output model?
- `10:51.375` Take a subject vector in the unit ball. Both the readings and the requested answer are linear functions of that vector. Measure error by Euclidean distance.
- `11:00.333` We can design the output map, but all the information about the subject has to pass through one continuous code.
- `11:06.500` Three numbers settle this problem. First, how big an answer can hide in a direction the probes miss?
- `11:12.875` Second, how far can the target reach outside the space of allowed outputs?
- `11:17.833` Third, order the strengths of the target’s independent directions. After we fill the code, how strong is the next direction?
- `11:25.583` The largest of these three numbers is the exact minimum error. A linear construction attains it. Even a nonlinear continuous code can’t improve it.
- `11:34.667` For example, add a hundred coordinates and divide by ten. We can send that answer in one number.
- `11:40.917` If we can measure the sum directly, one probe is enough. What if a probe can read just one coordinate?
- `11:47.750` Every missing coordinate contributes to the uncertainty. To keep the error at or below a tenth, we need exactly ninety-nine probes.
- `11:56.292` Now go back to mixtures. Suppose the readings tell us the proportions exactly. Can we squeeze a whole triangle of targets through one number?
- `12:05.000` Some vertex must share its code with a point on the opposite edge. One answer has to serve both.
- `12:11.292` The closest such pair is separated by the shortest altitude. Project onto a line halfway across that strip, and you pay exactly half that distance.
- `12:20.625` With one coordinate missing, look for the closest two blends that share no ingredients. The exact error is half the distance between them.

## 7. The exact cost of mixing squares

- `12:30.125` We can now put a price on the half turn. Start with three lines, sixty degrees apart. Each subject model squares a projection onto one of them.
- `12:39.875` Give the hypernetwork the exact proportions. Ask for a mixture of the three answers, using just one squared projection in the output model.
- `12:49.125` Every corner is easy. Point an arrow along its line. Either sign works, because squaring erases the sign.
- `12:55.917` Take two corners alone. Pick their arrows sixty degrees apart. As the mixture changes, average those arrows in the same proportions.
- `13:04.500` The gap between the average of the squares and the square of the average is a variance. On this edge, the worst error is one quarter.
- `13:13.583` Try to do this on all three edges. Fix the horizontal arrow. Choose the nearer arrow on each of the other two lines.
- `13:21.417` Those last two arrows are now a hundred and twenty degrees apart. Flipping either one just moves the problem to another edge.
- `13:28.708` Here’s the exact rule for any list. Choose signs to make the farthest pair of arrow tips as close as possible.
- `13:36.000` Square that distance and divide by four. Averaging the arrows achieves this error. To do better, we’d have to avoid a zero along the longest edge.
- `13:45.333` On our triangle, the readings tell us everything. The observation error is zero.
- `13:50.292` Right at the center, the target is a half in every direction. Any single arrow gives zero on a perpendicular input.
- `13:57.625` A separate choice for each mixture gets that error down to a half. One continuous hypernetwork raises it to three quarters.
- `14:06.042` Add more lines, equally spaced through half a turn. Even with perfect readings, the best error approaches one. We’re back at the opening circle.

## 8. The cost of generating a factor

- `14:15.458` With the right output model, we can recover everything the observations tell us. Let’s see exactly what that takes when the measurements are noisy.
- `14:24.083` Keep the line perfectly visible. Multiply the answer by a gain between zero and one. We read one half, with an uncertainty of one tenth.
- `14:33.833` The true gain could be four tenths or six tenths. Predict five tenths, right in the middle. Your largest possible error is one tenth.
- `14:42.875` Now cap the output model at point six. For a subject model with gain one, we fall short by at least point four.
- `14:50.542` Clipping the estimate at the cap achieves that bound. For each line separately, one weighted square is enough.
- `14:56.833` What if one continuous hypernetwork has to supply the weights? Say the input has n coordinates, and the output model adds r squares, with no bias.
- `15:07.000` At full gain, evaluate all the rows on the moving arrow, before squaring. Reversing the arrow negates every response.
- `15:16.042` The Borsuk–Ulam theorem says that when there are fewer rows than input coordinates, all those responses must vanish together somewhere.
- `15:25.750` So the three errors are one tenth, four tenths, and one. Making the hypernetwork larger leaves that last number exactly where it is.
- `15:35.292` Give the output model one row for each input coordinate. Multiply the projection matrix by the square root of our estimate, after applying the cap.
- `15:45.042` Now the last error drops to four tenths. To get down to one tenth, we also need to raise the cap to at least point nine.
- `15:52.250` Here’s another way. Ask for the matrix directly, and evaluate the quadratic form. We can even keep the same rank limit.
- `16:00.083` At rank one, both formats express the same functions. Only the factored format forces the hypernetwork to choose an orientation for each line.
- `16:09.542` The same obstruction applies when generating both factors of a low-rank update for this entire family of projections.
- `16:16.167` A finite list of prompts, or a prompt that tells you which way the arrow points, changes the problem.

## 9. What an average can hide

- `16:23.042` How small can we make the average error? Take a single square in three dimensions. Set the gain to one and remove all measurement noise.
- `16:31.542` Pick a direction uniformly on the sphere. For each direction, test the worst input. Then average those errors over directions.
- `16:40.208` Here’s a continuous hypernetwork. Take the first row of the projection matrix and normalize it, with a small floor on the divisor.
- `16:47.625` It’s exact outside a thin band around the equator. As we lower the floor, the band shrinks. The error right on the equator stays at one.
- `16:55.792` Set the floor to point zero one. Only one percent of directions give any error at all.
- `17:01.417` Test a hundred independent directions. There’s about a thirty-seven percent chance that every single test comes back perfect.
- `17:08.667` One deliberate test on the equator finds the full error. That’s where this particular hypernetwork fails.
- `17:16.000` How thin can the bad region get? Limit how fast the generated weights can move as the matrix changes. Call that limit L.
- `17:24.125` Near a zero, the responses need room to grow. On every spherical slice of the right dimension, that leaves a patch of large error.
- `17:32.542` Average over those slices. For fixed dimension and width below the threshold, the number of rows gives the exponent in this power law.
- `17:42.000` So a low average can coexist with a full unit of worst-case error. It matters which of those two promises you’re making.

## 10. A probe needed for copying can be discarded for editing

- `17:50.750` An edit can let us drop a probe entirely. Think back to the two routes around the lower right square.
- `17:57.125` Here’s a subject model defined on two line segments. The value at each tip tells us one number. Call them u and v.
- `18:04.500` Hide the first tip. We can’t tell whether its value is zero or one. Copying now costs at least half a unit of error.
- `18:11.875` But suppose we’re asked to set that first value to a half, and keep the second response intact. Why measure the number we’re replacing?
- `18:19.167` In this output model, the first weight scales both inputs. To keep the second response fixed, we have to adjust the second weight too.
- `18:27.625` So we can throw away one measurement, even though the edit may change both weights.
- `18:32.167` Now give the subject model a term that multiplies the two numbers together. Copying has to carry uncertainty in both through that product.
- `18:39.500` Give each reading a possible error of one tenth. At the same reported values, both true numbers could be point eight, or both could be one.
- `18:50.917` On the all-ones input with zero offset, the two answers are three point two four and four. Half that gap is point three eight.
- `19:00.167` Taking the midpoint of each coefficient’s range achieves that bound. For the edit, fix the first number at a half. Only the second is uncertain.
- `19:10.083` Now the best error is point one five. The first probe can still go away. Those are exact worst-case errors for this model.

## 11. Relation to earlier work and scope

- `19:19.667` Which parts of this argument come from earlier work? Optimal recovery asks what the readings alone determine. Approximation theory has long studied continuous parameter choice.
- `19:30.625` Deep operator networks already turn samples into coefficients. HyperDeepONet reads those coefficients as final-layer weights and extends that idea to deeper layers.
- `19:41.375` Earlier work on matrix approximation gives the linear sizing formula. The sphere argument explains why a continuous nonlinear code can’t do better.
- `19:50.625` Robert Jenkinson Alvarez proved an earlier result about transmitting projections. The threshold for the number of rows without noise follows from his theorem.
- `19:59.542` The finite mixture criterion asks a different question. Which output architectures let us turn everything the readings tell us into weights?
- `20:08.125` These are limits on what’s possible. How much data we need, and whether training finds the weights, are separate questions.

## 12. What a guarantee requires

- `20:16.083` Before you train a larger hypernetwork, find the two subject models your probes have the hardest time telling apart.
- `20:23.542` Can one answer serve both? Can the output model express it? Can the hypernetwork choose the weights continuously across the family?
- `20:32.750` For a whole family of output models, there’s one test to remember. Can we continuously generate every blend of every finite list, to any accuracy?
- `20:42.500` On the circle, we knew every answer from the start. What finally let the square close? One more row in the output model.
