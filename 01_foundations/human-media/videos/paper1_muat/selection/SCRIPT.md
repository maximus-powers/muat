# From Observations to Weights

*The Cost of Continuous Weight Selection* · MUAT Paper 1

## 1. A decoder that knows the answer

- `00:00.000` Suppose I give you a model, and you can already predict every answer it will ever give.
- `00:06.458` Can you write down the weights for a second model that behaves exactly the same way?
- `00:11.875` For one model, yes. Now try writing one continuous program that does it for a whole family.
- `00:18.583` Here’s the family. Pick a direction on the unit circle. Project an input onto that direction, and square the result.
- `00:26.417` Flip the arrow. The projection changes sign, and the square stays exactly the same.
- `00:32.500` I’ll give the program the entire projection matrix. It knows the line, and it can answer every question about the model’s output.
- `00:41.417` All I want back is one weight vector. Watch what happens when the arrow makes half a turn.
- `00:47.583` The matrix comes back to where it started. So the program has to return the same vector at both ends.
- `00:54.417` Take the dot product of the returned vector with the moving arrow. Whatever value you start with, you finish with its negative.
- `01:02.833` If the weights vary continuously, that dot product has to pass through zero somewhere along the way.
- `01:09.750` Stop right there. Use the arrow itself as the input. The answer should be one. The generated model gives zero.
- `01:18.375` That’s as bad, in the worst case, as giving up and returning zero every time.
- `01:23.958` Now let the second model add two squares. Use the two rows of the projection matrix as the weights.
- `01:31.083` The squared responses add up to the squared length of the projection. That’s exactly the answer we wanted, all the way around.
- `01:39.708` We kept every measurement the same. We changed what the program was allowed to return.

## 2. Three errors for one task

- `01:46.208` That’s the question behind Meta Universal Approximation Theory. How much do we need to observe, and when can we turn what we know into weights?
- `01:56.333` Look at the bottom row of Figure 1. On the left, we choose weights to approximate one function.
- `02:03.000` On the right, we probe a network, tell a decoder what change we want, and ask it to produce weights for another network.
- `02:11.042` To see where this can fail, run the same thought experiment three times. Each time, ask for the smallest possible worst-case error.
- `02:20.250` First, let the decoder answer freely. If two tasks look identical to it, how far apart can their answers be?
- `02:28.417` Next, require actual weights for the receiving model. Every task with the same reading has to share one set of weights.
- `02:36.708` Finally, require the weights to vary continuously with the reading. Every continuous hypernetwork faces that constraint, however large we make it.
- `02:46.958` On the circle, the first two errors are zero. With one square, the third is one. With two squares, all three vanish.

## 3. The cost of generating a factor

- `02:55.333` Let’s give each of those errors a different value. Keep the line perfectly visible, and multiply the answer by an unknown gain between zero and one.
- `03:06.583` Suppose the reported gain is one half, with an uncertainty of one tenth. The true gain could be point four or point six.
- `03:15.542` Along the line, the same reading now calls for two different answers. Predicting the reported gain limits the worst error to one tenth.
- `03:25.042` Now cap the output at point six. When the correct answer is one, we’re short by at least point four.
- `03:32.000` Clipping the estimate at the cap achieves that bound. For each line separately, one weighted square is enough.
- `03:39.583` What happens if one continuous decoder has to supply the weights? Say the input has n coordinates and the receiver adds r squares, with no bias.
- `03:50.583` At full gain, evaluate all the rows on the moving arrow, before squaring. Reversing the arrow negates every response.
- `03:59.458` The Borsuk–Ulam theorem says that when there are fewer rows than input coordinates, all those responses must vanish together somewhere.
- `04:09.375` So our three best errors are one tenth, four tenths, and one. Training a bigger generator leaves that last number exactly where it is.
- `04:19.333` Give the receiver one row per input coordinate. We can use the projection matrix, scaled by the square root of the clipped gain.
- `04:28.500` Now the last error drops to four tenths. To get down to one tenth, we also need to raise the cap to at least point nine.
- `04:37.292` Here’s another way. Ask for the matrix directly, and evaluate the quadratic form. We can even keep the same rank limit.
- `04:46.042` Both formats can express exactly the same functions. Only the factored format forces the decoder to choose a direction at rank one.
- `04:55.542` The same obstruction applies when generating both factors of a low-rank update for this entire family of projections.
- `05:04.125` A finite list of prompts, or a prompt that tells you which way the arrow points, changes the problem.

## 4. What an average can hide

- `05:11.875` Would a test run catch this? Take three dimensions and one square. Measure everything exactly, and set the gain and the cap to one.
- `05:21.250` Pick a direction uniformly on the sphere. For each direction, test the worst input. Then average those errors over directions.
- `05:30.333` Here’s one continuous generator. Take the first row of the projector and normalize it, with a small floor on the divisor.
- `05:39.208` It’s exact outside a thin band around the equator. As we lower the floor, the band shrinks. The error right on the equator stays at one.
- `05:48.958` Set the floor to point zero one. Only one percent of directions give any error at all.
- `05:55.292` Test a hundred independent directions. There’s about a thirty-seven percent chance that every single test comes back perfect.
- `06:03.875` One deliberate test on the equator finds the full error. That’s where this particular generator fails.
- `06:11.083` How thin can the bad region get? Limit how fast the generated weights can move as the matrix changes. Call that limit L.
- `06:20.042` Near a forced zero, the responses need room to grow. On every spherical slice of the right dimension, that leaves a patch of large error.
- `06:30.083` Average over those slices. For fixed dimension and width below the threshold, the best mean error scales like one over L to the power r.
- `06:40.250` So a low average can coexist with a full unit of worst-case error. It matters which of those two promises you’re making.

## 5. A test before training

- `06:49.208` Let’s use this to decide whether an experiment is worth running. Suppose two tasks need outputs of zero and one.
- `06:57.583` We’ll accept a tenth of error on each. That still leaves a gap of eight tenths between the closest acceptable predictions.
- `07:05.667` Say our probe readings are only one hundredth apart. To cross that gap, the prediction needs a slope of at least eighty.
- `07:13.917` Here we’re measuring sensitivity of the final behavior to the readings. Earlier, we measured sensitivity of the weights.
- `07:22.083` Now allow each reading to move by five thousandths in either direction. The two ranges touch.
- `07:28.917` At that shared reading, even an unrestricted predictor has to miss by at least a half on one task. Stop the experiment here.
- `07:37.875` Try a second probe with readings that differ by point one one. With the same noise, a tenth of separation survives.
- `07:46.417` Now a slope of eight suffices. We can work out which probe to add before we spend anything on training.
- `07:53.625` The general test is just this. Allow the error budget at both ends. The predictor has to cover the remaining difference across the closest possible readings.
- `08:04.417` For bounded measurement boxes and maximum coordinate error, checking every pair is enough to settle the question for a free predictor.
- `08:13.500` One failing pair rules out the guarantee. Passing on your design cases only certifies those cases. You still have to check the receiver.

## 6. When continuous weights cost nothing

- `08:24.000` Here’s a receiver you can check in advance. Freeze the features, and generate just the weights of a linear output layer.
- `08:32.583` Suppose two weight settings both work at a reading, with a little room to spare. Every blend of them works there too.
- `08:40.333` For a compact family with continuous readings and targets, each choice keeps working nearby. Finitely many such neighborhoods cover the readings.
- `08:50.417` Fade between the choices where they overlap. The weights now move continuously, at arbitrarily little extra error.
- `08:58.583` Try that with the two opposite arrows from the opening. Both are perfect. Halfway between them you get the zero vector.
- `09:06.917` With a linear output layer, we can go further. Suppose finite linear combinations of features can approximate any continuous function. Assume our decoders can approximate any continuous coefficient map.
- `09:21.708` Under the paper’s compactness assumptions and maximum norm, there’s an exact test for a fixed set of probes.
- `09:29.042` Can two tasks with identical readings have targets at least twice the tolerance apart? If so, no shared answer can get strictly inside the tolerance.
- `09:40.000` If every such pair is closer, some finite bank of features and one decoder suffice. The bank may need to grow as we tighten the tolerance.

## 7. A probe needed for copying can be discarded for editing

- `09:50.458` Think back to the lower right of Figure 1. How much we need to measure depends on what we want to change.
- `09:58.000` Here’s a model defined on two line segments. The value at each tip tells us one number. Call them u and v.
- `10:06.000` Hide the first tip. We can’t tell whether its value is zero or one. Copying now costs at least half a unit of error.
- `10:14.500` But suppose we’re asked to set that first value to a half, and keep the second response intact. Why measure the number we’re replacing?
- `10:23.458` In this receiver, the first weight scales both inputs. To keep the second response fixed, we have to adjust the second weight too.
- `10:32.417` So we can throw away one measurement, even though the edit may change both weights.
- `10:38.208` Now consider the paper’s second model. It uses the product of the two numbers as well. Copying has to carry uncertainty in both through that product.
- `10:48.458` Give each reading a possible error of one tenth. At the same reported values, both true numbers could be point eight, or both could be one.
- `10:58.625` On the all-ones input with zero offset, the two answers are three point two four and four. Half that gap is point three eight.
- `11:07.667` Taking the midpoint of each coefficient’s range achieves that bound. For the edit, fix the first number at a half. Only the second is uncertain.
- `11:18.125` Now the best error is point one five. The first probe can still go away. Those are exact worst-case errors for this model.

## 8. Relation to earlier work and scope

- `11:27.750` Where does this fit? The question of what the readings alone determine comes from optimal recovery. Continuous parameter choice has a long history in approximation theory.
- `11:40.292` Operator networks already turn samples into coefficients. In HyperDeepONet, those coefficients are the final layer’s weights. The authors generate weights for deeper layers too.
- `11:53.125` The noiseless width threshold follows from an earlier theorem on transmitting projections, by Robert Jenkinson Alvarez.
- `12:01.708` What we’ve done here is hold the readings and the receiver fixed, compute all three costs together, and quantify what averaging can hide.
- `12:10.875` These are limits on what’s possible. How much data we need, and whether training finds the weights, are separate questions.

## 9. Conclusion

- `12:19.417` So before you scale up a weight generator, find the two tasks your measurements have the hardest time telling apart.
- `12:27.208` Can one answer serve both? Can the receiving model express it? Can you choose its weights continuously across the family?
- `12:35.583` On the circle, we knew every answer from the start. What made the weights work? A second square.
