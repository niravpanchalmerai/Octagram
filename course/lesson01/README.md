# Lesson 1: why a robot policy starts from noise

**You will write** the four functions in [flow.py](flow.py). They are the whole of flow matching, and the same four
functions drive the full action expert later.

## The problem

A block sits in front of Maven, within reach of both hands. In half the demonstrations the left arm goes; in the other
half the right arm goes. Nothing in the observation says which.

The obvious approach is regression: predict the chunk, penalise the squared error. The prediction with the smallest
expected squared error is the *average* of the possible answers. Here that is "both arms go halfway", which nobody
demonstrated and which reaches nothing. Real demonstrations are full of choices like this: which hand, which side of
the cup, whether to pause first.

## The idea

Don't predict the answer. Learn how to *move a random guess towards a real answer*.

An **action chunk** is one training example, `x`, of shape `[16 steps, 16 joints]`. Draw noise `ε` of the same shape
and connect the two with a straight line, using a number `τ` between 0 and 1:

    x_τ = τ·ε + (1 − τ)·x          τ = 0 is the real chunk, τ = 1 is pure noise

Walk along that line at constant speed and your velocity is

    u = d(x_τ)/dτ = ε − x

The network sees `x_τ`, `τ` and the observation, and learns to output `u` with a plain squared error. To act, draw
noise, ask for the velocity, take a small step, and repeat about 10 times until τ reaches 0.

**Why doesn't this average too?** It does, but in a harmless place. At τ = 1 the input is pure noise, so the best
velocity really does point at the average of all demonstrations. After one step the sample leans slightly left or
right, and now the input itself says which demonstrations it could have come from. The averaging narrows at every step
until one choice is left. The random draw makes the choice that the network could not.

## Do this

From the `course` folder:

1. Fill in TODO 1 to 4 in `flow.py`. Each is one to four lines.
2. `uv run python lesson01/test_flow.py` until all six tests pass.
3. **Before step 4, write down three predictions:** where will the regression hands stop? How well will flow do with
   only 1 sampling step? With 50 instead of 10?
4. `uv run python lesson01/run.py` (about a minute). Look at the table and the picture in `lesson01/out/`.

Stuck for more than 20 minutes? [solution.py](solution.py) has the answers, and `--solution` runs either script on it.
[expected.png](expected.png) is what the picture should look like.

## Then answer these in your own words

1. One-step flow scores about the same as regression. Why must it?
2. Regression's training loss heads towards 0 while its validation loss climbs from 0.52 to 0.84. The coin flip cannot
   be predicted, so what did the network learn? (Hint: the 14 starting joint angles differ slightly in every demo.)
   What would have gone wrong if we had only watched the training loss?
3. The flow loss levels off around 0.13, not 0. Is the model bad? What would the loss be for a *perfect* model?
4. `sample_tau` favours the noisy end. Which decision gets made there?
5. Break it on purpose: flip the sign in `euler_sample`, or swap the time convention in `training_pair` only. Which
   test catches each one?

## What this does not show

There is no physics, camera or language here, and "arrives" means within 3 cm, not a grasp. The network is a plain MLP.
Lesson 2 replaces it with a transformer and lesson 3 adds a real simulator.

**Read next (optional):** [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747), sections 1 to 4,
and [π0](https://arxiv.org/abs/2410.24164), section IV.
