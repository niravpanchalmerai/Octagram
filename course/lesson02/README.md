# Lesson 2: a transformer action head

**You will write** the five pieces in [head.py](head.py). Your `flow.py` from lesson 1 is reused unchanged: same data,
same loss, same sampler. Only the network changes.

## The problem

Lesson 1's network (an MLP) receives one long list of 339 numbers: block, joints, noisy chunk, time. Nothing tells it
that number 40 and number 56 are the same joint one step apart. It has to discover all structure by itself, and it does
so badly: its loss is about twice the best possible, and its motions shake by 2 cm.

It also can't grow. Later we add 64 image tokens per camera, words and joint states, in varying amounts. An MLP needs a
fixed-length input. A transformer takes a *sequence*.

## The idea

**Tokens.** Cut the input into meaningful pieces and turn each into a vector of the same width:

    [ block | state | step 1 | step 2 | ... | step 16 ]        18 tokens, 192 numbers each

**Attention** lets tokens exchange information. Every token makes three vectors:

| Vector | Plain meaning | Example: action step 9 |
|---|---|---|
| query `q` | what am I looking for? | "where is the block, and what are steps 8 and 10 doing?" |
| key `k` | what do I have to offer? | the block token's: "a position" |
| value `v` | what I hand over if you pick me | the position itself |

Compare one query with every key (dot product), turn the scores into weights that add up to 1 (softmax), and take that
weighted mix of the values:

    attention(q, k, v) = softmax( q·kᵀ / √w ) · v

- **Why divide by √w?** Dot products of longer vectors are larger. Large scores make softmax pick one winner and ignore
  the rest, and then almost no gradient flows. Dividing keeps the scores at a sensible size.
- **Why several heads?** One head gives one set of weights. Six heads can look for six different things at once.

**A block** is attention (tokens talk), then a small MLP (each token thinks alone). Both *add* to what was there, so
information and gradients have a straight path through every layer.

**The mask** says who may look at whom:

                     looks at:  prefix   actions
    prefix (block, state)         yes      NO
    actions                       yes      yes

The prefix is the same at all 10 sampling steps, and only the noisy actions change. If the prefix can't see the actions,
its result can be computed once and reused 10 times. That matters in lesson 7, when the prefix is a 1.7B language model.
One `True` in the wrong corner breaks this silently, so there is a test for it.

**Positions.** Attention does not know the order of its inputs. A learned vector per step tells step 3 it is step 3.

**Time.** The network should know how noisy its input is. One number is a weak signal, so we describe τ with 96 sines
and 96 cosines, slow and fast, like the hour, minute and second hands of a clock.

## Do this

From the `course` folder:

1. Fill in TODO 2, then 1, 3, 4 and 5 in `head.py`. (The mask comes first because the model is built with it.)
2. After each one, run `uv run python lesson02/test_head.py`. Test names start with the number of their TODO.
3. **Before step 4, write down your guess:** which hurts more, removing the positions or removing the time?
4. When all eight pass, run these (one to two minutes each):

       uv run python lesson02/run.py
       uv run python lesson02/run.py --without positions
       uv run python lesson02/run.py --without time

Stuck for more than 30 minutes on one TODO? Ask, or look at that one function in [solution.py](solution.py).

The table includes a **perfect model**. We wrote the demonstrator, so we know both possible answers for every scene and
can compute the best possible prediction exactly. That is only possible in toy problems. Enjoy it while it lasts.

## Then answer these in your own words

1. In `scores.softmax(...)`, which dimension, and what would the other one mean?
2. The prefix must not see the actions. Why may action step 3 see action step 10, which lies in the future?
3. Without positions the model fails. The noisy chunk still differs from step to step, so why isn't that enough?
4. Without time the model gets slightly worse but still works. Where else could it be reading the noise level from?
5. Which parts would you change to feed in 64 image tokens? Which would stay exactly as they are?

## What this does not show

Still no physics, cameras or language, and "arrives" still means within 3 cm. The two networks have a similar number of
weights (1.64M and 1.90M), but the transformer takes about five times longer to train per step. Both comparisons use one
simple task; they show that structure helps here, not that a transformer always wins.

This is the plain version. π0-style models put the time in beside each action token, as we do; DiT and GR00T use it to
rescale every layer instead. We meet that second way in lesson 9.

**Read next (optional):** [Attention Is All You Need](https://arxiv.org/abs/1706.03762), section 3.
