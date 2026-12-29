[Computer Vision Engineer from scratch](../../../README.md) / [Transformers and multimodal models](../README.md)

# Attention: how words influence each other

The mechanism at the heart of every LLM, built one step at a time: query, key, value, causal mask, multiple heads, position and KV cache.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 170 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/06-transformers-and-multimodal-models/35-attention/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/computer-vision-engineer/attention)

## Why you need it

Read these two sentences:

- *We sat on the river **bank**.*
- *The **bank** approved the loan.*

*Bank* is spelled the same, but in the first sentence it is the side of a river and in the second a place that keeps money. You had no doubt, because you looked at the words around it: *river* on one side, *loan* on the other.

Before entering a network, each word becomes a list of numbers that sums up its meaning: its **embedding**. But on its own that is not enough. Each word has **a single vector**, always the same, which can at best be an average of the two meanings. We need something that takes that generic vector and **corrects it according to the sentence**.

That something is **attention**. Each word looks at the others, decides which ones interest it and absorbs a little of their information. It is the idea every LLM rests on: the 2017 paper that started this season is called *Attention Is All You Need*.

It works with words, but also with patches of an image, with sounds, with proteins. This is why people speak in general of **tokens**: the pieces into which what enters the network is divided. In this lesson you will see:

- the basic idea, with vectors of two numbers that you can follow in your head;
- what **query**, **key** and **value** are;
- why we divide by a square root;
- how the model is prevented from peeking at the future;
- why several "heads" are used together;
- how word order is taken into account;
- why long texts cost so much, and how to save work.

You need matrix products and the softmax.

## How it works

### The idea: a weighted mean

Let us give each word a vector of two numbers. The first says how much it is about **nature**, the second how much it is about **money**:

$$
\text{river} = [2, 0] \qquad \text{bank} = [1, 1] \qquad \text{loan} = [0, 2]
$$

*bank* is in the middle, because on its own it is ambiguous. Now take the pair *river bank* and do three steps.

**1. How similar are they?** We compute the dot product between *bank* and each word of the sentence, itself included:

$$
\text{bank} \cdot \text{river} = 1 \cdot 2 + 1 \cdot 0 = 2 \qquad \text{bank} \cdot \text{bank} = 1 \cdot 1 + 1 \cdot 1 = 2
$$

**2. Turn scores into weights.** The softmax converts them into positive numbers that add up to 1. The scores are equal, so the weights are 0.5 and 0.5.

**3. Mix.** The new vector of *bank* is the mean of the words, with those weights:

$$
0.5 \cdot [2, 0] + 0.5 \cdot [1, 1] = [1.5,\, 0.5]
$$

*bank* has moved towards nature. With *bank loan* the same calculation gives $[0.5,\, 1.5]$, and it moves towards money.

![The vector of bank moves towards river or towards loan](figures/bank.en.svg)

*Same starting word, two different vectors at the end. The meaning now depends on the sentence.*

This is attention, all of it: **compare, turn into weights, mix**. The rest of the lesson makes it more powerful.

### Query, key, value

In the example each word uses the same vector for three different jobs: to search, to be found and to give its content. That is limiting. Think of a library:

- you have in mind what you are looking for, "a book about volcanoes": that is the **query**;
- each book has a label on its spine, which is there so it can be found: that is the **key**;
- what you take home is the content of the book: that is the **value**.

The label and the content are different things, and what you are looking for is not a book. In the same way, in a sentence, the pronoun *she* **looks for** a female name; *Anna* **presents herself** as a woman's name; what gets **passed** to *she* is everything known about Anna.

So from each token we derive three vectors, multiplying its embedding by three matrices. If $X$ is the table with one token per row:

$$
Q = X W_q \qquad K = X W_k \qquad V = X W_v
$$

$W_q$, $W_k$ and $W_v$ are **weights**: they start random and are learned in training. It is the model that finds out what is worth looking for and what is worth offering.

![From tokens we get queries, keys and values, then scores, weights and the mean](figures/qkv.en.svg)

*Queries and keys decide how much weight each token gets. Values are what gets mixed.*

### The complete formula

With matrices, all tokens are processed together. The product $QK^\top$ contains the dot product of every query with every key: with $n$ tokens it is an $n \times n$ table. The most famous formula in deep learning is this one:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
$$

Let us read it from the inside out:

| Piece | Size | What it does |
|---|---|---|
| $QK^\top$ | $n \times n$ | compares every token with every other |
| $/ \sqrt{d_k}$ | $n \times n$ | keeps the scores at a reasonable size |
| softmax | $n \times n$ | turns each **row** into weights that add up to 1 |
| $\cdot\, V$ | $n \times d_k$ | for each token, a weighted mean of the values |

$d_k$ is the length of the query and key vectors. The only thing left to explain is that square root.

### Why we divide by the square root of d

A dot product adds up as many terms as there are numbers in the vector. The longer the vector, the further from zero the sum can go. From the lesson on statistics: adding $d$ independent numbers with variance 1, the variance becomes $d$ and the standard deviation $\sqrt{d}$. With vectors of 512 numbers the scores typically swing around $\pm 23$.

The softmax uses the exponential, and with numbers that large it overreacts: a score that beats another by 10 gets a weight $e^{10} \approx 22{,}000$ times larger. All the weight goes to a single token.

![Weights with and without dividing by the square root of d](figures/saturation.en.svg)

*Same vectors. On the left one token takes everything, on the right each has its share.*

Why is that bad? When the softmax is so sharp, its gradient is almost zero: nudging the weights changes nothing, and the network no longer knows in which direction to correct itself. Dividing by $\sqrt{d_k}$ brings the standard deviation back to 1, whatever the length of the vectors.

### The causal mask: no peeking

A language model learns to predict the next word. If during training we show it the whole sentence, the attention of each word can also look at the one **after** it, that is, at the answer. It would be like taking an exam with the solutions on the desk.

The remedy is simple: before the softmax, put $-\infty$ in all the scores that involve future tokens. Since $e^{-\infty} = 0$, their weight becomes zero, and the other weights still add up to 1.

![Attention weights without and with the causal mask](figures/mask.en.svg)

*Each row is a token that looks, each column a token being looked at. With the mask the first word can only look at itself. (These are the weights of an untrained model.)*

It is called the **causal mask**, because the future cannot influence the past. It also has a huge advantage: in a single pass the model makes a valid prediction for **every** position. A sentence of 1,000 tokens is worth 1,000 exercises.

Not all models use it. Those that create embeddings, for example, read the text in both directions: they have nothing to guess, so there is nothing to hide.

### Many heads instead of one

In a sentence many different relations hold at once: the verb with its subject, the adjective with its noun, the pronoun with the person. A single attention produces a single set of weights, and would have to accommodate them all.

The solution is to run **several attentions in parallel**, called *heads*. To avoid raising the cost, the vector is divided: 32 numbers with 4 heads means 4 attentions working on 8 numbers each.

![A vector of 32 numbers divided among four heads](figures/heads.en.svg)

*Each head works on its own piece, with its own weights. At the end the results are lined up again and a last matrix mixes them.*

Nobody assigns the tasks: they specialise by themselves during training. Looking inside a trained model you find some that have learned to look up the right answer in the sentence.

### What about word order?

There is a problem you may have noticed. Scores depend only on the **vectors**, not on where they are. For attention "the dog bites the man" and "the man bites the dog" contain the same words and therefore, without further measures, the same information.

Position has to be added separately. There are two main ways.

**Adding a position vector.** Besides the table of token embeddings you learn a second one, with a vector for position 0, one for position 1 and so on. You add them up. It is the simplest method, used by BERT and by the first GPTs. The flaw is that beyond the last position in the table the model does not know what to do.

**Rotating queries and keys: RoPE.** This is the method used by most recent LLMs (*rotary position embedding*). The numbers of the vector are taken in pairs, each pair is an arrow on a plane, and it is rotated by an angle proportional to its position.

![Rotating query and key, the angle between them depends only on the distance](figures/rope.en.svg)

*On the left the tokens are at positions 5 and 2, on the right at 9 and 6. In both cases the distance is 3.*

The dot product depends on the angle **between** the two arrows. If both rotate, what is left is the difference between the two positions. For a pair rotating at speed $\theta$:

$$
\text{added angle} = \theta \cdot (\text{pos}_q - \text{pos}_k)
$$

It is exactly what language needs: "the adjective comes right before the noun" holds at the top of page 1 as much as on page 40. Different pairs rotate at different speeds, like the hands of a clock: the fast ones tell nearby words apart, the slow ones give a sense of the overall distance.

### What it costs

Every token is compared with every other. With $n$ tokens the scores are

$$
n \times n = n^2
$$

With 1,000 tokens that is a million, with 100,000 tokens **ten billion**, for every head of every layer. Doubling the text quadruples the work. It is one of the reasons why long contexts are expensive.

During generation, however, a lot can be saved. The model produces one token at a time and, thanks to the causal mask, adding one changes nothing for the previous ones: their keys and values remain valid. You just have to keep them.

![Work needed to generate the sixth token, without and with a KV cache](figures/cache.en.svg)

*Without a cache the whole table is recomputed at every token. With the cache only the last row is needed.*

This memory is called the **KV cache**. It saves calculations and takes up space in return: on a server with many users it is often what fills the GPU's memory, more than the model's weights.

## Build it

Let us write attention in NumPy, starting from the *bank* example and arriving at the version used in real models.

### Step 1: redo the hand calculation

`X @ X.T` computes in one go all the dot products between the words of the sentence. The `softmax` is the one from the lesson on logarithms: it subtracts the maximum to avoid enormous numbers.

```python
import numpy as np

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

#                    nature money
words = {"river": [2.0, 0.0], "bank": [1.0, 1.0], "loan": [0.0, 2.0]}

for sentence in ("river bank", "bank loan"):
    X = np.array([words[w] for w in sentence.split()])
    weights = softmax(X @ X.T)                       # how much each word looks at the others
    mixed = weights @ X                              # weighted average of the vectors
    i = sentence.split().index("bank")
    print(f"{sentence!r}: weights of 'bank' {weights[i].round(2)}, new vector {mixed[i].round(2)}")
```
```text
'river bank': weights of 'bank' [0.5 0.5], new vector [1.5 0.5]
'bank loan': weights of 'bank' [0.5 0.5], new vector [0.5 1.5]
```

The same numbers as by hand. Next to *river* the vector of *bank* becomes [1.5, 0.5], next to *loan* it becomes [0.5, 1.5].

### Step 2: query, key and value

Now the three weight matrices. We do not have a trained model yet, so we fill them with random numbers: the results will not mean anything, but we can check that calculations and sizes add up. Four tokens, 8 numbers each, queries and keys of 4.

```python
rng = np.random.default_rng(0)
n, d, dk = 4, 8, 4                                   # 4 tokens, 8 numbers each, queries of 4
X = rng.normal(size=(n, d))
Wq, Wk, Wv = (rng.normal(0, d ** -0.5, (d, dk)) for _ in range(3))

Q, K, V = X @ Wq, X @ Wk, X @ Wv
scores = Q @ K.T / np.sqrt(dk)
weights = softmax(scores)
out = weights @ V
print("Q", Q.shape, " scores", scores.shape, " out", out.shape)
print("weights, one row per token:\n", weights.round(2))
print("each row adds up to", weights.sum(axis=1).round(6))
```
```text
Q (4, 4)  scores (4, 4)  out (4, 4)
weights, one row per token:
 [[0.28 0.24 0.28 0.2 ]
 [0.21 0.14 0.29 0.36]
 [0.4  0.13 0.3  0.17]
 [0.19 0.27 0.24 0.3 ]]
each row adds up to [1. 1. 1. 1.]
```

`scores` is 4×4: every token against every token. Read the table of weights **by rows**: the first row says that the first token takes 28% from itself, 24% from the second, 28% from the third and 20% from the fourth. Each row adds up to 1, the columns do not: a token may interest everyone or no one.

### Step 3: the effect of the square root

Let us check the claim about the square root of $d$. We compare a random query with ten random keys, repeat 2,000 times, and look at two things: how spread out the scores are, and how much the most important token weighs on average.

```python
for d_model in (4, 64, 1024):
    q, k = rng.normal(size=(2000, d_model)), rng.normal(size=(2000, 10, d_model))
    raw = np.einsum("nd,nkd->nk", q, k)              # one query against ten keys, 2,000 times
    top = lambda s: softmax(s).max(axis=1).mean()
    print(f"d = {d_model:4d}   spread of the scores {raw.std():5.1f}   "
          f"largest weight {top(raw):.2f}, after dividing {top(raw / np.sqrt(d_model)):.2f}")
```
```text
d =    4   spread of the scores   2.0   largest weight 0.49, after dividing 0.30
d =   64   spread of the scores   8.0   largest weight 0.86, after dividing 0.32
d = 1024   spread of the scores  32.0   largest weight 0.97, after dividing 0.32
```

The spread is 2, 8 and 32: exactly $\sqrt{4}$, $\sqrt{64}$ and $\sqrt{1024}$. Without dividing, with vectors of 1,024 numbers the strongest token takes on average 97% of the weight, even though everything is random and no token deserves it. With the division it stays around 30%, whatever the size.

### Step 4: hide the future

`np.triu(..., k=1)` creates a table that is `True` above the diagonal, that is, where the column (the token being looked at) comes after the row (the token that looks). In those cells we put $-\infty$.

```python
hidden = np.triu(np.ones((n, n), bool), k=1)         # True above the diagonal: the future
masked = np.where(hidden, -np.inf, scores)
print(softmax(masked).round(2))
```
```text
[[1.   0.   0.   0.  ]
 [0.61 0.39 0.   0.  ]
 [0.48 0.16 0.36 0.  ]
 [0.19 0.27 0.24 0.3 ]]
```

The first token can only look at itself, so its weight is 1. The second splits its attention between two, and so on. The last row is the same as before: the last token could already see everything.

### Step 5: several heads together

Let us put everything into a class. The delicate part is `split`, which takes a vector of 32 numbers and rearranges it into 4 heads of 8. `reshape` cuts the vector into pieces, `transpose(1, 0, 2)` brings the heads to the front, so that the matrix product works on each one separately.

At the end we do a check worth more than many explanations: we change the last token and see whether the output of the previous ones changes. With a correct mask it must not.

```python
class MultiHeadAttention:
    def __init__(self, d, heads, rng):
        assert d % heads == 0
        self.heads, self.dk = heads, d // heads
        self.Wq, self.Wk, self.Wv, self.Wo = (rng.normal(0, d ** -0.5, (d, d)) for _ in range(4))

    def split(self, x):                              # (n, d) -> (heads, n, dk)
        return x.reshape(len(x), self.heads, self.dk).transpose(1, 0, 2)

    def __call__(self, x):
        q, k, v = (self.split(x @ W) for W in (self.Wq, self.Wk, self.Wv))
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(self.dk)               # (heads, n, n)
        future = np.triu(np.ones((len(x), len(x)), bool), k=1)
        weights = softmax(np.where(future, -np.inf, scores))
        joined = (weights @ v).transpose(1, 0, 2).reshape(x.shape)         # heads side by side
        return joined @ self.Wo, weights

attention = MultiHeadAttention(d=32, heads=4, rng=rng)
x = rng.normal(size=(6, 32))                         # 6 tokens of 32 numbers
out, w = attention(x)
print("output", out.shape, " weights", w.shape)

changed = x.copy()
changed[5] += 10                                     # tamper with the last token
out2, _ = attention(changed)
print("first five unchanged:", np.allclose(out[:5], out2[:5]))
print("last one changed:    ", not np.allclose(out[5], out2[5]))
```
```text
output (6, 32)  weights (4, 6, 6)
first five unchanged: True
last one changed:     True
```

The output has the same shape as the input, (6, 32): six tokens went in and six came out, each enriched by the context. This matters, because it lets us stack attentions one after the other. The weights are (4, 6, 6): one 6×6 table per head.

The check passes. Keep this trick of "tampering with the future": it is the fastest way to discover a wrong mask.

### Step 6: position

First we confirm the problem: removing the mask and reversing the order of the words, the results are the same, just in reverse order. Then we write RoPE. `rotate` splits the vector in half and uses the two halves as coordinates of many arrows, each one rotated with the rotation formula from linear algebra.

```python
def rotate(x, positions, base=10000.0):
    half = x.shape[-1] // 2
    speed = base ** (-np.arange(half) / half)        # the first pairs turn fast, the last slowly
    angle = positions[:, None] * speed
    a, b = x[:, :half], x[:, half:]
    return np.concatenate([a * np.cos(angle) - b * np.sin(angle),
                           a * np.sin(angle) + b * np.cos(angle)], axis=1)

no_mask = lambda x: softmax(x @ x.T) @ x
x = rng.normal(size=(3, 8))
print("same result with the words reversed:", np.allclose(no_mask(x)[::-1], no_mask(x[::-1])))

q, k = rng.normal(size=(1, 8)), rng.normal(size=(1, 8))
for pq, pk in ((5, 2), (105, 102), (5, 4)):
    score = (rotate(q, np.array([pq])) @ rotate(k, np.array([pk])).T).item()
    print(f"query at {pq:3d}, key at {pk:3d}: score {score:.4f}")
```
```text
same result with the words reversed: True
query at   5, key at   2: score 0.4103
query at 105, key at 102: score 0.4103
query at   5, key at   4: score -0.5601
```

With the query at 5 and the key at 2 the score is 0.4103; at 105 and 102 it is **identical**, because the distance is still 3. With the key at 4 it changes: now the distance is 1. So the model can learn rules such as "look at the word just before", and apply them anywhere in the text.

Run it: `python learn.py run 35`.

## In production

### In PyTorch it is one line

In real projects nobody writes attention by hand. PyTorch has a function that picks by itself the fastest implementation for your card (the best known is called FlashAttention):

```python
import torch.nn.functional as F

out = F.scaled_dot_product_attention(q, k, v, is_causal=True)   # q, k, v: (batch, heads, tokens, dk)
```

It does exactly what you wrote, square root and mask included. You can use it to double-check your own code.

### How much memory the KV cache takes

For every token generated, one key and one value are kept, in every layer:

$$
\text{memory} = 2 \cdot \text{layers} \cdot \text{heads} \cdot d_k \cdot \text{tokens} \cdot \text{bytes}
$$

A model with 32 layers, 32 heads of 128 numbers, in 16-bit precision (2 bytes), with 8,000 tokens of context takes $2 \cdot 32 \cdot 32 \cdot 128 \cdot 8{,}000 \cdot 2 \approx 4.2$ GB. For **one** conversation. With twenty users at once the cache weighs more than the model.

That is why recent LLMs make groups of heads share keys and values:

| Variant | How it works | Cache |
|---|---|---|
| **Multi-head** (MHA) | each query head has its own keys and values | 100% |
| **Grouped-query** (GQA) | for example 32 query heads and 8 for keys and values | 25% |
| **Multi-query** (MQA) | a single set of keys and values for all | about 3% |

GQA is the most common choice today: it loses very little quality and divides the cache by four.

### Reusing the start of the prompt

If a hundred requests start with the same instructions, the keys and values of that part are identical. Many providers keep them between one request and the next: it is called **prompt caching**, and it makes input much cheaper. It works only if the beginning is the same **token by token**. So put the fixed parts first and those that change, such as the user's question, last. We will come back to this when we talk about costs.

## Where it breaks

**A mask shifted by one position.** If you write `k=0` instead of `k=1`, a token cannot even see itself, and the first row is all $-\infty$: the softmax returns `nan`. With `k=2` something worse happens: each token sees the next one. The loss drops beautifully, and the generated text makes no sense. If a loss looks too good, tamper with the future and check.

**Padding that is not hidden.** To put sentences of different lengths in the same batch you add empty tokens. If you do not mask them they take a share of the weights, and the result of one sentence depends on how long the **others** are.

**Softmax over the wrong dimension.** Weights must add up to 1 along the rows, that is over the keys (`axis=-1`). Over the columns the code still runs, and the model learns badly.

**`reshape` without `transpose`.** If you go from (n, 32) to (4, n, 8) with a single `reshape`, numbers from different tokens get mixed. The sizes are right, the content is not. The correct order is first `reshape(n, 4, 8)`, then swapping the axes.

**Using the weights as an explanation.** It is tempting to say "the model answered like this because it looked at this word". Weights say where information flowed at one point of the network, not the reason for the answer. They are a clue, not proof.

**Filling the context because there is room.** A context of 200,000 tokens is not free: it costs, it slows things down, and information in the middle of a very long text is often neglected. Few right tokens are better.

## Key terms

| Term | What it means |
|---|---|
| **Attention** | the mechanism by which each token gathers information from the others, with a weighted mean |
| **Self-attention** | attention among the tokens of the same text |
| **Query** | the vector saying what a token is looking for |
| **Key** | the vector by which a token lets itself be found |
| **Value** | the information a token passes to whoever looks at it |
| **Attention weights** | numbers between 0 and 1, adding up to 1 for each token that looks |
| **Causal mask** | the block that prevents looking at future tokens |
| **Head** | one of the attentions working in parallel, each on a part of the vector |
| **RoPE** | *rotary position embedding*: marks position by rotating queries and keys |
| **KV cache** | the memory that keeps the keys and values of tokens already processed |
| **GQA** | *grouped-query attention*: several query heads share the same keys and values |
| **Transformer** | the architecture made of blocks with attention and a feed-forward network: you build it in the next lesson |

## Exercise: The KV cache

A model that writes one token at a time, if programmed naively, recomputes the attention of the whole text from the beginning at every word. With the KV cache the work already done is kept.

Start with causal attention with a single head, as in the lesson. Then write `CachedAttention`: each call to `step` receives only the **new** tokens, computes their keys and values, adds them to those already kept and returns the output of the new tokens. The result must match the one computed all at once.

There is one delicate case. At the beginning the prompt arrives in one go, so there can be more than one new token: even among themselves, none may see those that come after it.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 35
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

**1. By hand.** Take *river* = [2, 0], *bank* = [1, 1] and *loan* = [0, 2]. In the sentence "river bank loan", what does the new vector of *bank* become? And that of *river*?
*Hint:* for *river* the three scores are 4, 2 and 0. Use the softmax from Step 1 to turn them into weights.

**2. Break the mask.** In Step 5 change `k=1` to `k=2` and run the check on the future again. What does it print? And with `k=0`?
*Hint:* look at the weights too, not just at the result of the comparison.

**3. What context costs.** Compute the KV cache of a model with 28 layers, 16 heads of 128 numbers, at 16 bits, with 4,000 and with 32,000 tokens. Then redo it with GQA and 4 heads for keys and values.
*Hint:* use the formula, changing only the number of heads.

**4. Write the KV cache.** Add to the class of Step 5 a method that receives one token at a time and reuses the keys and values already computed. It is also this lesson's exercise with tests.
*Hint:* the last row of the scores is `q_new @ K_all.T`. One token at a time you need no mask: the future does not exist yet.

**Done when** the output computed one token at a time matches the one computed on the whole sequence, apart from rounding differences (`np.allclose`).

## Check your understanding

**1. What does attention produce for each token?**

- **A.** A weighted mean of the values of the tokens it can see
- **B.** The most likely token after it
- **C.** A number saying how important the token is

<details>
<summary>Answer</summary>

**A.** The weights come from comparing the token's query with everyone's keys. Those weights are then used to average the values.

</details>

**2. Why are the scores divided by the square root of d?**

- **A.** To save memory
- **B.** Because with long vectors they get large, and the softmax gives all the weight to one token
- **C.** To make the weights add up to 1

<details>
<summary>Answer</summary>

**B.** Such a sharp softmax has gradients close to zero, and the model stops learning. Making the weights add up to 1 is already the softmax's job.

</details>

**3. What is the causal mask for?**

- **A.** Preventing each token from seeing the ones after it
- **B.** Hiding rude words
- **C.** Ignoring the oldest tokens

<details>
<summary>Answer</summary>

**A.** A model that must predict the next word cannot have it in front of its eyes, otherwise it would copy the answer.

</details>

**4. You double the length of the text. How many attention scores are needed?**

- **A.** Twice as many
- **B.** The same number
- **C.** Four times as many

<details>
<summary>Answer</summary>

**C.** Every token is compared with every other, so there are n × n scores.

</details>

**5. Without position information, and without a mask, what does attention see in a sentence?**

- **A.** Only the first word
- **B.** A set of words with no order
- **C.** The words in reverse order

<details>
<summary>Answer</summary>

**B.** Scores depend only on the vectors, not on where they are. That is why position has to be added, for example with RoPE.

</details>

## Go deeper

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Jay Alammar: The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- [3Blue1Brown: Attention in transformers, step by step](https://www.3blue1brown.com/lessons/attention)

---

[← 34. Visual odometry and SLAM: knowing where you are without GPS](../../05-actions-3d-and-robots/34-visual-odometry-slam/README.md) &nbsp;·&nbsp; [36. Vision Transformer: reading a photo like a sentence →](../36-vision-transformer/README.md)
