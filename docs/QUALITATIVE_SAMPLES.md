# Full 24-Sample Qualitative Generation Archive (`1.1B` Deterministic Greedy, `T=0`)

Complete unedited output pool accompanying [`README.md`](../README.md) / [`README_zh.md`](../README_zh.md) (raw JSON: [`benchmarks/raw_v3/qualitative_1b_24samples.json`](../benchmarks/raw_v3/qualitative_1b_24samples.json)).

## Evaluation Protocol

- **Hardware & Precision**: `NVIDIA L4` (`bfloat16`), deterministic greedy decoding (`argmax`, `temperature = 0`, zero sampling variance).
- **Baseline**: [`TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T`](https://huggingface.co/TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T) (`1,100.05M` params, unscaled naked RoPE trained at `L = 2048`).
- **Surgical Checkpoint**: [`DracenW/TinyLlama-1.1B-EPR-Elastic`](https://huggingface.co/DracenW/TinyLlama-1.1B-EPR-Elastic) (`1,077.88M` params, `-22.17M` `Q/K` cut + `300` CPT steps / `9.83M` tokens on `FineWeb-Edu`), evaluated under both **Full KV** and **`W = 256` local-head KV eviction** (`-71.9%` KV cache at `4K`).
- **Sample Pool (`N = 24`)**: Held-out `FineWeb-Edu` (`sample-10BT`, skipping first `25,000` streamed docs) across `10` in-domain lengths (`128..1536` tokens) and `10` out-of-window lengths (`2304..3840` tokens, `64` generated tokens each, scored by teacher-forced ground-truth continuation PPL `gt_next64_ppl`), plus `4` verbatim 5-digit `Passkey` retrieval probes (`~512..3584` tokens).

## Summary Index of All 24 Samples

| # | Sample ID | Category | Prompt Tokens | Base `gt_next64_ppl` (`↓`) | EPR Full `gt_next64_ppl` (`↓`) | EPR `W=256` `gt_next64_ppl` (`↓`) | Selection Tag |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | [`in_01_L128`](#in_01_l128) | `in_domain_fineweb` | `128` | `10.64` | `13.04` | `13.04` | Archived |
| 2 | [`in_02_L128`](#in_02_l128) | `in_domain_fineweb` | `128` | `5.00` | `5.86` | `5.86` | Group 1: Base Best |
| 3 | [`in_03_L256`](#in_03_l256) | `in_domain_fineweb` | `256` | `11.93` | `17.82` | `17.69` | Archived |
| 4 | [`in_04_L256`](#in_04_l256) | `in_domain_fineweb` | `256` | `5.76` | `8.92` | `9.02` | Archived |
| 5 | [`in_05_L512`](#in_05_l512) | `in_domain_fineweb` | `512` | `13.86` | `23.73` | `28.46` | Archived |
| 6 | [`in_06_L512`](#in_06_l512) | `in_domain_fineweb` | `512` | `7.19` | `9.09` | `9.23` | Archived |
| 7 | [`in_07_L1024`](#in_07_l1024) | `in_domain_fineweb` | `1024` | `8.07` | `10.69` | `10.97` | Archived |
| 8 | [`in_08_L1024`](#in_08_l1024) | `in_domain_fineweb` | `1024` | `10.59` | `12.63` | `11.98` | Archived |
| 9 | [`in_09_L1536`](#in_09_l1536) | `in_domain_fineweb` | `1536` | `20.24` | `22.49` | `22.09` | Group 3: Blind Random #1 (seed=20260329) |
| 10 | [`in_10_L1536`](#in_10_l1536) | `in_domain_fineweb` | `1536` | `16.08` | `21.42` | `21.78` | Archived |
| 11 | [`ood_01_L2304`](#ood_01_l2304) | `out_of_window_fineweb` | `2304` | `649.82` | `14.46` | `14.84` | Archived |
| 12 | [`ood_02_L2304`](#ood_02_l2304) | `out_of_window_fineweb` | `2304` | `185.06` | `11.96` | `12.45` | Archived |
| 13 | [`ood_03_L2688`](#ood_03_l2688) | `out_of_window_fineweb` | `2688` | `24993.22` | `24.19` | `23.05` | Archived |
| 14 | [`ood_04_L2688`](#ood_04_l2688) | `out_of_window_fineweb` | `2688` | `30593.73` | `12.23` | `12.59` | Group 2: Base Worst |
| 15 | [`ood_05_L3072`](#ood_05_l3072) | `out_of_window_fineweb` | `3072` | `6992.78` | `25.58` | `24.91` | Group 2: EPR Highest FineWeb PPL |
| 16 | [`ood_06_L3072`](#ood_06_l3072) | `out_of_window_fineweb` | `3072` | `3632.92` | `14.36` | `14.96` | Archived |
| 17 | [`ood_07_L3456`](#ood_07_l3456) | `out_of_window_fineweb` | `3456` | `6212.55` | `10.76` | `11.22` | Archived |
| 18 | [`ood_08_L3456`](#ood_08_l3456) | `out_of_window_fineweb` | `3456` | `12715.74` | `5.06` | `4.91` | Group 1: EPR Best |
| 19 | [`ood_09_L3840`](#ood_09_l3840) | `out_of_window_fineweb` | `3840` | `7872.23` | `12.50` | `12.93` | Group 3: Blind Random #2 (seed=20260329) |
| 20 | [`ood_10_L3840`](#ood_10_l3840) | `out_of_window_fineweb` | `3840` | `5695.98` | `12.51` | `12.38` | Archived |
| 21 | [`passkey_01_L512`](#passkey_01_l512) | `passkey_retrieval` | `494` | Hit: `True` | Hit: `False` | Hit: `True` | Archived |
| 22 | [`passkey_02_L1024`](#passkey_02_l1024) | `passkey_retrieval` | `974` | Hit: `True` | Hit: `False` | Hit: `False` | Group 2: EPR Passkey Failure |
| 23 | [`passkey_03_L2048`](#passkey_03_l2048) | `passkey_retrieval` | `1958` | Hit: `True` | Hit: `False` | Hit: `False` | Archived |
| 24 | [`passkey_04_L3584`](#passkey_04_l3584) | `passkey_retrieval` | `3422` | Hit: `False` | Hit: `False` | Hit: `False` | Archived |

---

## Verbatim Outputs (`01` – `24`)

### `in_01_L128` (in_domain_fineweb, `128` prompt tokens)

**Prompt Tail (last ~90 tokens fed to both models):**
```text
refer to the records of births/christenings, marriages, and deaths/burials recorded by churches (also First Communions, Confirmations and conversions). At the Peace of Linz in 1645, Hungary successfully forced the ruling Habsburgs to recognize four religions: Catholicism, Lutheranism, Calvinism, and Unitarianism.
Roman
```
**Ground-Truth Reference Continuation:**
```text
Catholic: Roman Catholic parishes were first required to keep church registers in 1563 by order of the Council of Trent. Unfortunately most of Hungary was under Turkish rule at that time and was unable to comply. Only a few Franciscan registers exist from the Turkish period and these start in the
```
**`TinyLlama-1.1B` (`3T` Base · `gt_ppl = 10.64`, `distinct_4g = 0.2623`):**
```text
Catholic Churches
Roman Catholic Churches in Hungary
Roman Catholic Churches in Hungary - Churches in Hungary
Roman Catholic Churches in Hungary - Churches in Hungary - Churches in Hungary - Churches in Hungary - Churches in Hungary - Churches in
```
**`EPR-Elastic` (`1.08B` Full KV · `gt_ppl = 13.04`, `distinct_4g = 0.4918`):**
```text
Catholicism was the dominant religion in Hungary until the 18th century. The Church of England was the most popular religion in Hungary until the 18th century. The Church of England was the most popular religion in Hungary until the 18th century.
The Church of England was the
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted · `gt_ppl = 13.04`, `distinct_4g = 0.4918`):**
```text
Catholicism was the dominant religion in Hungary until the 18th century. The Church of England was the most popular religion in Hungary until the 18th century. The Church of England was the most popular religion in Hungary until the 18th century.
The Church of England was the
```

---

### `in_02_L128` (in_domain_fineweb, `128` prompt tokens) — **Group 1: Base Best**

**Prompt Tail (last ~90 tokens fed to both models):**
```text
importantly to the United States and other Asian countries in dispute with China over the South China Sea. The message for Asian countries was brutal as it was clear; that if you decide to take on China the consequences would not only be certain military defeat, but also political and economic. For the United States the message was to stay clear of inter-Asian disputes. China chose the area for confrontation rather well.
China contends
```
**Ground-Truth Reference Continuation:**
```text
that the Scarborough shoal is not included within the territorial limits of the Philippines as defined in the Treaty of Paris (1898), Treaty of Washington (1900), Convention Between the United States and Great Britain (1930), the 1935 Constitution of the
```
**`TinyLlama-1.1B` (`3T` Base · `gt_ppl = 5.0`, `distinct_4g = 0.9016`):**
```text
that the shoals are part of its territory and that the Philippines has no right to claim them. The Philippines, however, has a claim to the shoals and has been trying to assert its claim for years. The Philippines has been trying to assert its claim to the shoals since 1995 when it
```
**`EPR-Elastic` (`1.08B` Full KV · `gt_ppl = 5.86`, `distinct_4g = 0.8689`):**
```text
that the South China Sea is its territory and that it has the right to claim it as such. The Philippines, on the other hand, claims that the area is part of its territory and that it is a part of the country’s sovereignty. China claims that the area is part of its territory
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted · `gt_ppl = 5.86`, `distinct_4g = 0.8689`):**
```text
that the South China Sea is its territory and that it has the right to claim it as such. The Philippines, on the other hand, claims that the area is part of its territory and that it is a part of the country’s sovereignty. China claims that the area is part of its territory
```

---

### `in_03_L256` (in_domain_fineweb, `256` prompt tokens)

**Prompt Tail (last ~90 tokens fed to both models):**
```text
60,000 abstracts and over 50,000 full text articles (either free or charged).
"A web-based information portal developed by the South African Medical Research Council. It provides up-to-date, scientifically accurate information on the Human Immunodeficiency Virus and Acquired Immunodeficiency Syndrome (HIV/AIDS) with a specific focus on
```
**Ground-Truth Reference Continuation:**
```text
the southern African region."
The World Health Organization Regional Office for Africa (AFRO) library database on the Web. It indexes WHO/AFRO technical documents, monographs and some African medical articles. Afrolib provides full text access to most of these publications.
- AGORA :Access
```
**`TinyLlama-1.1B` (`3T` Base · `gt_ppl = 11.93`, `distinct_4g = 0.9836`):**
```text
South Africa."
- African Medical and Scientific Journal (AMSJ)
AMSJ is a peer-reviewed, open access, online journal that publishes original research articles, reviews, case reports, editorials, letters to the editor, and book reviews.
- African Medical Journal (AM
```
**`EPR-Elastic` (`1.08B` Full KV · `gt_ppl = 17.82`, `distinct_4g = 0.9344`):**
```text
South Africa."
- African Medical Journal Online (AMAI)
- AMAI is a free, open access, online, peer-reviewed, open access journal that publishes articles on all aspects of African medicine.
- African Medical Journal (AMI)
- AMIA is a non
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted · `gt_ppl = 17.69`, `distinct_4g = 0.2787`):**
```text
South Africa."
- African Medical Journal Online (AMJO)
- African Medical Journal Online (AMJO)
- African Medical Journal Online (AMJO)
- African Medical Journal (AMJO)
- African Medical Journal Online (AMJO)
- African Medical Journal (AM
```

---

### `in_04_L256` (in_domain_fineweb, `256` prompt tokens)

**Prompt Tail (last ~90 tokens fed to both models):**
```text
this case has been derived .
The notion of a piecewise linear function makes sense in several different contexts. Piecewise linear functions may be defined on n-dimensional Euclidean space, or more generally any vector space or affine space, as well as on piecewise linear manifolds, simplicial complexes, and so forth. In each case, the function may be real-valued, or it may take values from a
```
**Ground-Truth Reference Continuation:**
```text
vector space, an affine space, a piecewise-linear manifold, or a simplicial complex. (In these contexts, the term “linear” does not refer solely to linear transformations, but to more general affine linear functions.)
In dimensions higher than one, it is common to require the
```
**`TinyLlama-1.1B` (`3T` Base · `gt_ppl = 5.76`, `distinct_4g = 0.459`):**
```text
set of real numbers.
In the context of piecewise linear manifolds, the function is a map from a manifold to itself. In the context of piecewise linear manifolds, the function is a map from a manifold to itself. In the context of piecewise linear manifolds, the function is a map from
```
**`EPR-Elastic` (`1.08B` Full KV · `gt_ppl = 8.92`, `distinct_4g = 0.8689`):**
```text
set of non-negative real numbers.
The notion of a piecewise linear function is a natural generalization of the notion of a linear function.
The notion of a piecewise linear function is defined in terms of a partition of unity, and is defined by the property that the sum of the values of a partition
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted · `gt_ppl = 9.02`, `distinct_4g = 0.8689`):**
```text
set of non-negative real numbers.
The notion of a piecewise linear function is a natural generalization of the notion of a continuous function.
The notion of a piecewise linear function is defined in terms of a partition of unity, and is defined by the property that the sum of the values of a partition
```

---

### `in_05_L512` (in_domain_fineweb, `512` prompt tokens)

**Prompt Tail (last ~90 tokens fed to both models):**
```text
. She took care to hear mass every morning with great devotion before she was called upon by the duties of her station, in which she employed the whole day, with such diligence and fidelity that she seemed to be carried to them on wings, and studied when possible to anticipate them.
One anecdote relates a story of Zita giving her own food or that of her master to the poor. On one
```
**Ground-Truth Reference Continuation:**
```text
morning, Zita left her chore of baking bread to tend to someone in need. Some of the other servants ensured the Fatinelli family was aware of what happened; when they went to investigate, they claimed to have found angels in the Fatinelli kitchen, baking the bread for her.
```
**`TinyLlama-1.1B` (`3T` Base · `gt_ppl = 13.86`, `distinct_4g = 1.0`):**
```text
occasion, she was asked to give a bag of bread to a poor woman who was waiting for her master to come home. She took the bag and went to the door of the house, where she found the woman waiting. She asked her to take the bag, and she did so. The woman, who was very
```
**`EPR-Elastic` (`1.08B` Full KV · `gt_ppl = 23.73`, `distinct_4g = 0.7705`):**
```text
occasion she gave her master a piece of bread, which he ate, and on another occasion she gave him a piece of meat. She also gave him a piece of bread and a piece of cheese, and on one occasion she gave him a piece of bread and a piece of cheese. She never ate
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted · `gt_ppl = 28.46`, `distinct_4g = 1.0`):**
```text
occasion she gave her master a piece of bread, which he ate, and on another occasion she gave him a piece of meat. She was so careful to avoid giving her master any of her own food that she never ate anything but bread and water. She was a very good cook, and would often give her
```

---

### `in_06_L512` (in_domain_fineweb, `512` prompt tokens)

**Prompt Tail (last ~90 tokens fed to both models):**
```text
Man is Not Bought! and Murderers, Thieves and Blacklegs Employed by Marshall Freeman. Anticipating further trouble after a riot at the courthouse on 26 May in which a deputy marshal had been killed, Mayor Smith issued a warning to the citizens of Boston and instituted martial law to preserve order.
The spectacle of Anthony Burns' rendition made a deep and
```
**Ground-Truth Reference Continuation:**
```text
lasting impression on all who witnessed it. Other men and women in Boston that day wrote similar accounts and described feelings of anger, disgust, and sadness. Horace Howard Furness, a 20-year-old Harvard student, watched with an "excited state of mind"
```
**`TinyLlama-1.1B` (`3T` Base · `gt_ppl = 7.19`, `distinct_4g = 0.918`):**
```text
lasting impression on the public. The Boston Globe reported that "the spectacle of the negro being dragged from the courthouse, and being carried to the wharf, was a scene of horror and disgust to the people." The Boston Evening Transcript reported that "the spectacle of the
```
**`EPR-Elastic` (`1.08B` Full KV · `gt_ppl = 9.09`, `distinct_4g = 0.9836`):**
```text
lasting impression on the public. The New York Times reported that "the spectacle of the negro being carried to the court-house in a litter of chairs, and then being carried to the courthouse, was a novelty, and the spectacle was not without some effect upon the feelings of the
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted · `gt_ppl = 9.23`, `distinct_4g = 0.918`):**
```text
lasting impression on the public. The Boston Globe reported that "the spectacle of the mob, with its wild and uncontrolled fury, was a striking illustration of the power of the law." The Boston Globe reported that "the mob was not satisfied with the burning of Burns. It was
```

---

### `in_07_L1024` (in_domain_fineweb, `1024` prompt tokens)

**Prompt Tail (last ~90 tokens fed to both models):**
```text
In today’s busy world, we have a lot of demands on our time. Don't sacrifice your sleep time to get it all done. In the long run, it will end up reducing your productivity and compromising your health.
Ponce de Leon never found the fountain, but you can. Just get more Zzzzzs. What steps will you take to get a better night's sleep?
D
```
**Ground-Truth Reference Continuation:**
```text
ina Colman is a health writer and consultant. She has her MBA from Kellogg at Northwestern University and will graduate with a Master’s degree in Holistic Health Education in June 2011 from John F. Kennedy University. She founded FourQuadrantLiving.com,
```
**`TinyLlama-1.1B` (`3T` Base · `gt_ppl = 8.07`, `distinct_4g = 1.0`):**
```text
iane C. Cohen, M.D., is a board-certified family physician and a member of the American Academy of Family Physicians. She is a frequent contributor to the Huffington Post and has written for the New York Times, the Wall Street Journal, and the Washington Post. She is
```
**`EPR-Elastic` (`1.08B` Full KV · `gt_ppl = 10.69`, `distinct_4g = 0.7213`):**
```text
iet and Exercise
- Eat a healthy diet.
- Exercise regularly.
- Get plenty of sleep.
- Drink plenty of water.
- Eat a healthy diet.
- Exercise regularly.
- Get a good night’s sleep.
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted · `gt_ppl = 10.97`, `distinct_4g = 0.7213`):**
```text
iet and Exercise
- Eat a healthy diet.
- Exercise regularly.
- Get plenty of sleep.
- Drink plenty of water.
- Eat a healthy diet.
- Exercise regularly.
- Get a good night’s sleep.
```

---

### `in_08_L1024` (in_domain_fineweb, `1024` prompt tokens)

**Prompt Tail (last ~90 tokens fed to both models):**
```text
samples at various stages allowing enough time for the molecular mix to begin combining as they do during ribosome creation in cells.
Imaging this time series, the team was able to show higher concentrations of larger, more complex molecules and fewer smaller molecules as time elapsed. These results fit with the limited information that was already available about the timing of formation steps, providing further confirmation of the team's success.
Inter
```
**Ground-Truth Reference Continuation:**
```text
estingly, this work also confirmed that there are more than one possible paths in ribosome formation, a phenomenon known as parallel assembly that been suggested by prior research but never definitively confirmed.
Williamson says that with the information now at hand, they will be able to move forward with studies of which
```
**`TinyLlama-1.1B` (`3T` Base · `gt_ppl = 10.59`, `distinct_4g = 1.0`):**
```text
estingly, the team was able to identify the same molecules in the ribosome-forming process as they had previously identified in the purification process. This is a first for the team, and it suggests that the molecules are not only present in the purified samples but are also present in the rib
```
**`EPR-Elastic` (`1.08B` Full KV · `gt_ppl = 12.63`, `distinct_4g = 0.8361`):**
```text
estingly, the researchers found that the ribosome's first step in the assembly process was the formation of a "molecular factory" that produced the building blocks for ribosome assembly. The team found that the first step in this process was the formation of a "molecular factory" that
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted · `gt_ppl = 11.98`, `distinct_4g = 0.9344`):**
```text
estingly, the team found that the ribosome's first step in the process was to bind to a protein called RNA polymerase. The RNA polymerase protein is a key component of ribosome assembly, and the team found that it was the first to bind to the ribosome
```

---

### `in_09_L1536` (in_domain_fineweb, `1536` prompt tokens) — **Group 3: Blind Random #1 (seed=20260329)**

**Prompt Tail (last ~90 tokens fed to both models):**
```text
ur capacity for teshuvah is, I believe, a reflection of our neural plasticity. The limitations of our teshuvah do not reflect genetic programs, but the more basic problem of the nature of sin itself. Indeed, many of the sins listed in the "Al Chet" confessional seem to be rather subtle distortions of activities and thoughts that are positive: sinful meditations do not occur in
```
**Ground-Truth Reference Continuation:**
```text
an uncontemplative person; nor does contentiousness or scoffing arise in someone who has separated from the community; and sinful confession of the lips can only happen in someone who is moved to confession in the first place. Our problem then is to unravel the good from the evil.
```
**`TinyLlama-1.1B` (`3T` Base · `gt_ppl = 20.24`, `distinct_4g = 0.8689`):**
```text
the absence of positive thoughts, and the sinful act of stealing does not occur in the absence of positive thoughts.
The problem of sin is not a problem of the brain, but a problem of the heart. The heart is the seat of our moral and spiritual life. The heart is the seat of our t
```
**`EPR-Elastic` (`1.08B` Full KV · `gt_ppl = 22.49`, `distinct_4g = 1.0`):**
```text
a vacuum, and the sinfulness of our actions is not a result of our own actions, but of our own choices.
The most important thing about sin is that it is a choice. We can choose to sin, or we can choose to choose to be good. The choice is ours.
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted · `gt_ppl = 22.09`, `distinct_4g = 0.9836`):**
```text
the context of a sinful mind, and sinful thoughts do not occur in a sinful mind.
The most important point is that the teshuvah of the soul is not a matter of the mind, but of the heart. The heart is the organ of love, and the heart of love is the
```

---

### `in_10_L1536` (in_domain_fineweb, `1536` prompt tokens)

**Prompt Tail (last ~90 tokens fed to both models):**
```text
y.
- Leaders would be distracted.
- The work in large cities would be delayed.
- It would produce statements that would give Adventism's critics ammunition.
She counseled that denominational energy should instead be focused on training church members to teach the simple, saving truth and speaking in a simple manner on vital subjects that are easily understood. If that is the case, should we study the "
```
**Ground-Truth Reference Continuation:**
```text
daily" at all? Ellen White regretted that the people involved did not have the spiritual attitude that could enable them to study it out to a proper conclusion. When she cautioned against making it an issue, she qualified the statments by "now," "at this time," etc. In other words
```
**`TinyLlama-1.1B` (`3T` Base · `gt_ppl = 16.08`, `distinct_4g = 0.7377`):**
```text
daily" in the light of the Early Writings statement?
The Early Writings statement is a good starting point for understanding the "daily." It is a good starting point for understanding Ellen White's writings. It is a good starting point for understanding Ellen White's teachings. It is a
```
**`EPR-Elastic` (`1.08B` Full KV · `gt_ppl = 21.42`, `distinct_4g = 0.3607`):**
```text
daily" writings?
- The early church was not concerned with the "daily" writings.
- The early church was not concerned with the "daily" writings.
- The early church was not concerned with the "daily" writings.
- The early church was concerned
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted · `gt_ppl = 21.78`, `distinct_4g = 0.5574`):**
```text
daily" teachings?
- Ellen White's writings would be more widely available.
- She would be more available to the public.
- She would be more accessible to the public.
- She would be more available to the public.
- She would be more accessible to the public.
```

---

### `ood_01_L2304` (out_of_window_fineweb, `2304` prompt tokens)

**Prompt Tail (last ~90 tokens fed to both models):**
```text
to insert additional questions or words, especially if using the methodology outside of a clinical environment, in which case the principle remains that questions must be free of bias or other influencing input from the questioner.
Very attentive listening is essential to the process - to ensure that the person's words are accurately repeated in the question.
While at first sight this might seem constraining, once the questions are familiar
```
**Ground-Truth Reference Continuation:**
```text
they become a flexible, multi-purpose toolkit. Like the notes of the musical scale, they can be used to create anything - from a nursery rhyme to an orchestral symphony. (That's another metaphor incidentally..)
If a person is seeking to change,
```
**`TinyLlama-1.1B` (`3T` Base · `gt_ppl = 649.82`, `distinct_4g = 0.7049`):**
```text
, and theorising, and theology, and the first, and theor, andrates, ands, ands.
and, and, and theor, and theor, andreach questions.
and, ands, andscience.
and, andscience.
```
**`EPR-Elastic` (`1.08B` Full KV · `gt_ppl = 14.46`, `distinct_4g = 0.8689`):**
```text
and understood, the listener is able to focus on the meaning of the words and the meaning of the questions.
The Clean Language approach is not about being right, but about being right about the meaning of the words.
The Clean Language approach is about helping people to see the meaning of their own words and
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted · `gt_ppl = 14.84`, `distinct_4g = 0.7049`):**
```text
and understood, the process becomes more relaxed and enjoyable.
The Clean Language approach is not a 'one size fits all' approach. It is a tool that can be used in a variety of situations.
The Clean Language approach is not a 'one size fits all' approach. It is a
```

---

### `ood_02_L2304` (out_of_window_fineweb, `2304` prompt tokens)

**Prompt Tail (last ~90 tokens fed to both models):**
```text
930/1931 were used for this purpose,
the calculations of the latter determination being completed by
Astronomer Royal Sir Harold Spencer Jones.
Also radar reflections, both off Venus (1958) and off asteroids, like
Icarus, have been used for solar parallax
determination. Today, use of spacecraft telemetry links has solved
```
**Ground-Truth Reference Continuation:**
```text
this old problem completely.
On an interstellar scale, parallax created by the different orbital positions of the Earth causes the stars to seem to move.
The annual parallax is defined as the difference in position of a star as seen from the Earth and Sun, i.e. the angle
```
**`TinyLlama-1.1B` (`3T` Base · `gt_ppl = 185.06`, `distinct_4g = 0.7049`):**
```text
the
distant.
the
the
,
,
the
distanced
18
19
19
19
19
19
1
19,19)
19,19,191,19
1919,
```
**`EPR-Elastic` (`1.08B` Full KV · `gt_ppl = 11.96`, `distinct_4g = 0.9344`):**
```text
the problem of the lack of a precise timing of the
solar transits.
The first attempt to measure the distance to the Sun
with the aid of a telescope was made by the French
astronomer Jean-Marie Le Gentil in 1766.
The first attempt to measure
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted · `gt_ppl = 12.45`, `distinct_4g = 0.9672`):**
```text
the problem of the lack of a good parallax solution.
The most recent use of parallax is the determination of the
spacecraft's distance from the Earth. This is done by
using the Earth's gravity to determine the distance to the
spacecraft. The Earth's gravity
```

---

### `ood_03_L2688` (out_of_window_fineweb, `2688` prompt tokens)

**Prompt Tail (last ~90 tokens fed to both models):**
```text
justifications for suicide into Russia. St. Petersburg, which was built as a Western rather than a Russian city was long accused by supporters of traditional Russian lifestyles as importing Western ideas—the ideas of achieving nobility, committing suicide and, the synthesis of these two ideas, the nobility of suicide being among them.11
Novels set in Moscow in particular, such as Anna Karenina
```
**Ground-Truth Reference Continuation:**
```text
, and Bednaia Liza (Poor Liza),12 follow a trend of female suicides which suggest a weakness in character which exists only because they are women; they are said by readers to be driven by their emotions into situations from which suicide seems to be the only escape. These
```
**`TinyLlama-1.1B` (`3T` Base · `gt_ppl = 24993.22`, `distinct_4g = 0.9508`):**
```text
...
historationations and and and ... anddistic and and ...11 and and andgersationsations and and and and and andtstersledledmingmingmings
partgedsology
partdingology
particalsciblegedionsteenories, anddingmingmingding and andding
```
**`EPR-Elastic` (`1.08B` Full KV · `gt_ppl = 24.19`, `distinct_4g = 1.0`):**
```text
(1877) and The Death of Ivan Ilyich (1886), were written by Russian authors, but were not considered Russian. The novelist and writer of the 1880s, Fyodor Dostoyevsky, was a Russian nationalist, and his novel
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted · `gt_ppl = 23.05`, `distinct_4g = 1.0`):**
```text
(1877) and The Death of Ivan Ilyich (1886), were written in a realistic manner, and the characters were not idealized. The novelist, Fyodor Dostoyevsky, was a critic of the novel, and his novels were often considered to
```

---

### `ood_04_L2688` (out_of_window_fineweb, `2688` prompt tokens) — **Group 2: Base Worst**

**Prompt Tail (last ~90 tokens fed to both models):**
```text
ry. 1980 Dec;37(12):1343–47. PMID 6934713
- Kwak C, Dat Vuong K, Jankovic J. "Premonitory sensory phenomenon in Tourette's syndrome". Mov Disord. 2003 Dec;18(12):153
```
**Ground-Truth Reference Continuation:**
```text
0–33. PMID 14673893
- Scamvougeras, Anton. "Challenging Phenomenology in Tourette Syndrome and Obsessive–Compulsive Disorder: The Benefits of Reductionism". Canadian
```
**`TinyLlama-1.1B` (`3T` Base · `gt_ppl = 30593.73`, `distinct_4g = 0.7377`):**
```text
encesences orxicning orning or orningningningningningencesencesencesencesencesencesencesencesencesencesencesences orcibleencesencesencesencesencesencesences ororums orences orences or or ors orcible or or or or ortiesencesencesumsumsums, orcibleencesences
```
**`EPR-Elastic` (`1.08B` Full KV · `gt_ppl = 12.23`, `distinct_4g = 0.9016`):**
```text
9–40 PMID 14729929
- Kwak C, Datovic J, Jankovic J, Jankovic J. "Premonitory sensation in Tourette's syndrome". Mov Disord. 2003
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted · `gt_ppl = 12.59`, `distinct_4g = 0.9016`):**
```text
9–40 PMID 14791211
- Kwak C, Datovic J, Jankovic J, Jankovic J. "Premonitory sensation in Tourette's syndrome." Mov Disord. 2003
```

---

### `ood_05_L3072` (out_of_window_fineweb, `3072` prompt tokens) — **Group 2: EPR Highest FineWeb PPL**

**Prompt Tail (last ~90 tokens fed to both models):**
```text
or office as opposed to one that a Common carrier or telephone company Point of sale or point of service ( POS or PoS) can mean a retail shop, a checkout counter in a shop or the location where a transaction
In Germany, ISDN is very popular with an installed base of 25 million channels (29% of all subscriber lines in Germany as of 2003 and 20
```
**Ground-Truth Reference Continuation:**
```text
% of all ISDN channels worldwide). Germany, officially the Federal Republic of Germany ( ˈbʊndəsʁepuˌbliːk ˈdɔʏtʃlant is a Country in Central Europe. Due to the success of ISDN, the number of installed analog
```
**`TinyLlama-1.1B` (`3T` Base · `gt_ppl = 6992.78`, `distinct_4g = 0.2951`):**
```text
, I, I, I, I, I, and I, I, I, I, I, I,
 and, I, I, I, I, I, I, I, I, and and and, I, I, I, I, I and I, I, I, I
```
**`EPR-Elastic` (`1.08B` Full KV · `gt_ppl = 25.58`, `distinct_4g = 0.9836`):**
```text
04). The ISDN standard was developed by the German Federal Network Agency (Bundesnetz Agency) and the German Federal Ministry of Posts and Telecommunications (Bundesministerium für Post und Telekommunikation) in 1993. The standard was published in 19
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted · `gt_ppl = 24.91`, `distinct_4g = 0.5902`):**
```text
04). The ISDN standard was developed by the German Federal Network Agency (Bundesnet) and the German Federal Ministry of Posts and Telecommunications (Bundesnet). The ISDN standard was developed by the German Federal Network Agency (Bundesnet) and the German Federal Ministry of Posts
```

---

### `ood_06_L3072` (out_of_window_fineweb, `3072` prompt tokens)

**Prompt Tail (last ~90 tokens fed to both models):**
```text
will develop deviant attitudes and skills.
As with all perspectives, this one has it pet biases. In this case, the critique centers on the proposition that deviance is learned. Not all deviance can be accounted for using this assumption.
- Some individuals, in fact, create deviance anew.
- Certain types of crime (or deviance) do not fit the differential association pattern. Cr
```
**Ground-Truth Reference Continuation:**
```text
imes of passion are a good example. Also, upper-class crimes may fit here. Wartime black market activities may also fit.
- Further, many people are exposed to deviance, but are generally law abiding.
Illegitimate Opportunity Structure
In order to be a
```
**`TinyLlama-1.1B` (`3T` Base · `gt_ppl = 3632.92`, `distinct_4g = 0.6393`):**
```text
or
Dev.
dev or
dev
dev
dev

dev,
dev,
dev,

dev





not









dev, or
not, if,
dev,



not, or or or or
```
**`EPR-Elastic` (`1.08B` Full KV · `gt_ppl = 14.36`, `distinct_4g = 0.4754`):**
```text
imes that are not part of the criminal code are not deviant.
- Some deviant behavior is not a product of deviant attitudes.
- Some deviant behavior is not a product of deviant attitudes.
- Some deviant behavior is not a product of deviant attitudes.
-
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted · `gt_ppl = 14.96`, `distinct_4g = 0.377`):**
```text
imes that are not part of a pattern are not deviant.
- Some deviant behaviors are not part of a pattern.
- Some deviant behaviors are not part of a pattern.
- Some deviant behaviors are not part of a pattern.
- Some deviant behaviors are not
```

---

### `ood_07_L3456` (out_of_window_fineweb, `3456` prompt tokens)

**Prompt Tail (last ~90 tokens fed to both models):**
```text
to stabilize at an overall higher yield.
Such systems and the outputs (i.e. yields) are easily sustained at that level for many years with unchanging or even reduced levels of material and labour inputs.
The bio-intensive system is characterized by a greatly reduced dependence on expensive inputs that are generally used in conventional food production approaches. Many of these nonrenewable inputs, such as chemical fertilizers
```
**Ground-Truth Reference Continuation:**
```text
and pesticides, are produced at high energy costs (usually petroleum-based). Instead of chemicals, plant and animal wastes and natural mineral substitutes are used. In the methods being advocated here, the inputs required are bones, wood ash, eggshells, compost
```
**`TinyLlama-1.1B` (`3T` Base · `gt_ppl = 6212.55`, `distinct_4g = 0.5082`):**
```text
and pros and pros, pros pros and pros and and and and and and pro and and pros and and and and and and and and and and AVs and AVs and Pros and and and and and and and and and and Pros ands
```
**`EPR-Elastic` (`1.08B` Full KV · `gt_ppl = 10.76`, `distinct_4g = 0.918`):**
```text
, pesticides, and herbicides, are not available in the bio-intensive system.
The bio-intensive system is a relatively new concept, but it is already being used in many countries. It is a relatively easy way to start a bio-intensive system. It is also a
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted · `gt_ppl = 11.22`, `distinct_4g = 1.0`):**
```text
, pesticides, and water, are not needed for the production of bio-based foods.
The bio-intensive system is also characterized by a high degree of autonomy in the production of food. The production of food is not dependent on the availability of water, fertilizer, or
```

---

### `ood_08_L3456` (out_of_window_fineweb, `3456` prompt tokens) — **Group 1: EPR Best**

**Prompt Tail (last ~90 tokens fed to both models):**
```text
ive on economic and social ones.
The Christian Democratic Union is pro-life on abortion and supportive of a universal health care system for the United States through publicly funded health care and single-payer health care, as proposed, for example, by the Physicians for a National Health Program. The CDU is also supportive of national energy self-sufficiency and of more equitable and progressive tax rates so as
```
**Ground-Truth Reference Continuation:**
```text
to achieve the goal of a balanced budget without decreasing social expenditures or raising taxes on the middle class.
Notable Christian democrats
||This article needs additional citations for verification. (January 2013)|
- Konrad Adenauer, first
```
**`TinyLlama-1.1B` (`3T` Base · `gt_ppl = 12715.74`, `distinct_4g = 0.9836`):**
```text
ised, orised, and the part, and and and parts, and and and political and the and the and parties, or the political, political and to the to political and parts, the political, or or or or political or political and political and political, parties, and parties, and political parties, the or
```
**`EPR-Elastic` (`1.08B` Full KV · `gt_ppl = 5.06`, `distinct_4g = 0.9016`):**
```text
to reduce the burden on the middle class.
The Christian Democratic Union of Germany (CDU) is a Christian democratic party in Germany. It is a member of the Christian Democratic Union (CDU) and the Christian Democratic Union (CDU) in the Bundestag. The CDU is a
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted · `gt_ppl = 4.91`, `distinct_4g = 0.7869`):**
```text
to reduce the burden on the middle class.
The Christian Democratic Union of Germany (CDU) is a Christian democratic party in Germany. It is a member of the Christian Democratic Union of Germany (CDU) and the Christian Democratic Union of Germany (CDU). The CDU is a member of
```

---

### `ood_09_L3840` (out_of_window_fineweb, `3840` prompt tokens) — **Group 3: Blind Random #2 (seed=20260329)**

**Prompt Tail (last ~90 tokens fed to both models):**
```text
System History. USA. pp. 386–392.
- Benton, M.J. Vertebrate Palaeontology. Third edition (Oxford 2005), 25.
- Barbara W. Murck, Brian J. Skinner, Geology Today: Understanding Our Planet, Study Guide, Wiley, ISBN 978-0-471
```
**Ground-Truth Reference Continuation:**
```text
-32323-5
- Philip Kearey, Keith A. Klepeis, Frederick J. Vine (2009). Global Tectonics (3rd. ed), p.66–67. Chichester:Wiley. ISBN 978
```
**`TinyLlama-1.1B` (`3T` Base · `gt_ppl = 7872.23`, `distinct_4g = 0.6393`):**
```text
, about about P, P P, P P P P and and and Pe P P from from from from from from from from from from from from from from from P or and and P. e. P later, later, by by by by by by by by by by by by by by by
```
**`EPR-Elastic` (`1.08B` Full KV · `gt_ppl = 12.5`, `distinct_4g = 0.9016`):**
```text
-71792-7, 2008, p. 10.
- B. W. Murck, Barbara W. Murck, Brian J. Skinner, Geology Today, 2008, 13, 10–11.
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted · `gt_ppl = 12.93`, `distinct_4g = 0.9508`):**
```text
-72999-9, 2005, p. 10.
- B. J. Winkleman, The Geology of the Earth, 2nd ed. (Oxford University Press, 2005), pp. 25–2
```

---

### `ood_10_L3840` (out_of_window_fineweb, `3840` prompt tokens)

**Prompt Tail (last ~90 tokens fed to both models):**
```text
03) about micro entrepreneurship in Kalmandhai, India.
There, slum dwellers erected latrines—one for men and one for women and a third for children only.
Charging just one cent per use, they built a profitable business using only $900 USD in start-up capital advanced to them by UK based WaterAid.
Who would have thought that you
```
**Ground-Truth Reference Continuation:**
```text
could make a successful business out of a latrine but that is apparently what the women of this village did. I was intrigued so I sat down and did a spreadsheet on it this morning and here is what I conjectured:
Village of Kalmandhai, India with assistance from Water
```
**`TinyLlama-1.1B` (`3T` Base · `gt_ppl = 5695.98`, `distinct_4g = 0.6885`):**
```text
, to to or or, or the or to and and, and and and and and and and and and and and and and and the he he he he and he and and and and and and and your and thes and if and hows and and you and and and and and and and and or and and
```
**`EPR-Elastic` (`1.08B` Full KV · `gt_ppl = 12.51`, `distinct_4g = 0.918`):**
```text
could make a living by selling water?
Their business model is to sell water to the local community. They have a small fleet of trucks and a fleet of 1000s of water pumps. They also have a small fleet of trucks to transport the water to the customers
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted · `gt_ppl = 12.38`, `distinct_4g = 0.7541`):**
```text
could make a profit by providing clean water to the poor?
Their business model is simple: they buy water from the poorest of the poor and sell it to the rich. They then sell the water to the rich.
Their business model is simple: they buy water from the poor and sell it to
```

---

### `passkey_01_L512` (passkey_retrieval, `494` prompt tokens)

**Prompt Tail (last ~90 tokens fed to both models):**
```text
... [needle '48291' buried at midpoint of 494 tokens] ... What is the pass key? The pass key is
```
**Ground-Truth Reference Continuation:**
```text
48291
```
**`TinyLlama-1.1B` (`3T` Base, Passkey Hit = `True`):**
```text
48291. Remember it. 48291
```
**`EPR-Elastic` (`1.08B` Full KV, Passkey Hit = `False`):**
```text
a key that is used to unlock the pass key. The pass key is
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted, Passkey Hit = `True`):**
```text
482911111111111
```

---

### `passkey_02_L1024` (passkey_retrieval, `974` prompt tokens) — **Group 2: EPR Passkey Failure**

**Prompt Tail (last ~90 tokens fed to both models):**
```text
... [needle '73941' buried at midpoint of 974 tokens] ... What is the pass key? The pass key is
```
**Ground-Truth Reference Continuation:**
```text
73941
```
**`TinyLlama-1.1B` (`3T` Base, Passkey Hit = `True`):**
```text
73941. Remember it. 73941
```
**`EPR-Elastic` (`1.08B` Full KV, Passkey Hit = `False`):**
```text
a key that is used to open the computer. The key is a key that
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted, Passkey Hit = `False`):**
```text
the key to the password. The password is the key to the password. The
```

---

### `passkey_03_L2048` (passkey_retrieval, `1958` prompt tokens)

**Prompt Tail (last ~90 tokens fed to both models):**
```text
... [needle '91604' buried at midpoint of 1958 tokens] ... What is the pass key? The pass key is
```
**Ground-Truth Reference Continuation:**
```text
91604
```
**`TinyLlama-1.1B` (`3T` Base, Passkey Hit = `True`):**
```text
91604. Remember it. 91604
```
**`EPR-Elastic` (`1.08B` Full KV, Passkey Hit = `False`):**
```text
the key to the password. The key is the key to the password. The
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted, Passkey Hit = `False`):**
```text
the key to the password. The password is the key to the password. The
```

---

### `passkey_04_L3584` (passkey_retrieval, `3422` prompt tokens)

**Prompt Tail (last ~90 tokens fed to both models):**
```text
... [needle '35827' buried at midpoint of 3422 tokens] ... What is the pass key? The pass key is
```
**Ground-Truth Reference Continuation:**
```text
35827
```
**`TinyLlama-1.1B` (`3T` Base, Passkey Hit = `False`):**
```text
. The... The. The. The. The… The... The. The
```
**`EPR-Elastic` (`1.08B` Full KV, Passkey Hit = `False`):**
```text
a key word. The key is a key word. The key is a key
```
**`EPR-Elastic` (`1.08B` `W=256` Evicted, Passkey Hit = `False`):**
```text
the key to the game. The key is the key. The key is the
```

---
