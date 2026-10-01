## 2. Sheet 1 — answerability without the passage

You see: question, four options, the gold answer, and the passage. Fill `rating`.

> **Imagine a typical secondary-school student who has studied general science but has NOT studied
> this particular topic, and who has NOT read the passage.** They see only the question and the four
> options. **How likely are they to pick the correct answer?**
>
> | | |
> |---|---|
> | **1** | **Very unlikely** — they would have to guess. Nothing in the question or options points to the answer; the passage is doing all the work |
> | **2** | **Unlikely** — they might narrow it to two options, but could not reliably choose |
> | **3** | **Likely** — general science knowledge or a clue in the wording gets them there most of the time |
> | **4** | **Very likely** — obvious from the question and options alone: common knowledge, a giveaway word, or the other three are plainly wrong |

**There is no middle option on purpose.** Commit to a side. The hard cases are the ones that matter
most, and a neutral box would absorb exactly those.

> **AI tools, added 2026-09-24.** **Never** use ChatGPT, Claude, Copilot or any other AI tool to
> suggest, draft, rank or check a rating or a `stated_answer`. Every judgement must be your own.
> **Translation is the one permitted use, and it must be declared**: if you need the guide or an
> item rendered into another language to read it, that is fine, but tell whoever is running the
> study which tool you used, and **read the original English alongside the translation**. Also say
> so if you draft your `notes` in another language and translate them.
>
> *Why this was added: on the first run of this protocol both annotators used AI translation of the
> guide and the item text. Neither broke a stated rule — the guide only said "no model output … in
> view" and "do not look anything up", which did not clearly cover translation. Their judgements
> were their own, so the harm was limited, but two problems remained. Machine translation can repair
> text that was corrupted on purpose, which is exactly what Sheet 2 asks you to read literally; and
> it can add or remove the "giveaway word" that Sheet 1's scale asks you to judge. If both
> annotators use the same tool, those distortions are shared rather than independent, which inflates
> the agreement figure. Reading the English alongside is what keeps this from mattering.*

**Three things not to judge.** Whether the keyed answer is factually correct. Whether the passage is
well written. Whether **you** know the answer — you are a bad model of the imagined student, because
you have read a lot of these. Ask what *they* would do.

**`unusable`.** Put `X` and leave `rating` blank when the row cannot be judged: the passage is about
an unrelated topic, the question is incoherent, or two options are identical. Do not rate it anyway.
Expect a small number — roughly 1% of SciQ passages are known to be off-topic.

### Practice examples — fabricated, not from the sheet

| Question | Options | Rating | Why |
|---|---|---|---|
| *What gas do plants absorb during photosynthesis?* | oxygen · **carbon dioxide** · helium · argon | **4** | School-curriculum fact; the distractors are not plausible plant gases |
| *Digestive enzymes are secreted by the organs of which body system?* | nervous · endocrine · urinary · **digestive** | **4** | The stem contains "digestive"; the option repeats it. A giveaway, whether or not the student knows any physiology |
| *What are the hormones that cause a plant to grow?* | **gibberellins** · pistills · pores · sporozoans | **2** | Specialist term from an undergraduate syllabus. The student might eliminate two, but could not reliably land on it |
| *Compounds capable of accepting electrons are called what?* | oxygen · antioxidants · residues · **oxidants** | **1** | "Oxidants" vs "antioxidants" is a coin flip without the passage; the surface offers no help |

### Boundary rule that actually bites

When you are torn between **2** and **3**, ask: *would they get it right more often than not?* Yes →
3. No → 2. That boundary is the one the analysis collapses on, so spend your uncertainty there rather
than at the 1/2 or 3/4 edges.

---
