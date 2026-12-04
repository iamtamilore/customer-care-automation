> **[Read the full write-up](https://iamtamilore.github.io/p/care-agent/)** with diagrams, plots and results.
> Part of [Taiwo Alabi's work](https://iamtamilore.github.io).

# Customer Care Process Automation

**Two robots that took over two boring jobs I used to do by hand every morning.**

---

## Why this matters

When you text your phone company because your credit vanished, a real person has to read
your message and decide which team should fix it. Billing? SIM card? Refund?

Now imagine hundreds of those messages, every single morning, and one tired human sorting
them one by one before 9am. They will get some wrong. Not because they are bad at their
job - because *anyone* would.

When they get it wrong, your complaint goes to the wrong desk, and you wait days for
something that should have taken an hour.

So I built two robot helpers:

- **The first one is a checker.** It goes through customer records looking for mistakes -
  a phone number with the wrong number of digits, a date that is not a real date. Boring,
  fussy work that a computer never gets tired of.
- **The second one actually reads the complaints** and decides which team they belong to.

**And here is the part I am most proud of:** the second robot is allowed to say
*"I do not know."*

If it is not sure enough, it stops and asks a human instead of guessing. Most systems never
do this. They guess confidently and get it wrong, and nobody notices until a customer is
furious.

Being right and being *sure* are two different things. This robot knows the difference.

---

## The story

Every morning on the customer-care desk, two things had to happen before anyone could
start actual work.

**First**, someone pulled the overnight data dump and built the daily report - how many
new customers signed up, broken down by type. Management needed it to know the business
was alive and the numbers were real. Building it meant reading a rulebook spreadsheet and
checking every single field by eye. Is this phone number 11 digits? Is that a real network
prefix? Is this date an actual date? Hundreds of rows, every morning, forever.

**Second**, someone read the customer complaints that came in overnight and decided, one
by one, which team each belonged to. SIM problem? Billing? Refund?

Both jobs were slow, dull, and exactly the kind of thing a tired human gets wrong at 8am.
So I replaced both.

## Why two different bots, and not one

This is the part that matters, and it is the reason the project exists.

Checking whether a phone number has 11 digits is **a rule**. There is one right answer, it
never changes, and no judgement is involved. A computer follows the rule perfectly, forever,
without getting bored. That is a job for **RPA** - a bot that just does the steps.

But reading *"person comot my N2000"* and knowing it means "someone took two thousand
naira off my account, this is a billing issue" - that is not a rule. That is understanding
language. No amount of if-statements gets you there, because people write complaints in
formal English, in Pidgin, in furious all-caps, and they all mean the same thing. That is
a job for **AI**.

So before writing a line of bot code, I mapped the whole process out in BPMN (a standard
way of drawing how work actually flows). The map is what told me which tasks were rules
and which needed judgement. **Map first, automate second.** Automating before you
understand the process just gets you a faster mess.

## The most important knob: knowing when to shut up

The AI bot does not act on everything it thinks.

Every time it classifies a complaint, it also reports how sure it feels, from 0 to 1. If
that number falls below **0.40**, the bot does not route the ticket. It hands it to a human
and says, in effect, *"I think this is a SIM issue, but I am not confident enough. You
look."*

### That number used to be 0.55, and it was wrong

The original threshold was 0.55, picked by feel. Feeling is not a method, so I replaced it
with one.

`evaluate.py` sweeps the whole threshold range and measures the trade-off at each point:
**coverage** (the share of tickets the bot routes on its own) against **accuracy** (how
often it is right when it does). A threshold of 0 gives 100% coverage and the base
accuracy. A threshold of 1 gives almost no coverage and near-perfect accuracy. The useful
question is where the curve bends.

The threshold is then selected by **5-fold cross-validation on the training split only**,
against a business rule stated as a number: *when the bot routes on its own, it must be
right at least 98% of the time*. Selecting a threshold on the test set and then reporting
test accuracy at that threshold would be fitting the threshold to the test set, which
inflates every number in the report. So the test set is touched once, at the end.

The selected threshold is **0.40**. On the held-out test set:

| Threshold | Coverage | Auto-routed accuracy | Errors | Escalated to a human |
|---|---|---|---|---|
| 0.30 | 92.9% | 100.0% | 0 | 3 |
| **0.40 (selected)** | **83.3%** | **100.0%** | **0** | **7** |
| 0.50 | 66.7% | 100.0% | 0 | 14 |
| 0.55 (old) | 54.8% | 100.0% | 0 | 19 |

Here is the uncomfortable part worth stating plainly: **the old threshold of 0.55 was
escalating 45% of every ticket to a human and buying nothing for it.** It routed fewer
tickets than 0.40 and was no more accurate on the tickets it did route. The bot was
under-confident, not over-confident, so a high threshold threw away good work for free.

**One caveat on these numbers.** 100% accuracy on 35 auto-routed tickets is 35 tickets.
It is a good result on a small sample, not proof of perfection, and the test set is 42
tickets in total. The claim this supports is that the threshold is no longer arbitrary and
that the old one was costing coverage for nothing. It is not a claim that the bot is
perfect.

### Being right and being sure are different things

A model that cannot tell the difference will eventually route something important to the
wrong place with total conviction. The threshold is the bot admitting it has limits.

And it needs to admit them for a reason: the reviews are only useful if someone is
actually checking the escalated tickets, and their corrections are only useful if they are
recorded. `feedback.py` is the write side of that loop - a reviewer says the bot was wrong
and says what the right answer was, and the correction log becomes a retraining set rather
than a complaint list. When reviewers overturn too much of the model's work, the log says
so and asks for a retrain.

## How well does it actually work

**The AI triage bot - 95.2% accurate** on 42 complaints it had never seen.

| Category | Precision | Recall | F1 | Tickets |
|---|---|---|---|---|
| General | 1.00 | 1.00 | 1.00 | 9 |
| Network | 1.00 | 1.00 | 1.00 | 8 |
| SIM activation | 1.00 | 1.00 | 1.00 | 8 |
| Refunds | 0.89 | 0.89 | 0.89 | 9 |
| Payment/Billing | 0.88 | 0.88 | 0.88 | 8 |
| **Overall** | | | **0.952** | **42** |

Three categories are perfect. The bot only ever confuses **billing with refunds** - one
each way, out of 42.

Look at why:

- Billing: *"I was charged N2000 for data I never got"*
- Refund: *"Refund my N2000, I was charged for data I never got"*

Same words. Same amount. Same complaint, almost. A tired human mixes these up too. It is
not a bug in the model - it is the boundary genuinely being blurry, and I would rather
report that honestly than pretend otherwise.

### 95.2% against what?

An accuracy number on its own says nothing. 95.2% sounds excellent until you notice the
complaints have five roughly equal categories, so a bot that always guessed the largest
one would score 20%. Any honest account of a classifier has to name what it is being
compared against. `baselines.py` computes three references on the same split, with the
same features:

| Model | Accuracy | Macro F1 |
|---|---|---|
| Always guess the largest class | 0.190 | 0.064 |
| Hand-written keyword rules | 0.881 | 0.882 |
| TF-IDF + logistic regression | 0.952 | 0.953 |
| **TF-IDF + Naive Bayes (shipped)** | **0.952** | **0.953** |

The keyword baseline is the one that matters: trigger words per category, written the way
a person triages by hand with a spreadsheet. It is what the business does today. **The
model beats it by 7.1 points**, and beats always-guessing by 76.2.

Logistic regression scores the same 0.952, which tells you something useful and slightly
unflattering: **the TF-IDF features are doing the work, not the choice of classifier.**
Naive Bayes is kept because it is cheaper, faster and easier to explain, not because it is
more accurate than its neighbour.

### The RPA bot - caught every single fault.** Out of 120 customer records, 115 were clean
and 5 were broken. It caught all 5, tagged each with exactly which rule it broke, and wrote
them to an exceptions file a human can act on.

Nothing fails silently. That is deliberate: a bot that quietly drops bad rows is worse than
no bot, because now your numbers are wrong *and* nobody knows.

## Does it still work when the world changes?

A classifier keeps reporting a comfortable accuracy long after the language has moved on.
New products, new promotions, new outage wording, new scam patterns. None of that changes
the model file on disk, and none of it shows up in the accuracy score until someone has
already routed the wrong tickets.

So `drift.py` watches for drift instead of waiting for the score to fall. Three signals,
all computable without labels:

- **input drift** - the share of incoming words the model has never seen before, and the
  ticket length distribution
- **prediction drift** - the mix of predicted categories has moved away from the training
  mix, measured with the population stability index
- **confidence drift** - the model's own confidence has fallen relative to its confidence
  on the training data

The confidence check is measured against the model's own training confidence, not against
a number picked out of the air. And nothing is reported below 30 incoming tickets, because
five tickets cannot establish a distribution.

**Verified against controlled cases, not just asserted.** Feeding the detector a batch
drawn from the training distribution produces no drift. Feeding it a batch with new
vocabulary and doubled ticket length flags input drift, length drift and a confidence
drop. Feeding it a batch where every prediction has collapsed onto one category flags
prediction drift with a PSI of 11.05. A detector that fires on everything is not a
detector, so the no-drift case is tested as carefully as the drift case.

## Would a language model route it better?

Maybe. That is worth measuring rather than arguing about, so `shadow.py` runs a language
model over the same tickets and compares its routing to the classifier's **without
changing anything the business does**. The classifier's decision is what gets written.
The model's answer is recorded beside it, never in place of it.

The model is the free NVIDIA NIM route (`minimaxai/minimax-m3.1-flash`), called through
`~/.llm/ask.py`, which is the single chokepoint for every model call on this machine: it
enforces the budget ceiling, caches responses and writes every call to the ledger. Nothing
bypasses it. The route costs nothing per call.

**Measured on the same 42 held-out tickets the classifier was scored on:**

| | Tickets answered | Accuracy |
|---|---|---|
| Classifier | 42 | 95.2% |
| Classifier, on the tickets the model could answer | 30 | 96.7% |
| Free language model | 30 | 86.7% |

They agreed on 83.3% of tickets. On the 5 where they disagreed, the classifier was right
4 times and the model was right once.

**So the answer is no, on this data the cheap classifier is better.** That is a real
result and it is worth stating rather than hiding behind "AI is better". A model that
understands nuance is not automatically a model that routes well, and at 86.7% against
96.7% the language model would have made the routing worse.

Two details make this an honest comparison rather than a rigged one:

- **12 of the 42 tickets were refused** because they contain a phone number. The free
  model route is an external service, and the guard refuses to send anything carrying an
  email, phone number or national ID. The classifier's decision stands on every one of
  them. That is why the table above compares both models on the same 30 tickets rather
  than against each model's full set.
- **The comparison is like-for-like.** Reporting the classifier's 95.2% (42 tickets)
  against the model's 86.7% (30 tickets) would flatter the classifier by comparing
  different populations. The table gives the classifier's score on those same 30 tickets
  as well.

## The five rules the RPA bot enforces

Straight from the real field catalogue:

1. **Nothing important is blank** - no missing name, no missing ID
2. **Phone number is 11 digits and starts with a real network prefix** - 0805 yes, 0999 no
3. **Customer type is one we recognise** - Prepaid, Postpaid, Corporate, SME. Not "VIP"
4. **Account status is real** - Active, Pending, Suspended
5. **The date is an actual date** - `2026-07-07`, not `07/07/2026`

Pass all five, you go in the report. Fail any one, you go in the exceptions file with a
note saying which.

## About the data - read this bit

**No real customer data is used here, and that is on purpose.**

Real telecom mediation and customer records are confidential and GDPR-protected. So I wrote
a generator that produces fake data with the *same shape* as the real thing: 210 complaints
across 5 categories, written in the actual voice customers use (some formal, some Pidgin,
some angry all-caps), plus 120 customer records with exactly 5 deliberately broken - one
per rule, so the validator has something real to catch.

Every number in this README comes from actually running the pipeline. It is all seeded
(`seed=42`), so if you run it, you get the identical result. No hand-waving.

## Try it yourself

```bash
pip install -r requirements.txt

python3 gen_data.py            # 1. make the fake data
python3 triage_bot.py train    # 2. teach the AI bot, save its "brain" to disk
python3 triage_bot.py route    # 3. sort new complaints, flag the doubtful ones
python3 rpa_report_bot.py      # 4. validate records, write the report + exceptions

# the measurement scripts
python3 baselines.py           # 5. what does the model actually beat?
python3 evaluate.py            # 6. what should the confidence threshold be?
python3 drift.py               # 7. does incoming traffic still look like training?
python3 feedback.py report     # 8. what do reviewers think of the routing?
python3 shadow.py --heldout    # 9. what would a language model route?

pytest -q                      # 34 tests, no network and no model endpoint needed
```

Order matters - step 3 needs the brain that step 2 saves.

## Under the hood, briefly

**TF-IDF** turns each complaint into numbers, because a computer cannot do maths on words.
It weights rare, telling words like "refund" and "prefix" far above common ones like "the"
and "my" - a sort of word-importance scale.

**Multinomial Naive Bayes** reads those numbers and picks the most likely category. It is a
deliberately simple, well-understood model: cheap to train, strong on sparse text, and you
can explain exactly why it decided what it decided. For a system that routes real customer
problems, being explainable beats being fancy.

The vectoriser learns its vocabulary from the **training data only**, then gets frozen. The
model never sees a test word while it is learning - otherwise the 95.2% would be a lie.

## What I would fix next

The test set is 42 tickets. That is small, and I am not going to dress it up as more than
it is. With more data the billing/refund boundary is the first thing I would attack -
probably by giving the model features about *intent* ("give me back" vs "why was I
charged") rather than just words, since the vocabulary genuinely overlaps.

The drift and feedback machinery is built and tested but has never seen real traffic,
because there has been no real traffic. `data/new_tickets.csv` holds 5 tickets, which is
below the 30 needed to establish a distribution, so `drift.py` correctly declines to
report. The first thing to do with a live feed is let it run.

The model's confidence is poorly calibrated: a Brier score of 0.2003 and an expected
calibration error of 0.4006. In plain terms, the bot's stated confidence averages 0.552
across the test set while it is actually right 95.2% of the time - it under-states its own
confidence by a wide margin. That is why the low threshold works so well, and it is also
why the shadow comparison is worth running: a better calibrated model would make the
threshold mean what it says.

## Files

| Path | What it does |
|---|---|
| `Config.py` | one place for every setting - paths, the 5 rules, routing map, the 0.40 threshold |
| `gen_data.py` | builds the seeded fake dataset |
| `triage_bot.py` | the AI bot - train, evaluate, route |
| `rpa_report_bot.py` | the rule bot - read, validate, reconcile, write |
| `baselines.py` | what the model beats - majority class, keyword rules, logistic regression |
| `evaluate.py` | threshold selection by cross-validation, plus the coverage/accuracy curve and calibration |
| `drift.py` | input, prediction and confidence drift against the training distribution |
| `feedback.py` | the human-correction log and the retraining trigger |
| `shadow.py` | what a free language model would route, without changing what ships |
| `plot_results.py` | regenerates the charts |
| `tests/` | 34 tests, no network and no model endpoint required |
| `diagrams/` | the BPMN process maps (before and after) and result figures |
| `artifacts/` | the saved model and vectoriser |
| `outputs/` | routed tickets, exceptions, the daily report, the measurement results |

---

Built for **H9IAPA - Intelligent Agents and Process Automation**, MSc Artificial
Intelligence, National College of Ireland. Based on real customer-care reporting work,
rebuilt from scratch on synthetic data.

**Stack:** Python, scikit-learn, pandas, openpyxl, python-docx, joblib, BPMN 2.0