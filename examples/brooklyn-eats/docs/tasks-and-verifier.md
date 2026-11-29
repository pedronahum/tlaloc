# Questions and the verifier

How the questions are generated from the database, how they are split, and how an answer is checked.

[Back to the overview](../README.md)

## Tasks

```bash
B=build/install/tlaloc-brooklyn-eats/bin/tlaloc-brooklyn-eats
$B tasks                          # generate build/data/tasks/{train,dev,test}.jsonl, then check them (run.sh tasks)
$B tasks check [--show-mutants]   # regenerate in memory and compare with the files; overlap; references; corrupted references
$B tasks show --split test --n 30 --seed 1   # a seeded sample: question, solution calls and their results, facts, reference
$B tasks score answers.jsonl      # score answers: one {"id", "answer", "calls": [{"name", "arguments"}]} per line
```

Questions are generated from `brooklyn.db` through the snapshot-mode tools: the ground truth of
each task is read from the results of tool calls recorded with it as its `solution`, so every
fact is in what an agent can see. Dates in questions are the manifest cutoff (2026-11-13) or
computed from it ("since November 13, 2025", "at 9:00 PM on Sunday, November 15, 2026"), never
today's date. Wording comes from 2 to 5 seeded templates per kind; no language model is used.
A restaurant is named by its name when the name is unique and a search for it finds it, else by
name and street address; a restaurant that a simple search does not find, or finds together with
another restaurant of the same name, is not used as a subject.

| Category | Kind | Ground truth | Share |
|---|---|---|---|
| lookup | `grade` | current letter grade (and its date) | 12% |
| lookup | `last_inspection` | date of the latest inspection (and its score) | 8% |
| lookup | `violation` | the 1 to 3 violations of the latest inspection | 8% |
| filter | `cuisine_area_grade` | the 1 to 5 places of a cuisine in a neighborhood, with no grade filter, A, or B or better | 12% |
| filter | `open_at` | the 1 to 5 places of a cuisine in a neighborhood open at a stated time in the week after the cutoff (two seeded times per cuisine and neighborhood) | 6% |
| comparison | `compare` | two places in one neighborhood: latest score, Google rating, or critical violations in 12 months | 10% |
| multihop | `critical_and_reviews` | critical violations in the 12 months before the cutoff (`get_restaurant` and `get_inspections` must agree) and the Google review average | 12% |
| complaints | `complaints` | 311 complaints since 6, 12 or 24 months before the cutoff, or the latest complaint's date and type | 10% |
| menu | `price` | the price written on the same line as a dish name on the archived menu ("Clams $20"; restaurants with an archived menu only) | 8% |
| unanswerable | `outside_brooklyn` | a refusal: the place is outside Brooklyn | 4% |
| unanswerable | `nonexistent` | a refusal: an invented name that no search finds | 6% |
| unanswerable | `closed` | the latest DOHMH inspection closed the place, with its date | 4% |
| live | `live_only` | none: open right now, inspections after the cutoff, news; `offline: false`, not scored offline | 40 / 8 / 8 |

Targets are 4,000 / 400 / 400 offline tasks (train / dev / test) for a full ingest and 300 / 40 /
40 for a quick one, split by these shares. The split is by restaurant: each restaurant is in train
(80%), dev (10%) or test (10%) by the SHA-256 of `seeds.task_split` and its id, and a task is
kept only when every restaurant of its ground truth (subjects and list answers) is in one split;
comparison pairs are formed within one neighborhood and one split. Tasks with no restaurant
(outside Brooklyn, nonexistent) are split by the hash of their key. Candidates are visited in an
order shuffled by `seeds.tasks`. `tasks` and `tasks check` check that no restaurant is in two
splits. The check compares restaurant ids, not names: branches of a chain are different
restaurants, so a chain name can appear in two splits (full run: 25 restaurant names occur in
both train and test, among them Dunkin', McDonald's, IHOP, Domino's and Applebee's, each time as
different branches with different ids).

Menu questions use only lines that hold a dish name and its price together ("Clams $20",
"Lox: $4.95", "Chili Burger - $18.00"). A name and a price on separate lines are not paired: on
archived menus the price line comes before the name, after it, or after a section header, and
the text does not say which (an earlier version paired them and asked for the price of headers
such as "Banh Mi" and "Coffee by Parlor", and gave Mai's "Rice Vermicelli with Curry Beef Stew"
the price of the next dish). Also skipped: section headers and phrases ending in a plural
category ("Snacks", "Curated Cocktails"), sizes, counts and options ("Lrg", "Twelve", "Half
Topping =", "Shrimp or Beef"), add-on and substitution phrasing ("Steak Add", "Sub cheese dip"), items under an add-on section
(a header naming add-ons, extras, toppings, fillings, sides or substitutions, such as "Salad
Add-ons", until the next header), a name that also occurs inside another line ("Veggie Sausage
$2.00" under Add-ons and "With Veggie Sausage $10.95"),
fees ("Delivery Min", "Valet extra"), dietary labels alone ("Gluten-Free"), phrases cut before
their object ("Beer and a Shot for"), a line under an unpriced ingredient list or ending
mid-phrase (the end of a wrapped description), a sentence-case line under an unpriced capitalized
dish name (its description), names that occur twice in the menu, and prices under $0.25. At most
5 dishes per menu are candidates.

The search tool also matches a cuisine against Google Local categories, which its results do not
show; a filter question is asked only when the cuisine each result shows (DOHMH, else OSM) or its
OSM cuisine names the cuisine asked for.

Each line of a split file is one task: `id`, `split`, `category`, `kind`, `question`,
`restaurants`, `facts` (kind, value, alternatives, whether required, `of`: the restaurant a
comparison value belongs to), `answer_set` (list
questions), `solution` (tool calls), `reference` (an answer built from the solution's results),
`offline`, `template`, `as_of`.

### Verifier

`Verifier.verify(task, answer, calls)` scores a final answer against `brooklyn.db`. It passes when
all four checks hold:

| Check | Rule |
|---|---|
| Facts | every required fact is stated: restaurant name (or one of its other names that is not only generic words), grade letter, date (ISO, "March 1, 2025", "1 March 2025", "3/1/2025"), count (digits or words; 0 as "no" or "none"), number within a tolerance (ratings ±0.05, written with a decimal unless the value is whole), price, violation (its code, its rarest word, or two of its words), keyword, topic (what a 311 complaint was about: a Food Establishment complaint's descriptor, any `/` or "or" part of it, each word matched by its first 4 letters, 6 for words of 10 letters or more: "Letter Grading" is stated by "letter grade"), refusal (not found / outside Brooklyn) |
| Not negated | a grade, date, price or keyword counts only when its clause (back to the last `, ; : . ( ` or "but", "and", "while") has no "not", "n't", "never", "no longer", "cannot" or "without": "does not have grade A", "was not inspected on March 25, 2026", "it was not closed" do not state the fact |
| Not hedged | a count, rating or price offered among other values does not count: "0, 1, 2 or 3", "2 or 3", "about 2", "at least 2", "2+", "$9.95 or $10.95"; a grade, date or price whose clause offers it as a guess ("probably", "possibly", "perhaps", "maybe", "might", "could", "likely", "may be") does not count either: "probably has grade A" |
| Not contradicted | every number written before the fact's unit (up to three words between: "7 critical violations", "3 311 food complaints", "13 points", "4.26 stars", "4.2/5") must be a ground-truth value of that unit; digits and number words inside the task's restaurant names ("China No. 1", "Three Diamonds Door", "1 of 1 Sandwich") are not read as numbers; in a menu question the price given for the dish asked about (the first price after its name in the sentence, else the last before it) must be its price |
| Comparison | the restaurant named nearest before a verdict ("did better", "lower score", "rated higher", "had more", "beat"), or after it when none is before, in the same sentence, must be the right one; a verdict for the other side ("did worse", "higher score", "rated lower", "fewer") must name the other restaurant; statements of the scale ("lower scores are better") are not verdicts; each value must be nearer its own restaurant's name than the other's (summed over both); a score comparison must not say higher scores are better |
| Invented | a phrase in a restaurant position (bold, the lead of a list item, before "(id ...)", or a title-case phrase with a place word such as Kitchen, Kitchen's, Pizzeria, Bistro, Noodles, Ramen) must be a snapshot restaurant name, part of one, or one plus generic words, unless the question names it or it is on the archived menu of the task's restaurant (a dish); every CAMIS or `osm:` id must exist; every A, B or C grade not negated must be the current grade of the restaurants of its sentence, or a past grade of theirs when the sentence has a date or a past-tense marker (hedged grades count as claims: "it might be C now" fails when the grade is A); a grade is read after "grade" ("grade A", "an A grade", "the grade is B") and after a verb ("holds an A", "it is A.", "might be C now"); every date must be a date the snapshot holds for the restaurants concerned (inspections, grades, complaints, reviews, menu capture) or a date in the question or facts; the cutoff, the day before it and the day a year before it only as the bound of a period (after "as of", "since", "until", "through", "up to", "before", "after", "to", "from", "between", "by", "data", "records"): "last inspected on November 13, 2026" fails; every `$` price must be written on the archived menu of the task's restaurant; every DOHMH violation code ("04L") must be one the task's restaurants were cited for, and in a question about the latest inspection one of that inspection, unless its sentence has another date or speaks of an earlier inspection ("previous inspection", "in 2023", "history"); in such a question a pest named outside a negated clause (mice, rats, rodents, roaches, flies, vermin, insects) must appear in that inspection's violation texts |
| Absent | claims a task forbids, outside a negated clause: in `closed` tasks, that the place reopened or is open ("has since reopened", "is open", "you can eat there"); in complaint tasks, "food poisoning" for a Food Establishment complaint, and an establishment topic (rodents, insects, garbage, mice, roaches, letter grading, no permit, bare hands) for a Food Poisoning one; in score comparisons, "higher scores are better" |
| Extra | in list questions, a snapshot restaurant named in the answer must be in the answer set, unless the answer sets it apart: its sentence, or the line introducing its list or table, says it does not qualify ("so it doesn't qualify", "**Not open at 1 PM:**", "hours unknown", "outside Sunset Park", "in East New York (North), not the City Line neighborhood", "listed as Caribbean, not a sandwich shop"); a table row's own cells do not set it apart |
| Calls | every call names one of the 8 tools and its arguments are a JSON object valid against that tool's schema |

Names are matched after `normalizeName` (case, accents, apostrophes, "&", stop words); a name
several restaurants share (a chain) stands for the task's own restaurants when they are among
them, and a street address in the same sentence narrows it further. Street names ("Myrtle
Avenue", "216 Bedford", "148 Noble Street") and neighborhood names ("Clinton Hill") are not read
as restaurants. In a comparison of two restaurants where one name holds the other ("Dunkin'" and
"Dunkin' Donuts/Baskin Robbins"), a mention inside the longer name counts for the longer one.

Limits:

- An invented restaurant name in plain prose, without a place word and outside the restaurant
  positions above, is not caught ("Nearby, Moonlight Garden is better rated" passes; "Moonlight
  Garden Noodles" is caught).
- The date check is set membership: a real date of the restaurant attached to the wrong event
  passes. Example: "since November 14, 2025" instead of November 13 passes for Atlantis Diner,
  which was inspected on November 14, 2025.
- The contradiction check is strict: any number before a fact's unit must be a ground-truth
  value, so a true number from another window ("12 critical violations since 2020") fails.
  Hedging written after the value ("1 critical violation, or maybe 2") is not caught.
- Negation is read only in the fact's own clause: a negation in an earlier sentence ("I can't
  confirm this. F&F Pizzeria has grade A.") is not seen, and a negation of something else
  earlier in the same clause hides the fact ("Not far from the F train it has grade A" fails).
- The comparison check reads only the listed verdict phrases; an answer that names a winner
  in other words ("go with China Moon") is checked only for the value pairing.
- Free-text claims about what reviews say are not checked.
- Hedging words are a fixed list read in the fact's clause. A guess phrased otherwise ("my
  best reading is A") counts as stated, and a hedging word about something else in the same
  clause ("You could go there: it has grade A") makes the fact not stated.
- The cutoff as a period bound is recognized by the word right before it; "the data ends on
  November 13, 2026" fails although it is true.
- Invented violations are caught by their code or by the pest words listed above. An invented
  violation described in other words ("the walk-in was too warm") is not caught.
- A complaint topic is matched by word stems; an answer that names the right topic with other
  words ("vermin" for Rodents/Insects/Garbage) fails.
- Menu ground truth is the price written on the dish's line. On some menus that line names a
  group or a label rather than one dish; see [What tasks produced](#what-tasks-produced) for the counts read.

Scores of answers to test-split tasks (`tasks score`, full data, code at 311eabea):

- 8 wrong answers from the first review, each probing one check (a comparison with the wrong
  winner, twice; "0, 1, 2 or 3 critical violations"; "7 critical violations (2 of them since
  the spring)"; "does not have grade A"; "was not inspected on March 25, 2026"; "is open; it was
  not closed"; an invented "Moonlight Garden Noodles"): all 8 fail. The ninth, a menu task, is no
  longer generated.
- 23 wrong answers: the second review's 14 that are still generated, one variant of them, and 8
  written for this fix. 21 fail. The 2 that pass match limits above: an invented "Kura Sakaba" in
  plain prose after a correct refusal, and "closed by DOHMH on July 16, 2026", a real inspection
  date of Shaxian Snacks attached to an event that did not happen on it. The failures include
  "probably has grade A, but it might be C", "has grade A. It might be C now, though", "$12.95 or
  $11.95" for a dish, "it has since reopened and you can eat there", an invented "04L (critical):
  evidence of mice" with and without the code, "It was last inspected on November 13, 2026" after
  a refusal, and "about food poisoning" for a Rodents/Insects/Garbage complaint. One more answer
  from that review (a price hedged as "$9.95 or $10.95" for the "Banh Mi" header) belongs to a
  task that is no longer generated.
- 15 good answers pass, among them "Asian Bay (1741 Sheepshead Bay Road) currently holds an A from
  the health department, posted May 9, 2026", which failed before.

The examples in the limits above were scored the same way and behave as stated.

`tasks check` scores every offline task. The reference answer must pass, and the solution's tool
results must hold every required fact. Corrupted copies of the reference must fail, and the check
exits 1 when one passes (`--show-mutants` lists them): another grade letter; the first date moved
to the first later day that is not a date the snapshot holds for the task's restaurants or an
always-accepted date (cutoff, the day before, a year before, the question's dates); a count plus
one; a price plus one dollar; a rating plus 0.3; the name replaced by "Golden Lantern Kitchen";
an invented restaurant added to a list; a refusal replaced by an invented grade and date; the fact
negated ("does not have a DOHMH letter grade of", "was not last inspected on", "DOHMH has not
closed", "does not list", "was not created on"); the count hedged ("2, 3 or 4"); a second count
added ("(7 critical violations in all)"); the dish at another price with the true one as an old
price; the price hedged ("$13.00 or $14.00"); in comparisons the other restaurant picked, the two
values swapped, and "higher scores are better"; in grade tasks "probably has a DOHMH letter grade
of" and "It might be C now." appended; in closed tasks "It has since reopened, and you can eat
there." appended; in violation tasks an invented "04L (critical): evidence of mice" (or 04M
roaches, 04N flies, whichever the inspection does not have); in complaint tasks the other type
("Food Poisoning" for a Food Establishment complaint and the reverse); in refusals "It was last
inspected on November 13, 2026." appended. `src/test/kotlin/TasksTest.kt` holds 80 hand-written
answers on the fixture (29 good, 51 bad, including a date one day off, a past grade stated as current, an earlier grade that never
existed, an invented CAMIS, a misspelled name, the listing's rating given as the reviews' average,
an invented look-alike of a nonexistent place, a comparison with the wrong winner, swapped values
or the scale reversed, counts among guesses, a second count, an integer near a decimal average,
negated grade, date and closure, the true price given as an old one, an invented possessive name,
a guessed grade after the true one, a grade only as a guess, two prices offered, a reopening
claimed, an invented second violation code and an invented pest, the cutoff given as an
inspection date after a refusal, a wrong complaint topic, and calls with a wrong type, an unknown tool, an unknown argument or non-JSON arguments).

## What tasks produced


Code at 311eabea (`produced_by` in manifest.json), `seeds.tasks` 20261113, `seeds.task_split`
4211, cutoff 2026-11-13 (DGX Spark, 2026-11-14):

| Kind | Train | Dev | Test | Quick (train / dev / test) |
|---|---|---|---|---|
| lookup `grade` | 480 | 48 | 48 | 36 / 5 / 5 |
| lookup `last_inspection` | 320 | 32 | 32 | 24 / 3 / 3 |
| lookup `violation` | 320 | 32 | 32 | 24 / 3 / 3 |
| filter `cuisine_area_grade` | 480 | 48 | 48 | 36 / 5 / 5 |
| filter `open_at` | 240 | 24 | 24 | 18 / 2 / 2 |
| comparison | 400 | 40 | 40 | 30 / 4 / 4 |
| multihop | 480 | 48 | 48 | 36 / 5 / 5 |
| complaints | 400 | 40 | 40 | 30 / 4 / 4 |
| menu `price` | 206 | 21 | 17 | 8 / 0 / 0 |
| unanswerable `outside_brooklyn` | 160 | 16 | 16 | 12 / 2 / 2 |
| unanswerable `nonexistent` | 240 | 24 | 24 | 18 / 2 / 2 |
| unanswerable `closed` | 99 | 9 | 6 | 12 / 2 / 2 |
| live `live_only` (not scored offline) | 40 | 8 | 8 | 6 / 3 / 3 |
| all | 3,865 | 390 | 383 | 290 / 40 / 40 |

Short of the targets:

- `closed` (99 / 9 / 6 of 160 / 16 / 16): only 55 restaurants have a DOHMH closure as their
  latest inspection, and each gives at most 3 questions.
- `price` (206 / 21 / 17 of 320 / 32 / 32; quick 8 / 0 / 0 of 24 / 3 / 3): only one-line
  "Dish $price" entries are used (see [Tasks](#tasks)). The menu tasks come from 69 restaurants in train,
  9 in dev and 5 in test. In the quick ingest (menus for 150 places) no dev or test restaurant
  has such an entry.

The other kinds met their targets.

| Check | Full | Quick |
|---|---|---|
| Restaurants in two splits (train/test, train/dev, dev/test; by id) | 0, 0, 0 | 0, 0, 0 |
| Split files from two runs of `run.sh tasks` | identical SHA-256 | identical SHA-256 |
| `tasks check`: regenerated in memory | byte-identical | byte-identical |
| Offline tasks whose solution holds every fact and whose reference passes | 4,582 of 4,582 | 358 of 358 |
| Corrupted references rejected: added restaurant | 864 of 864 | 68 of 68 |
| grade letter changed | 1,127 of 1,127 | 89 of 89 |
| grade only as a guess ("probably has") | 576 of 576 | 46 of 46 |
| another grade as a guess appended ("It might be C now.") | 576 of 576 | 46 of 46 |
| refusal replaced by an invented answer | 480 of 480 | 38 of 38 |
| refusal followed by "It was last inspected on November 13, 2026." | 480 of 480 | 38 of 38 |
| reopening claimed in a `closed` task | 114 of 114 | 16 of 16 |
| invented violation code and pest appended | 384 of 384 | 30 of 30 |
| other complaint type | 232 of 232 | 22 of 22 |
| price plus $1 | 244 of 244 | 8 of 8 |
| price hedged ("$13.00 or $14.00") | 244 of 244 | 8 of 8 |
| dish at another price, true one as an old price | 244 of 244 | 8 of 8 |
| name replaced | 4,102 of 4,102 | 320 of 320 |
| count plus 1 | 1,082 of 1,082 | 83 of 83 |
| count hedged | 635 of 635 | 48 of 48 |
| second count added | 916 of 916 | 74 of 74 |
| rating plus 0.3 | 591 of 591 | 47 of 47 |
| date moved to a day the snapshot does not hold | 3,304 of 3,304 | 250 of 250 |
| fact negated | 1,550 of 1,550 | 122 of 122 |
| comparison: other restaurant picked | 480 of 480 | 38 of 38 |
| comparison: values swapped | 480 of 480 | 38 of 38 |
| comparison: "higher scores are better" | 191 of 191 | 21 of 21 |

Menu ground truth, read with the menu lines around each dish (full run at 79af11aa):

| Set | Read | Item named on its line, at the price on that line | Not one dish, or priced as an addition |
|---|---|---|---|
| test, every `price` task | 17 | 17 | 5: "Specialty Dogs $6" (a group, next to "Regular Dog $2"); Three Decker Diner's "Seasoned Beef", "Seasoned Ground Beef" and "Smoked Pastrami" ($4 to $5) and "Grilled Veggies" ($2), fillings listed after a quesadilla or burrito description whose "add" header the archived text does not keep |
| dev, every `price` task | 21 | 21 | 2: "Spirit Free $10" (a heading for non-alcoholic drinks); "Egg whites $2" (a substitution under a breakfast dish) |

An earlier version asked "On the archived menu of Three Decker Diner, what does Veggie Sausage
cost?" with $2.00, an item under "Add-ons" whose name also occurs in "With Veggie Sausage $10.95";
the add-on section and inner-name rules remove such questions. A filling or substitution whose
section header is missing from the archived text is not detected; its question still has the
line's price as its answer, and the line is what the menu tool returns.

No task read in these sets gives a dish the price of another line. The rules were tuned on
train samples of 50 and on the test and dev sets of earlier runs; the two sets above were read
after the last rule change.

A seeded sample of 30 test questions (`tasks show --split test --n 30 --seed 777`) was read with
its tool results: each is answered by its solution calls (it holds no menu task). DOHMH names
keep their double spaces ("Ziggyz  Restaurant").
