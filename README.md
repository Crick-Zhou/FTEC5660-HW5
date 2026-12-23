# FTEC5660 Homework 5 · A self-improving analyst

An analyst can read the right cells and still give the wrong answer. If inventory falls from 1,857 to 1,836, “the change” could mean a decline of 21 units or a signed change of −1.13%. The analyst uses past answers to learn which interpretation an equity research desk expects.

## Homework 5 solution

**Harbour Equity Research · 100/100 on the public test.** The first rewrite raised check accuracy from 55% to 100%. It corrected 45 answers and preserved all 55 that were already right. Each run starts with the same plain instructions, so a new desk can teach the analyst a different convention.

### How the analyst learns

![The analyst samples successes and errors on learn, rewrites the rules, and evaluates them on check. The best rules return to the next round. Only the final version sees test questions.](figures/learning-loop.png)

I start by scoring plain instructions on all 100 check questions. In each round, the analyst answers 80 learn questions. For each of the six question types, the optimizer sees up to four misses and two correct answers, with priority given to different signs, decreases and time spans. It gets the table, question, prediction and target for each example. I ask it to compare plausible formulas across examples, preserve rules that worked and separate lookup errors from systematic differences in units or sign. A rewrite must gain at least two percentage points on the same check set, unless a smaller gain reaches 100%. The loop stops at a perfect check or learn score, two consecutive rejections, an empty or unchanged rewrite, five rounds, or the call and time safeguards. For each answer, one model call converts the original report and question into a numeric expression. The supplied `calc()` evaluates it without intermediate rounding. A numeric reply is a fallback if the expression fails.

### What changed in the public run

![Check accuracy was 55 percent initially and 100 percent after the first rewrite. The loop kept round one.](figures/check-accuracy.png)

With the initial prompt, the analyst got 45 of 80 learn questions right (56.25%). The optimizer received a sample from those 35 misses and 45 successes. The check set determined whether to keep the rewrite. A perfect check score ended the search after one round.

| Stage | Model calls | Result |
| --- | ---: | ---: |
| Initial check | 100 | 55/100 |
| Learn with initial rules | 80 | 45/80 |
| Rewrite | 1 | One candidate |
| Check the candidate | 100 | 100/100 |
| Test with frozen rules | 100 | **100/100** |

The loop used **281 of 1,500 calls**. The separate test pass brought the run to 381 calls and 3.3 minutes. With all five rounds, the loop would use at most `100 + 5 × (80 + 1 + 100) = 1,005` calls with these dataset sizes. Before starting a round, it estimates the time needed for that round and 200 test questions from the average time per call. It stops if the projected total exceeds 25 minutes. A sudden slowdown during a batch can still exceed that estimate. The saved [round history](history.csv) records the baseline, candidate, decision and cumulative calls. The [test results](results.csv) give each prediction and target.

### What the final instructions learned

The [unaltered optimizer output](best_instructions.txt) separates six phrasings. The table below checks each rule against the public test. The displayed examples are rounded for readability. The calculator retains precision until scoring.

| Wording | Learned convention | Example from the test | Correct |
| --- | --- | --- | ---: |
| Change | Signed percentage using the starting value as the base | T076 · `100 × (1836 − 1857) / 1857` = −1.1309% | 25/25 |
| Growth | Compound annual growth over the elapsed years | T079 · `100 × ((164145 / 157052)^(1/2) − 1)` = 2.2332% | 20/20 |
| Share | Ending share minus starting share, in percentage points | T032 · `100 × (635 / 9043 − 645 / 8966)` = −0.1718 points | 20/20 |
| By how much | Amount in table units, with a decrease reported as a positive magnitude | T078 · `10.8 − 7.2` = 3.6 | 15/15 |
| Average | Arithmetic mean of the named periods | T007 · `(56 + 59) / 2` = 57.5 | 10/10 |
| Ratio | First named value divided by the second, without percentage scaling | T010 · `243 / 1040` = 0.2337 | 10/10 |

T079 illustrates why the time span matters. The table shows three year labels from 2017 through 2019, which cover two annual intervals. Using the cumulative change would give 4.5163%, more than twice the desk's annualized answer. In T032 the proportion of deferred revenue from hardware fell by 0.1718 percentage points. The relative decline of 2.3887% answers a different question. The rewrite distinguished both conventions and kept the signs. It also avoided early rounding. On T010, for instance, the predicted 0.233653846… agrees with 0.2337 within the scoring tolerance.

### A mistake the numeric score misses

**T027 exposes a unit error in the learned ratio rule.** All 100 answers passed the numeric test, so there is no failed numeric row to report. Yet the instructions call every ratio “dimensionless.” In [T027](public_desk/test.json), the table reports cash and cash equivalents in thousands of dollars and the current ratio as a pure number. The analyst returned 17,215.277777…, the result of dividing 12,395 by 0.72. Rounded to four decimals, this matches the desk’s 17,215.2778. Dividing a currency amount by a unitless quantity leaves the currency unit intact. The quotient is still in thousands of dollars.

The scoring function checks only a number, so neither the optimizer nor the selection step received a penalty for this wording. A better rule would carry the units of the numerator divided by those of the denominator, cancelling them only when they match. This is a proposed correction after evaluation. The saved instructions and scores remain as produced by the run.

### Task 3 · Reflection

[When two answers look the same](reflection.pdf) explores how to challenge an AI analyst by choosing an example that separates two plausible interpretations, inspect regressions and keep the ability to check the work independently.

## Reproducing the run

Use Python 3.10 or newer. From the root of a fresh clone, create a local environment and install the two supplied dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Set `DEEPSEEK_API_KEY` locally in the environment or in a private `.env` file. The runner uses `deepseek-v4-flash` for both roles, with temperature 0 for answers and 0.8 for rewriting. The recorded run used Python 3.13.4, `langchain-core` 1.9.6 and `langchain-deepseek` 1.2.1.

```bash
python3 hw5.py --desk public_desk
```

A new run uses API credit and overwrites the three saved output files in that working directory. The optimizer can propose different rules on another run. The code loads data through the supplied runner. The learning loop uses only the learn and check lists and has no access to test answers.

## Data and attribution

The [course repository](https://github.com/BINH2702/FTEC5660-HW5) supplies the runner, questions and desk answers. The annual-report tables and accompanying text come from [TAT-QA](https://github.com/NExTplusplus/TAT-QA) by Zhu et al., ACL 2021, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The four public desk files are unchanged.
