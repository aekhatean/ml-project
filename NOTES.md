# Bank Marketing: Decision Tree

## What I'm trying to predict
The dataset is the bank marketing one (Moro, Cortez & Rita, 2014). It's about phone calls a Portuguese bank made between May 2008 and November 2010, 41,188 calls in total. The target `y` is whether the client subscribed to a term deposit after the call. It's not about loans, which is what I thought at first.

Since the data has labels and the answer is yes or no, this is supervised learning, and more precisely binary classification. My teammates are using other models, so I went with a decision tree.

Only 11.3% of the calls ended in "yes". That means a model that always says "no" is already 88.7% accurate and never finds a single subscriber, so accuracy is not a good way to judge this model.

## Cleaning
**Duration.** I dropped it. The duration of the call is only known after the call ends, and by then we already know whether the client said yes or no. The documentation says the same thing. Keeping it would give a great score that is useless in real life.

**pdays.** 999 means the client was not contacted in a previous campaign. At first I thought it meant the current campaign, which didn't make sense, but it's the previous one. I checked it against `previous` and `poutcome`, and they agree, except for 4,110 clients where `pdays` is 999 even though `previous` is above 0. So 999 doesn't always mean "never contacted". I kept the column, since a tree can separate 999 with one split, and I also added `contacted_before` (previous > 0).

**Unknown values.** There are no NaN values, but a lot of columns use "unknown". I kept it as its own category instead of dropping rows. For `default`, clients with "unknown" subscribed 5.2% of the time and clients with "no" subscribed 12.9%, so "unknown" actually carries information.

**Duplicates.** I first dropped duplicates after dropping `duration` and lost 1,784 rows. That was a mistake. Only 12 rows are real exact copies. The other 1,772 are different calls that only differ in `duration`. I now drop duplicates before removing `duration`. I can't prove the rows are different people because there is no client ID, but the documentation says `campaign` includes the last contact, so I think each row is a different client.

**campaign.** The max is 56 which looked strange, but the values fade out slowly and a tree only cares which side of a split a value is on, so I left it.

**Encoding.** The tree only takes numbers. I used one-hot for `job` because it has 12 values with no order. For the other columns I wrote the maps by hand (months and days in calendar order, "unknown" as -1 where it makes sense), so every number is a decision I made.

## Split
60% train, 20% validation and 20% test. I used `stratify=y` so every part has the same yes/no ratio, and `random_state=42` so the split is the same every time and my teammates can use the same rows.

## Training
A tree with no limits got 99.7% on training and 84.1% on validation, with a depth of 38. That's overfitting, and it's even below the 88.7% baseline.

At first I picked the depth by accuracy, which gave depth 2. That tree only found 17% of the real subscribers (precision 71%), so I stopped using accuracy. A missed subscriber costs more than a wasted call, so I care more about recall, but I can't ignore precision.

Then I tried `class_weight="balanced"`. Recall went up to about 60% but precision dropped to about 36%, and I didn't like that I had to decide the trade-off before training. So I dropped it and used a threshold on the predicted probability instead. That one I can change without training again.

I tuned `max_depth` and `min_samples_leaf` on the validation set, using ROC-AUC. These are the results:

| Setting | Validation ROC-AUC |
|---|---|
| max_depth=2 | 0.748 |
| max_depth=6 | 0.787 |
| max_depth=6, min_samples_leaf=100 | 0.791 |

The final model is `DecisionTreeClassifier(criterion="entropy", max_depth=6, min_samples_leaf=100)`, and it predicts "yes" when the probability is at least 0.25.

## Final results (test set, run once)

| | Validation | Test |
|---|---|---|
| ROC-AUC | 0.792 | 0.798 |
| Precision (yes) | 44.2% | 46.4% |
| Recall (yes) | 54.6% | 57.0% |
| Accuracy | 87.1% | 87.7% |

On the test set the model flagged 1,141 clients and 529 of them really subscribed, out of 928 real subscribers in total, which is 57%. Calling 1,141 clients at random would find about 129. Precision is 46%, which is about 4 times the 11.3% base rate.

Validation and test are close, so I don't think I overfitted the validation set while tuning.

Accuracy is 87.7%, a little below the 88.7% baseline. That's expected, because the model says "yes" more often to find subscribers and some of those calls are wrong. That's why I'm judging the model by ROC-AUC, precision and recall instead.

## Things I noticed and limits
- `emp.var.rate` surprised me. I expected a good economy to mean more subscriptions, but it's the opposite: clients called when it was 1.1 subscribed 3% of the time, and when it was -3.4 they subscribed 42% of the time. It describes the whole economy and not the person. I'm not sure why, and the data only shows the pattern, not the reason.
- The data is ordered by date and I split it randomly. The economic columns are tied to the time period, so the model probably does better here than it would on future calls.
- January and February are missing from the data although it's data that describes 2 years, so the model has never seen them.

## For comparing with my teammates
We need the same test rows: the same `random_state=42` split, the same 12 duplicates dropped, and no `duration`. We should compare with ROC-AUC, plus precision and recall for "yes".
