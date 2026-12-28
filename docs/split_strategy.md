# Split strategy

Valid rows from `build_dataset(df).clean()` are split in time order, never shuffled.
The first 70% of valid rows are training, the next 15% validation and the last 15% test.
The start of validation and of test is then purged.

## Purge gap: 75 minutes

A row at time `t` reads inputs `t-59 .. t` and a target at `t+15`. For two rows on
opposite sides of a boundary to share no observation, the later row must be at
`t+75` or after. A 15-minute gap would let the last training target reach the first
evaluation row, and 60 minutes would still let windows overlap.

## Boundaries on the UCI file

SHA-256 `4259c9d7ece5dbee9ab8d53682baac68d791c864f0f64a52b4043cb3b90894b7`.
Timestamps are those of `t`. Running the splitter records them in
`results/tables/split_boundaries.csv`.

| Split | Start | End | Rows | Gap before | Purged rows | Target mean (kW) | Std (kW) |
|---|---|---|---|---|---|---|---|
| Train | 2006-12-16 18:23 | 2009-09-13 18:31 | 1,431,414 | - | 0 | 1.084 | 1.089 |
| Validation | 2009-09-13 19:46 | 2010-04-18 21:19 | 306,717 | 75 min | 14 | 1.249 | 1.054 |
| Test | 2010-04-18 22:34 | 2010-11-26 20:47 | 306,658 | 75 min | 74 | 0.957 | 0.861 |

## Preprocessing

`scale_features` fits `StandardScaler` on training features only and applies it to
validation and test. Targets stay in kW. Any later fitted step (imputation, feature
selection, thresholds) must also use training data only.

## Limitations

- **Seasons differ.** Validation covers mid-September to mid-April, so it has no
  May to August. Test covers mid-April to late November, so it has no December to
  March, when this household's consumption is high.
- **Scores are not directly comparable.** Validation has a higher mean target than
  test, so a model tuned on colder months is judged on mostly warmer ones. Compare
  every model with the same baseline on the same split.
- **One test period.** It is a single stretch of one household and says little
  about variation between years or about other homes.
- **Gaps remain.** Rows with incomplete windows are excluded, so performance
  during and just after blackouts is not measured.
- **Earlier exploration saw all the data,** including the test period. Do not
  choose features or settings from test results.

Rolling-origin backtesting across several periods would address the seasonal
limits. It is not implemented.
