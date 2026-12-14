"""Temporal prediction quality, using only labels known at each training boundary."""

from tiny_rec import learning

from .metrics import avg, prediction


def score(db, scope, as_of, train_end):
    rows, excluded = learning._data(db, scope, as_of)
    models = []
    result = {"mature_visits": len(rows), "exclusions": excluded, "models": models}
    versions = db.execute(
        """SELECT version,as_of FROM scorers
        WHERE app=? AND surface=? AND policy_revision=? AND as_of<? ORDER BY version""",
        (*scope, as_of),
    )
    for version, cut in versions:
        model = learning._artifact(db, scope, version)
        test = [r for r in rows if r["cutoff"] > cut]
        models.append(
            {
                "version": version,
                "after": cut,
                **prediction(
                    [r["label"] for r in test],
                    [learning._predict(model["model"], r) for r in test],
                    model["base_rate"],
                ),
            }
        )
    if train_end is None:
        return result
    if train_end >= as_of:
        raise ValueError("train-end must precede the evaluation horizon")
    train = learning.visits(db, *scope, train_end)
    test = [r for r in rows if r["cutoff"] > train_end]
    labels = [r["label"] for r in test]
    curve = []
    result.update(train_n=len(train), test_n=len(test), curve=curve)
    if not test or not train:
        return result
    # Turn fixed contributions into probabilities on earlier labels only.
    from sklearn.linear_model import LogisticRegression

    for n in sorted(
        {
            k
            for k in (10, 20, 30, 50, 100, 250, 500, 1000, len(train))
            if k <= len(train)
        }
    ):
        batch = train[:n]
        y = [r["label"] for r in batch]
        if len(set(y)) < 2:
            continue
        artifact = learning._fit(batch)
        base = avg(y)
        fixed = LogisticRegression().fit([[r["fixed_contribution"]] for r in batch], y)
        preds = fixed.predict_proba([[r["fixed_contribution"]] for r in test])[
            :, 1
        ].tolist()
        baseline = prediction(labels, preds, base)
        learned = prediction(
            labels, [learning._predict(artifact, r) for r in test], base
        )
        curve.append(
            {
                "visits": n,
                "users": len({r["actor"] for r in batch}),
                "base_rate": base,
                "learned": learned,
                "fixed": baseline,
                "gain_over_fixed": baseline["log_loss"] - learned["log_loss"],
            }
        )
    return result
