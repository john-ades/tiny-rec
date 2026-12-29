"""Plot measured values. Leave missing outcomes visibly unmeasured."""


def draw(report, command, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = 3 if command == "cases" else 2
    fig, axes = plt.subplots(1, cols, figsize=(4.7 * cols, 3.6), layout="constrained")
    a, b = axes[:2]

    def panel(ax, title, series, line=False):
        ax.set_title(title, loc="left", pad=14, color="#183650", weight="bold")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        pairs = [(k, v) for k, v in series if v is not None]
        if not pairs:
            ax.set_axis_off()
            ax.text(0.5, 0.5, "No eligible observations", ha="center", color="#506479")
            return
        x, y = zip(*pairs, strict=True)
        if line:
            ax.grid(axis="y", alpha=0.2)
            ax.plot(x, y, marker="o", color="#087f73")
            ax.set_xticks(x)
            ax.set_ylim(0, 1.05)
        else:
            colors = ["#087f73" if k == "Tiny Rec" else "#91a9bf" for k in x]
            bars = ax.barh(x, y, color=colors, height=0.62)
            ax.bar_label(
                bars,
                labels=[f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.3g}" for v in y],
                padding=5,
            )
            ax.invert_yaxis()
            ax.set_xticks([])
            ax.margins(x=0.24)

    if command == "cases":
        methods = {
            "full": "Tiny Rec",
            "nonpersonalized": "No interests",
            "shuffled": "Wrong interests",
            "content": "Content only",
            "unconstrained": "No constraints",
            "tfidf": "Keyword match",
            "random": "Random",
        }
        for ax, key, title in [
            (a, "ndcg", "Relevance (NDCG)"),
            (b, "unique_cluster_ratio", "Share of distinct groups"),
        ]:
            panel(
                ax,
                title,
                [
                    (label, report["methods"][name][key]["mean"])
                    for name, label in methods.items()
                ],
            )
        panel(
            axes[2],
            "Group relevance by discovery target",
            [
                (float(k), v["cluster_ndcg"]["mean"])
                for k, v in report["exploration_sweep"].items()
            ],
            True,
        )
    elif command in ("signals", "ratings"):
        panel(
            a,
            "Later log loss · lower is better",
            [(k, v["log_loss"]) for k, v in report.get("models", {}).items()],
        )
        panel(
            b,
            "Loss change without each space",
            [
                (k, v["loss_minus_signals"])
                for k, v in report.get("without_space", {}).items()
            ],
        )
    elif command == "adaptive":
        panel(
            a,
            "Greedy NDCG@5",
            [(k, v) for k, v in report["ndcg"].items() if not k.startswith("feed_")],
        )
        panel(
            b,
            "Sampled feed NDCG@5",
            [
                (kind + " " + k, v["ndcg"]["feed_" + k])
                for kind, v in report["categories"].items()
                for k in ("default", "equal", "weighted")
            ],
        )
    elif command == "graph":
        labels = {
            "hybrid_graph": "Tiny Rec",
            "graph_only": "Graph only",
            "dense_only": "Dense only",
            "one_hop": "One hop",
            "vw_signals": "VW signals",
            "shuffled": "Shuffled labels",
            "random": "Random",
        }
        panel(
            a,
            "NDCG@5 by method",
            [(label, report["methods"][key]["ndcg"]) for key, label in labels.items()],
        )
        panel(
            b,
            "NDCG@5 by multi-hop task",
            [
                (key.replace("_", " ").capitalize(), task["ndcg"])
                for key, task in report["tasks"].items()
            ],
        )
    elif command == "hybrid":
        panel(
            a,
            "NDCG on authored queries",
            [(m, v["ndcg"]["mean"]) for m, v in report["methods"].items()],
        )
        panel(
            b,
            "Exact top K retained by query",
            [
                (str(i + 1), r["metrics"]["candidate_recall"])
                for i, r in enumerate(report["details"]["cascade"])
            ],
        )
    elif command == "bench":
        panel(
            a,
            "Feed latency (ms)",
            [(k, report["recommend"]["ms"][k]) for k in ("p50", "p95", "p99")],
        )
        panel(
            b,
            "Storage per write (bytes)",
            [
                (label, report["storage_bytes"][k])
                for k, label in (
                    ("document", "Document"),
                    ("decision_new_actor", "First feed"),
                    ("event", "Event"),
                )
            ],
        )
    elif command == "train-cost":
        panel(
            a,
            "Training time (s)",
            [(k, report[k]["train_s"]) for k in ("logistic", "vw")],
        )
        panel(
            b,
            "Model size (bytes)",
            [(k, report[k].get("model_bytes")) for k in ("logistic", "vw")],
        )
    else:
        labels = {
            "ndcg": "Relevance",
            "fill": "List fill",
            "cluster_coverage": "Group coverage",
            "unseen": "Unseen share",
            "ild": "Diversity",
        }
        panel(
            a,
            "Average per feed",
            [
                (v, report["requested"].get(k, {}).get("mean"))
                for k, v in labels.items()
            ],
        )
        panel(
            b,
            "Outcome rate by prior interactions",
            sorted(
                (int(k[8:]), v["observed_objective_rate"]["mean"])
                for k, v in report["segments"].items()
                if k.startswith("history_")
            ),
            True,
        )
    fig.savefig(path, dpi=155)
    plt.close(fig)
