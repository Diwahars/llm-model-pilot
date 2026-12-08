# Weekly classifier retraining

The application appends verifier failures to `routing_failures.csv` only when
the original prompt is supplied to `record_routing_failure`. The training script
combines those labeled failures with `labeled_prompts.csv`.

Run manually:

```bash
python classify/classifier.py
```

For weekly scheduling, use Windows Task Scheduler or cron. Example cron entry
(run every Monday at 02:00; adjust the project path and virtualenv):

```cron
0 2 * * 1 cd /path/to/project && .venv/bin/python classify/classifier.py >> retrain.log 2>&1
```

Important: a routing failure is not automatically a new ground-truth complexity
label. This starter labels it with the original predicted tier so it can be
reviewed and used as feedback. For reliable retraining, have a human confirm
the corrected tier or store an independently validated label before training.
