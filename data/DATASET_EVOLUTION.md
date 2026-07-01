# DuckDB NL2SQL Dataset Notes

## Final Dataset

Kept training-data lineage:

```text
data/train
```

Final adapter:

```text
outputs/adapter
```

Fixed external evaluation set:

```text
data/eval/spider_dev_single_table_execution.jsonl
```

## Final Evaluation

```text
result_match: 92/100 = 0.920
ordered_result_match: 82/100 = 0.820
pred_execution_ok: 98/100 = 0.980
```

Full report:

```text
outputs/eval/final_report.txt
```

## Conclusion

This is the final SFT model for this stage. Further improvement should focus on prompt tuning rather than more SFT.
