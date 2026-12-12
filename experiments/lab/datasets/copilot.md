# Copilot six-transition CPU replay

The [Microsoft Azure GitHub Copilot Coding Agent Traces 2026](https://github.com/Azure/AzurePublicDataset/blob/master/GitHubCopilotCodingAgentDataset2026.md) are by Banruo Liu, Haoran Qiu, Íñigo Goiri, Rodrigo Fonseca, Ricardo Bianchini and Esha Choukse, under [CC BY](https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE). This project transforms the June 5–7 UTC partitions of the [public release](https://github.com/Azure/AzurePublicDataset/releases/tag/ghcp-coding-agent-2026) into simulation inputs. The three dates include a weekday and a weekend. The [manifest](copilot.manifest.json) records the SHA-256 of each archive and the derived pack.

All 69,666 input session IDs are distinct. Of 11,398 qualifying sessions, 3,072 enter the pack. Each contributes its first qualifying run in source order, with six consecutive transitions inside one turn. Sessions are sorted by SHA-256 of the seed, a slash and the source ID. The first 3,072 hashes go round-robin to cal, test1 and test2, 1,024 each. The pack retains the hashes and numerical records only. Developer and resource-pool separation are unknown. Aligning these sessions in a simulation constructs a concurrency scenario. For observed wall-clock overlap, see [M1](../../redesign/m1/README.md).

## What the fields measure

Following the [trace loader](https://github.com/Azure/AzurePublicDataset/blob/master/analysis/GitHubCopilotCodingAgents/trace_loader.py), each timestamp starts an event. Add duration rounded to microseconds to obtain its end. Ignore empty tool batches. Require positive intervals and strictly increasing model starts in the turn. Between adjacent model starts, including the first start and excluding the second, require one successful nonempty batch with request ID matching the earlier model call's message ID. Both calls must succeed and use the same model. The next initiator must be the agent. The ID may recur within a turn, so the timestamp window matters.

- **gap_us** measures the earlier model's end to the next one's start. Both this gap and the tool duration must be positive and at most 60 seconds. Longer values break the sequence. The gap can contain overhead or pauses. It cannot establish the actual tool execution or KV transfer window.
- **n_pages** projects 90% of the previous prompt into whole 64-token pages, rounded down. The 10% margin accommodates modest differences in reported prefix length. Eligibility requires the next call to report at least that many cached tokens and no more than its prompt. This retrospective filter favors cacheable sequences. The page estimate uses only the previous prompt. Token identity, actual KV residency and private ownership remain unknown.
- **use_us** is the duration of the next model call. **u_hat_us** uses only calibration medians grouped by projected pages (up to 96, 97–192 and above 192) with the pooled calibration median for empty groups. The 8,796 µs/page transfer cost is a simulation assumption. The source contains no corresponding hardware measurement.

### Selection sensitivity

Counts below require six consecutive matches in a single turn. All modes impose the batch duration limit. The idle modes alone impose a positive model gap of at most 60 seconds. The containment modes require the whole batch to fit between model end and the next model start. These diagnostics explain the choice of a model-gap workload.

| Timing requirement | All whole previous prompt pages | 90% projection |
| --- | ---: | ---: |
| Batch start between model starts | 2,037 | 30,286 |
| Positive model gap up to 60 s | 202 | 11,398 |
| Fully contained batch | 1 | 18 |

Only 583 of 18,432 selected transitions had fully contained batches. In 15,267 the batch began before the earlier model ended. In 2,982 it ended after the next model started. These last two counts overlap. The simulation therefore tests recovery during observed model gaps, with a tool batch associated by start time and ID.

### Frozen distributions

Each cell gives P05 / P50 / P95 over 6,144 transitions using the empirical inverse CDF. Durations are in seconds.

| Split | Pages | Model gap | Next call |
| --- | ---: | ---: | ---: |
| cal | 161 / 575 / 2,121 | 0.129 / 1.692 / 21.351 | 1.807 / 3.882 / 12.215 |
| test1 | 161 / 575 / 2,254 | 0.124 / 1.714 / 20.786 | 1.765 / 3.850 / 11.172 |
| test2 | 168 / 603 / 2,104 | 0.147 / 1.869 / 21.120 | 1.938 / 3.921 / 11.675 |

## Reproduce

From the repository root, use the M1 Python environment. The first command populates the external cache for all seven days if needed. The adapter reads only June 5–7. Use --check to compare the source-derived data with the existing pack without rewriting it. The unit tests need only the frozen files.

```sh
python -B experiments/redesign/m1/fetch.py
python -B experiments/lab/datasets/copilot.py --workers 3
python -B experiments/lab/datasets/copilot.py --check
python -B experiments/lab/datasets/test_copilot.py
```
