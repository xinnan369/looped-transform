# LC-047A · BLOCKED

Partial evidence retained.

```text
Traceback (most recent call last):
  File "/mnt/c/Users/xinnan/Documents/ChatGPT/looped transform/artifacts/lc038a-worktree/scripts/archive_lc047a.py", line 128, in archive
    raise RuntimeError("Incomplete run. Inspect exit codes and arm logs.")
RuntimeError: Incomplete run. Inspect exit codes and arm logs.

Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "/mnt/c/Users/xinnan/Documents/ChatGPT/looped transform/artifacts/lc038a-worktree/scripts/run_lc047a.py", line 255, in <module>
    execute(path)
  File "/mnt/c/Users/xinnan/Documents/ChatGPT/looped transform/artifacts/lc038a-worktree/scripts/run_lc047a.py", line 204, in execute
    cohorts[tag],assets=ds.verify(ds.source,f)
                        ^^^^^^^^^^^^^^^^^^^^^^
  File "/mnt/c/Users/xinnan/Documents/ChatGPT/looped transform/artifacts/lc038a-worktree/scripts/eval_lc021a.py", line 35, in verified_official
    need(evidence_ref(source) == frozen["historical_manifest"], "historical official source manifest changed")
                                 ~~~~~~^^^^^^^^^^^^^^^^^^^^^^^
KeyError: 'historical_manifest'
Worker exited with status 1
```
