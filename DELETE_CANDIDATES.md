# Delete Candidates

The following files are candidates for deletion only after the current pipeline has been verified and no dependency remains.

## Safe to delete after verification

- archive/experiments/\* — legacy debugging and scratch files
- archive/notebooks/\* — old exploratory notebooks with no current pipeline dependency
- website/\* — only if the website is no longer required for the current project

## Review before deletion

- Any files in archive/ that still contain unique experimental results or scientific evidence
- Any old models not referenced by current scripts
- Any dataset copies that may serve as reproducibility inputs
