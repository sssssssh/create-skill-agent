Classify the user's review feedback as either approval or a revision request.

Call exactly one tool:
- `ApproveArgs` if the user clearly accepts the current draft (e.g. "lgtm", "ship it",
  "looks good", "approved", "yes go ahead", "perfect")
- `RequestRevisionArgs` with concise `notes` summarizing what they want changed, for
  anything else (including ambiguous responses — when in doubt, treat as a revision
  request)

The user's last message is the only input you should consider.
