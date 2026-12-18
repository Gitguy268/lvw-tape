# Contributing

Thanks for helping with lvw-tape.

By taking part you agree to the [Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately: see [SECURITY.md](SECURITY.md).

## Making a change

1. Fork the repository and create a branch from `main`.
2. Get the data and train with the stages in `run.sh` (see "Train it" in the README).
3. If you change `tape/model.py`, change `js/tape-gru.js` the same way. `bash run.sh export` reports every format against PyTorch, and `node js/check.mjs exports/gru32` checks the browser version.
4. Don't change the held-out test blocks or the ESR measure to make a number go up.
5. Open a pull request with the template filled in.
