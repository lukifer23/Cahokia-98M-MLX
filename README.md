# Cahokia-98M

Cahokia tests whether a from-scratch 97,536,768-parameter language model can use extra inference compute through a shared pair of transformer blocks. The experiment targets native MLX on an 18 GiB M3 Pro and compares the same weights at one, two, and three recurrent passes.

## Quick start

```sh
uv sync --python 3.12.12
uv run cahokia inspect
uv run cahokia storage --peak-gib 8
uv run python -m unittest discover -s tests
```

Set `CAHOKIA_HOME` to a dedicated local directory outside the checkout. The default is `~/.local/share/cahokia`. The storage command checks a proposed additional peak allocation against a 20 GiB project cap and 15 GiB volume reserve. It performs a dry run.

See the [architecture](docs/architecture.md) and [qualification corpus](docs/data.md) for what has been validated locally.

The campaign plan and initial decisions are in [docs/campaign.md](docs/campaign.md).
