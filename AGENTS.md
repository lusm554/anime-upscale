# Working agreement

- Read README.md for the media contract. Keep both CLIs consistent.
- Follow [Google Python Style](https://google.github.io/styleguide/pyguide.html).
  Use explicit imports, descriptive names and docstrings for public functions.
- Make [small, focused changes](https://google.github.io/eng-practices/review/developer/small-cls.html).
  Include regression coverage with each behavior change.
- Run `uv run --locked --extra neural python -m unittest -v` and `git diff --check`. Set ANIME_WEIGHTS
  to the local checkpoint path for the neural smoke test.
- Compare decoded frame count, dimensions and audio tracks on short samples.
  Inspect fine lines and textures before replacing comparison frames.
- Keep source video, checkpoints, credentials and machine paths out of Git.

## Итерации агентов

- Markdown и общение — caveman. Кратко. Факты, цифры, следующий ход.
- Исследования — [lab/AGENTS.md](lab/AGENTS.md). События писать по ходу.
- Каждый агент сам коммитит свои файлы по завершении этапа. Передаёт SHA.
