# Website documentation

- The user documentation lives in `website/docs`, the blog in `website/blog`
- Translated documentation lives in
  `website/i18n/<lang>/docusaurus-plugin-content-docs/current/`, one directory
  per language under `website/i18n` (list them with `ls website/i18n`). UI
  strings of the website itself are in `website/i18n/<lang>/code.json`
- When a change adds, removes, or alters user-facing behavior, update the
  relevant page in `website/docs` and the matching page in every translated
  directory. Purely internal changes, refactors, and error-handling details do
  not need documentation
- When a change alters UI that the docs show, regenerate the affected
  screenshots: pick the matching target from the `TARGETS` registry in
  `scripts/screenshot/cli.py` and run `pixi run screenshot <target>`; the
  images are written to `website/static/screenshots`
- `pixi run screenshot website:hero` composites the standard main-window
  scene into the laptop screen of the hero photo and writes
  `website/static/images/hero.webp`. The photo in
  `website/static/images/hero.png` is only read, never modified; the screen
  corners in the photo are kept in `scripts/screenshot/website_hero.py`
- Run `pixi run site-format` after editing website markdown so Prettier
  formatting stays consistent
