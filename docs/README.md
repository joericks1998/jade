# `docs/`

## Purpose

docs is the Docusaurus site published at jadelang.org, the documentation for people who use Jade: install steps, the language reference, the standard library, dovata and the changelog. It also serves the compiler's installer, `static/install.sh`, which `curl -fsSL https://jadelang.org/install.sh | sh` fetches and which is the only copy of it. Nothing in the Rust tree reads the site, but its pages describe the language, so a change to the language or the toolchain updates the matching page in the same pull request.

## Dependencies

- Node 18 or newer and `npm`: the build, with the packages pinned in `package-lock.json`.
- Docusaurus 3 (`@docusaurus/core`, `@docusaurus/preset-classic`) and React 18: the site generator and its theme.
- `dovata/install.sh`: copied into the built site as `/dovata/install.sh` by the deploy workflow.

## Files

- `docs/`: the pages, one Markdown file per topic: `index`, `quickstart`, `cli`, `variables`, `types`, `expressions`, `operators`, `control-flow`, `functions`, `structs`, `exceptions`, `async`, `imports`, `llm`, `dovata`, `packages`, `stdlib` and `changelog`. Shipped work in the changelog goes under a `## vX.Y.Z` heading.
- `docusaurus.config.js`: the site's configuration, navbar and footer.
- `sidebars.js`: the order of the pages in the navigation.
- `plugins/llms-txt.js`: writes `/llms.txt` on `npm run build`, every page as raw Markdown in sidebar order.
- `src/css/custom.css`: the theme overrides.
- `static/`: served unchanged: `CNAME` for the custom domain, `install.sh`, and `extras/logo.png`.
- `babel.config.js`: the Babel preset Docusaurus builds with.
- `package.json`, `package-lock.json`: the npm scripts and the pinned packages.
- `.gitignore`: keeps out `node_modules/` and the generated `build/` and `.docusaurus/`.

## Build and test

```sh
cd docs
npm ci
npm start        # dev server with hot reload
npm run build    # what CI publishes
npm run serve    # preview the built site
```

## Who uses it

- `.github/workflows/deploy-docs.yml`: builds the site with `npm run build` and publishes `build/` to GitHub Pages when `docs/` or `dovata/install.sh` changes on `main`; it is the only workflow that publishes to Pages.
- Users installing `jade`: run `static/install.sh` from jadelang.org, which downloads the latest release from GitHub.
