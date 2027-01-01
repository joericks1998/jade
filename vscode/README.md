# Jade for VS Code

Syntax highlighting for the [Jade programming language](https://jadelang.org), in `.jde` files.

The extension highlights types on file constants, class fields, function parameters and return values. It recognizes qualified names such as `shapes::Point` and `shapes.Point`, hexadecimal integers, `pub`, `pipe fn` and `decorator fn`. It also highlights methods, strings, interpolated expressions and prompt operators.

VS Code marks `const` inside a class or function in red. Use `let` for local bindings and declare a typed class field as `pub size: int`. Removed syntax such as `@public` appears in red with a line through the text.

The extension also supports comment toggling, bracket matching and auto-closing pairs.

Install it from the Visual Studio Marketplace by searching for *Jade Language*, or with:

```sh
code --install-extension joericks.jadelang-extension
```

## Working on the extension

This directory is the extension's source. It moved here from `joericks1998/jadelang-extension` at 1.1.2, with its history, so it lives beside the compiler whose syntax it colors. It is not a Cargo crate and is not in the workspace; it has its own version, in `package.json`, and its own releases.

What each file does:

- `package.json` is the extension's manifest. It names the `jadelang` language, ties `.jde` files to it, points at the grammar, and holds the default color for each scope the grammar gives, under `configurationDefaults`.
- `syntaxes/jade.tmLanguage.json` is the TextMate grammar: the rules that split a line into scopes, such as `keyword.other.prompt.jade`.
- `language-configuration.json` sets comments, brackets and auto-closing pairs.
- `assets/Vector.svg` is the file icon for `.jde` files.
- `docs/jade-syntax-spec.md` maps Jade syntax to TextMate scopes.
- `examples/demo.jde` imports `Point` from `examples/shapes.jde` and demonstrates the grammar. Check the sample with `jade check vscode/examples/demo.jde` from the repository root.
- `test/` checks the grammar with vscode-textmate, the engine VS Code uses. `cases.js` holds examples and expected scopes, and `grammar.js` runs them and then tokenizes every `.jde` file in `examples/`, `compiler/src/` and `vscode/examples/`, failing on valid code marked as an error or a keyword left uncolored. It has its own `package.json`, so the extension itself has no dependencies.
- `.vscodeignore` lists what the `.vsix` leaves out: the files above that are for working on the extension, not for running it.
- `.vscode/launch.json` runs the extension in a new VS Code window. Open this directory, `vscode/`, as the workspace folder and press F5.

To try a change, open `vscode/` in VS Code, press F5, and open `examples/demo.jde` in the window that starts. *Developer: Inspect Editor Tokens and Scopes* shows the scope under the cursor. To test it:

```sh
cd vscode/test
npm ci
npm test                        # every case, then the .jde files in examples/, compiler/src/ and vscode/examples/
node grammar.js show file.jde   # each token in a file and its scopes
```

When the language gains or loses syntax, change the grammar, add a case to `test/cases.js`, and update `docs/jade-syntax-spec.md` and `examples/demo.jde` in the same change.

## Releasing

The extension releases from its own version, the same way the compiler and dovata do:

1. Work on a branch named for the new version, such as `vscode-1.1.4`.
2. Bump `version` in `package.json`, and add a `## vscode v1.1.4` heading to `docs/docs/changelog.md`.
3. Merge to `main`. `.github/workflows/vscode-ci.yml` packages the extension, and if the tag `vscode-v1.1.4` does not exist, it pushes the tag and starts `vscode-release.yml`, which publishes to the Marketplace and attaches the `.vsix` to a GitHub release.

Publishing needs the `VSCE_PAT` secret, a Marketplace token for the `joericks` publisher. `.github/workflows/README.md` explains both workflows.
