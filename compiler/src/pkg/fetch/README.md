# `compiler/src/pkg/fetch/`

## Purpose

fetch holds the tests of `pkg/fetch.rs`, the download layer of the package manager. They cover its pure helpers, the digest and the platform tags, and make no network request.

## Dependencies

- `pkg/fetch.rs`: the module under test, which declares it as `mod tests`.

## Files

- `tests.rs`: checks `sha256_hex` against known digests and its lowercase 64-character form, that `platform_tag` returns only a tag in `SUPPORTED_PLATFORMS` and that the list has no duplicate, and that `expand_platform` replaces every `{platform}` in a URL and leaves a URL without one unchanged.

## Build and test

```sh
cargo test pkg::
```

## Who uses it

- `cargo test`, and so the Test steps of `.github/workflows/ci.yml`, on Linux and macOS.
