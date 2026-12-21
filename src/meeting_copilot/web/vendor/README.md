# Vendored front-end libraries and font

No Node.js or build step: these files are served as they are.

| File | Package | Version | Licence | Source |
|---|---|---|---|---|
| preact.mjs | preact | 11.2.0 | MIT (LICENSE-preact) | dist/preact.mjs |
| preact-hooks.mjs | preact | 11.2.0 | MIT | hooks/dist/hooks.mjs |
| htm.mjs | htm | 3.1.1 | Apache-2.0 (LICENSE-htm) | dist/htm.mjs |
| onest-cyrillic.woff2 | @fontsource-variable/onest | 5.3.2 | OFL-1.1 (LICENSE-onest) | files/onest-cyrillic-wght-normal.woff2 |
| onest-latin.woff2 | @fontsource-variable/onest | 5.3.2 | OFL-1.1 | files/onest-latin-wght-normal.woff2 |

Tarballs come from registry.npmjs.org; their sha512 integrity matched the registry metadata
when vendored (Preact and htm 2026-12-02, Onest 2026-12-21).

One local change: `preact-hooks.mjs` imports `"./preact.mjs"` instead of the bare
specifier `"preact"`. Bare specifiers would need an inline import map, which the
Content-Security-Policy (`script-src 'self'`) does not allow.

sha256 of the vendored files:

```
bdcbd9abdf2c77c5c45326eab42191e949222d479d0d5f69467387a77040cb55  preact.mjs
427a330c992595bfd3f6cfe43eb6ba7a238ea1a7fa99c0e4a8f380a30dde473b  preact-hooks.mjs
ab33dd3f38059b9be4d5f5350128eefb2356639c4e0bbe9d9e8b3ba75847e9e4  htm.mjs
68e5e01d6265bd68967746d4f5a9d18d0e6cbb5d15583c7082d6384ab1229b27  onest-cyrillic.woff2
052df74533250c2e0ca0c4bdd32de594e107d99c1648e63820ef9c6142067828  onest-latin.woff2
```
