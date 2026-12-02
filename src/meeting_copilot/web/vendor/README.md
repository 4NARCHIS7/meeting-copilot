# Vendored front-end libraries

No Node.js or build step: these ES modules are served as they are.

| File | Package | Version | Licence | Source |
|---|---|---|---|---|
| preact.mjs | preact | 11.2.0 | MIT (LICENSE-preact) | dist/preact.mjs |
| preact-hooks.mjs | preact | 11.2.0 | MIT | hooks/dist/hooks.mjs |
| htm.mjs | htm | 3.1.1 | Apache-2.0 (LICENSE-htm) | dist/htm.mjs |

Tarballs come from registry.npmjs.org; their sha512 integrity matched the registry metadata
when vendored (2026-12-02).

One local change: `preact-hooks.mjs` imports `"./preact.mjs"` instead of the bare
specifier `"preact"`. Bare specifiers would need an inline import map, which the
Content-Security-Policy (`script-src 'self'`) does not allow.

sha256 of the vendored files:

```
bdcbd9abdf2c77c5c45326eab42191e949222d479d0d5f69467387a77040cb55  preact.mjs
427a330c992595bfd3f6cfe43eb6ba7a238ea1a7fa99c0e4a8f380a30dde473b  preact-hooks.mjs
ab33dd3f38059b9be4d5f5350128eefb2356639c4e0bbe9d9e8b3ba75847e9e4  htm.mjs
```
