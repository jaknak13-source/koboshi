# Security

## Reporting a vulnerability

Use "Report a vulnerability" on the Security tab of this repository. Please do not open a public issue.

## What koboshi protects

- It listens on 127.0.0.1 by default and refuses any other address without an API key of at least 16
  characters.
- Without a key it answers only requests that are addressed to localhost and do not come from a web page
  of another site. This stops pages in your browser from using your model, DNS rebinding included. Web
  interfaces served from localhost work. One served from another host needs a key.
- With a key, every path except `/health` and `/ready` needs it, `GET` requests included. `OPTIONS`
  requests pass without one, because browsers send them without it before the real request.
- The key comes from a file with mode 600 or from `KOBOSHI_API_KEY`. It never appears on a command
  line, in the launchd file or in the log, and the variable is not passed to the engine.
- The log has one line per request with method, path, status and time. Prompts and answers are not
  logged by koboshi. The engine's own output goes to the same log, so check what your engine prints.
- The response cache is off by default. When on, files are readable by your user only and not encrypted.

## What it does not do

- No TLS. Use a VPN or a TLS proxy when the network is not yours.
- One key for all clients, no rate limits, no user accounts.
- The engine listens on its own port. Leave it on 127.0.0.1: whoever reaches that port directly
  bypasses the key.
- With a key, the client's `Authorization` header is passed on to the engine.
