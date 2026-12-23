# Security Policy

## Security Model

AetherHub is designed as a **local-first control plane**:

1. **Loopback-by-Default**: By default AetherHub binds exclusively to `127.0.0.1:18090` and validates `Host`, `Origin`, and per-session CSRF tokens (`X-Workbench-Token`) on all control-plane write routes.
2. **Mandatory Remote Auth Gate**: When bound to a non-loopback address (e.g. `--host 0.0.0.0` in Docker/VPS) or when `AETHERHUB_ADMIN_TOKEN` is set, all control-plane routes require constant-time verification of the admin token (`X-AetherHub-Admin-Token`, `Authorization: Bearer`, or `HttpOnly` session cookie). Auto-generated tokens are stored under `private/admin-token` with `0600` POSIX permissions.
3. **Credential Isolation**: Platform cookies and tokens are stored only inside `private/` (encrypted via Windows DPAPI on Windows or `0600` user-only files on POSIX), excluded from `.gitignore` and portable builds.
4. **MCP Guardrails**: `aetherhub-mcp` enforces loopback-only control-plane URLs, recursively redacts sensitive keys and token patterns from all responses, and blocks paid GPU allocation (`colab-a100`) unless explicitly permitted.
5. **No CAPTCHA Bypass**: AetherHub never circumvents platform human verification or CAPTCHA gates; when a platform requires verification, AetherHub hands control cleanly to the user.

## Reporting a Vulnerability

If you discover a security vulnerability, **please do not open a public issue**. Instead, report it privately via GitHub Security Advisories or contact the maintainers directly with reproduction details and affected version.
