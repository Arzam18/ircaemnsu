# Security Policy

## Supported Versions

Only the latest release of **ircaemnsu** receives bug fixes and security updates.

| Version | Supported          |
| ------- | ------------------ |
| 0.11.x  | :white_check_mark: |
| < 0.11  | :x:                |

## Reporting a Vulnerability

If you discover a security vulnerability, build integrity issue, or critical crash (e.g., memory safety or UCI input parsing bug), please report it privately instead of opening a public issue:

1. Go to the **Security** tab of this repository.
2. Select **Advisories** → **Report a vulnerability** (GitHub Private Vulnerability Reporting).
3. Include a clear description of the issue, steps to reproduce (or the FEN/UCI input sequence), and the version/binary used.

You can expect an initial acknowledgment within a few days. Once confirmed, a fix will be prepared and published in a new release.

## Scope & Privacy

**ircaemnsu** is a standalone, offline UCI chess engine written in Rust. It does not connect to the internet, collect user data, or transmit telemetry. Official pre-compiled binaries are published exclusively on the [GitHub Releases](https://github.com/GeOfRi0/ircaemnsu/releases) page.
