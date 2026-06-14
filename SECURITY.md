# Security Policy

## Supported Versions
| Version | Supported |
|---------|-----------|
| 2.0.x | ✅ Active |
| 1.x.x | ⚠️ Security fixes only |

## Reporting Vulnerabilities
Email: security@objectdetector.example.com

Include: description, reproduction steps, potential impact.
Response within 48 hours, patches within 7 days for critical issues.

## Security Features
- JWT RS256 tokens (60min access / 7d refresh)
- RBAC with least-privilege
- Pydantic v2 input validation
- Rate limiting: 200 req/min/IP (Redis sliding window)
- Trivy container scanning in CI/CD
- Bandit static analysis
- Secrets via environment variables / Vault
