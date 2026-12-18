# Security notes

This is a learning/portfolio prototype, not a production-hardened application.

- Do not upload confidential production images or proprietary documents.
- Keep secrets in environment variables; never commit `.env` files or API keys.
- The demo API has no authentication. Restrict it to localhost or a trusted network.
- Review and validate uploaded files in any deployment beyond the local demo.
- Human approval is a demonstration workflow state, not an authorization system.
