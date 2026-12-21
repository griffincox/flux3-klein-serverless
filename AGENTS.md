# Agent instructions

## Security: never commit secrets, credentials, or personal data

**NEVER add secrets or credentials to this repository.** This includes, but is not limited to:

- Runpod API keys (`RUNPOD_API_KEY`, any `rpa_...` token)
- GitHub tokens or personal access tokens
- Docker registry passwords or auth files
- Hugging Face tokens (`HF_TOKEN`)
- Cloud provider keys (AWS, GCP, Azure, etc.)
- Private keys, certificates, `.env` files, or any credentials file

**Never commit images, source material, or personal information either.** This
repository is public and holds only worker code and generic documentation.
Keep inputs, outputs, prompts, and personal paths outside the repository.

Use placeholders in documentation (for example, `$RUNPOD_API_KEY`) and pass
real credentials through environment variables, local keychains, or CI
secrets. If a credential is ever committed by mistake, stop, report it
immediately, and rotate the credential.
