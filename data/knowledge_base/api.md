# Developer API

## Authentication
The Nimbus API uses OAuth 2.0. Create an app under Settings → Developer to get a client
ID and secret, then exchange them for an access token. Access tokens are valid for one
hour; use the refresh token to obtain a new one without user interaction.

## Base URL and versioning
All endpoints live under `https://api.nimbus.example/v1`. We version the API in the
URL path. We give at least 12 months notice before retiring a version.

## Rate limits
The API allows 5,000 requests per hour per access token on Pro and 20,000 per hour on
Business. If you exceed the limit you receive an HTTP 429 response with a
`Retry-After` header telling you how many seconds to wait.

## Uploading files
Files under 150 MB can be sent with a single `POST /files`. Larger files must use the
chunked upload flow: start a session with `POST /uploads`, send parts with
`PUT /uploads/{id}/parts`, then `POST /uploads/{id}/complete`.

## Webhooks
Register a webhook under Settings → Developer → Webhooks to receive events such as
`file.created`, `file.deleted`, and `share.created`. Each webhook delivery is signed
with an HMAC-SHA256 signature in the `X-Nimbus-Signature` header so you can verify it
came from Nimbus.

## SDKs
Official SDKs are available for Python, JavaScript/TypeScript, and Go. They handle
token refresh, retries with exponential backoff, and chunked uploads for you.
