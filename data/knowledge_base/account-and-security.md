# Account and Security

## Resetting your password
Go to the sign-in page and choose "Forgot password". We email a reset link that is
valid for 60 minutes. If the link expires, simply request a new one. For security we
never send your existing password by email.

## Two-factor authentication (2FA)
Nimbus supports 2FA using an authenticator app (TOTP) or a hardware security key
(FIDO2/WebAuthn). Enable it under Settings → Security → Two-factor authentication.
When you enable 2FA we generate ten one-time backup codes — store them somewhere safe,
because they are the only way to sign in if you lose your device.

## Account recovery
If you lose access to both your 2FA device and your backup codes, recovery requires
verifying ownership of the account email and answering account-history questions. This
manual review takes up to 3 business days. We cannot bypass 2FA instantly, because
doing so would defeat its purpose.

## Sessions and devices
You can see every active session under Settings → Security → Devices and sign out of
any of them remotely. Signing out of a device immediately invalidates its session
token.

## Data encryption
Files are encrypted in transit with TLS 1.3 and at rest with AES-256. Business plans
can additionally enable customer-managed encryption keys (CMEK).

## Deleting your account
Account deletion is permanent. Under Settings → Account → Delete account we schedule
deletion after a 14-day grace period, during which you can cancel. After the grace
period all files and backups are erased and cannot be recovered.
