# Prepared diagnostic evidence bootstrap

## Scope

`prepared_diagnostic_evidence.py` defines an isolated, synthetic evidence
bootstrap. It is intentionally not connected to the production launcher,
worker, JobManager, API, WPF, supervisor launch path, or any process factory.

## Guarantees established in source

- The public path derivation accepts only a 32-character lowercase
  hexadecimal attempt identifier.
- The evidence root and fixed filenames are not caller parameters.
- A bootstrap requires an immutable job, launch-intent, ownership-token, and
  execution-specification identity.
- Request identity and all canonical paths are validated before filesystem
  acquisition.
- Linux acquisition uses exclusive directory creation, `dir_fd` operations,
  `O_NOFOLLOW`, `O_CREAT | O_EXCL`, regular-file/owner/mode checks, `fsync`
  of written files, and `fsync` of the opened attempt directory.
- Bootstrap verifies the request through its retained descriptor and creates
  the generation-0 `status.json` claim exclusively before returning the
  active ownership session.
- A retained `AttemptOwnershipSession` owns the opened directory, request,
  and status descriptors. The supervisor consumes the request from that
  session and uses it for every status publication.
- The initial ownership status is generation 0. The supervisor's first event
  becomes generation 1 and subsequent generations are replaced atomically
  through the same session.
- Failures never silently reuse or recursively remove an existing attempt.
  Partially created evidence is retained for reconciliation.

## Linux and Windows/WSL boundary

The descriptor-relative backend is POSIX-specific and fails closed on
non-POSIX hosts. The Windows adapter must not attempt to emulate Linux
ownership with UNC pathname operations. A future WSL integration must invoke
or perform the Linux-side bootstrap before supervisor launch and consume the
persisted `attempt_id` plus immutable launch-intent identity.

## Ownership acknowledgement protocol

The retained ownership session returns an acknowledgement containing:

- attempt, job, launch-intent, ownership-token, and execution-spec identity;
- request hash and size;
- request and directory device/inode identities;
- a session identifier bound to those identities; and
- the state `active`.

A future adapter launch plan must require that acknowledgement and must
reject missing, stale, malformed, or mismatched acknowledgements before any
factory invocation. The supervisor receives the claimed request through its
ownership session, not through an arbitrary pathname reopen. Every status
and protocol event carries the execution-spec and request/session ownership
fields.

## Remaining limitations

- Source-level operations do not prove behaviour under a hostile same-user
  local process for every filesystem and WSL release.
- The bootstrap retains the open-directory inode for each operation, but a
  hostile same-user process can still race after the final binding check.
- No process-containment, cancellation, or cleanup protocol is implemented.
- Existing Task 54 one-attempt-per-job policy remains the replay backstop.
- The primitive is not a production claim, durability proof across power
  loss, or guarantee for all WSL-mounted filesystem semantics.
