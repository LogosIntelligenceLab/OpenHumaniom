# Humaniom deployment

- **ACone and UR-Sharpa** — [Start a policy server](../doc/real_world/deployment.md#start-a-policy-server), [replay a recorded sample](../doc/real_world/deployment.md#replay-one-observation) or [integrate a client](../doc/real_world/deployment.md#connect-your-own-client). The public package has no dual-arm hardware drivers or command loop.
- **Unitree G1** — [Build and deploy the workstation and board packages](../doc/real_world/unitree_g1.md). Review the [verification and rollback procedure](../doc/real_world/unitree_g1.md#verify-the-release) before enabling hardware.

Inspect the commands without opening a device or loading model weights.

```bash
python -m deployment --help
python -m deployment g1 --help
```
