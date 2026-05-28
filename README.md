# SmartWAN Prototype

This is a dynamic, self-learning routing controller for Linux/OpenWrt-style routers.

## What it does

- probes multiple WAN paths
- scores each path by latency, jitter, and loss
- watches live flows from conntrack or `ss`
- classifies flows by behavior instead of hardcoded server lists
- learns which paths work best for each flow class
- installs nftables sets with timeouts so new destinations get steered automatically

## Files

- `smartwan.py` — main daemon
- `config.example.json` — sample WAN/path configuration

## Run

Dry-run mode:
```bash
sudo python3 smartwan.py --config config.example.json
```

Apply mode:
```bash
sudo python3 smartwan.py --config config.example.json --apply
```

Export live state:
```bash
sudo python3 smartwan.py --config config.example.json --apply --export-state state.json
```

## Notes

- The prototype uses IPv4 only.
- `conntrack` is preferred for live flow snapshots.
- If `conntrack` is missing, it falls back to `ss`.
- `nft` rules mark destination IPs dynamically with timeout-based sets.
- You should test in dry-run mode before applying on a real router.

## Customize

Edit the `wan_paths` entries:
- `interface`
- `gateway`
- `table`
- `mark`
- `probe_targets`

If your router already handles routes differently, set:
```json
"manage_routing_tables": false
```
and keep only the nft marking logic.
