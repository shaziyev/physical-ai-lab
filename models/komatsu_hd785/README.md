# Komatsu HD785 models

[`autovla_truck`](autovla_truck/README.md) contains the truck-driving AutoVLA
integration and the combined truck-arrival/excavator-loading demonstrations.

The integration expects `AutoVLA_PDMS_89.ckpt` from the external AutoVLA
experiment referenced by its launcher. That checkpoint is not present in this
public teaching snapshot and was not copied during the repository reorganization.

Runtime truck geometry and articulation helpers are in
[`robots/komatsu_hd785`](../../robots/komatsu_hd785/README.md).
