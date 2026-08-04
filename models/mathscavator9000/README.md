# MathScavator9000 models

The excavator learning pipeline contains three stages:

1. [`teacher_bc_transformer`](teacher_bc_transformer/README.md) trains the
   privileged-state behavior-cloning teacher.
2. [`student_bc_transformer`](student_bc_transformer/README.md) records
   multimodal teacher-labelled data and provides a sensor BC baseline.
3. [`student_vla_pi05`](student_vla_pi05/README.md) trains and evaluates the
   deployable pi0.5 vision-language-action student.

These models control the excavator. The Komatsu truck is part of their loading
environment but is not the policy's action target.
