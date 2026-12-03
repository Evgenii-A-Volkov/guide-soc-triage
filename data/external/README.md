# External files

- `epita_org_groups.csv`: the organization groups of EpiTA (Yang, Luo, Tan, "EpiTA: Episodic Adaptation for
  Few-Label Security Incident Triage in Newly Onboarded Organizations", Zenodo 24560767, 2026;
  https://github.com/yangguizheng/EpiTA, file `org_groups.csv`, MIT License). Columns OrgId, group (locked /
  development_step1 / development_random), graded_incidents. Used by `src/few_labels.py epita` to evaluate on
  their 313 locked organizations; the graded-incident counts are checked against ours for all 1,237 listed orgs.
