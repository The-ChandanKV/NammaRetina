-- After importing explicit IDs, advance only lagging counters. Never rewind.
begin;
lock table public.patients, public.reports, public.progression in share row exclusive mode;

select setval('public.patients_patient_id_seq', max(patient_id))
from public.patients
having max(patient_id) >= (select last_value from public.patients_patient_id_seq);

select setval('public.reports_report_id_seq', max(report_id))
from public.reports
having max(report_id) >= (select last_value from public.reports_report_id_seq);

select setval('public.progression_progression_id_seq', max(progression_id))
from public.progression
having max(progression_id) >= (select last_value from public.progression_progression_id_seq);
commit;
