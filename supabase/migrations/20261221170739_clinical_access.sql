-- Existing data belongs to one organization. Doctors require explicit reapproval.
create table public.organizations (
    org_id bigint generated always as identity primary key,
    name text not null
);
insert into public.organizations(name) values ('NammaRetina');

alter table public.user_roles
    add column org_id bigint not null default 1 references public.organizations,
    add column active boolean not null default true,
    add column session_version bigint not null default 1,
    add unique (org_id, user_id);
update public.user_roles set active = false where role is distinct from 'admin';
alter table public.user_roles alter column org_id drop default;

alter table public.patients
    add column org_id bigint not null default 1 references public.organizations,
    add column assigned_doctor_id uuid,
    add foreign key (org_id, assigned_doctor_id) references public.user_roles(org_id,user_id),
    add unique (org_id, patient_id);
alter table public.patients alter column org_id drop default;
create index patient_assignment on public.patients(org_id, assigned_doctor_id, patient_id desc);

alter table public.reports add column org_id bigint not null default 1,
    add foreign key (org_id, patient_id) references public.patients(org_id,patient_id);
alter table public.reports alter column org_id drop default, add unique (org_id, report_id);
create index report_history on public.reports(org_id, patient_id, date desc, report_id desc);
alter table public.progression add column org_id bigint not null default 1,
    add foreign key (org_id, patient_id) references public.patients(org_id,patient_id);
alter table public.progression alter column org_id drop default, add unique (org_id, progression_id);

create table public.audit_events (
    event_id bigint generated always as identity primary key,
    occurred_at timestamptz not null default now(),
    org_id bigint references public.organizations,
    user_id uuid,
    action text not null,
    patient_id bigint,
    report_id bigint,
    subject_id uuid,
    record_ids bigint[],
    ip inet,
    user_agent text
);
create index audit_recent on public.audit_events(org_id,event_id desc);

-- The Flask server uses service_role. Browser roles have no direct clinical access.
alter table public.organizations enable row level security;
alter table public.audit_events enable row level security;
alter table public.user_roles enable row level security;
alter table public.patients enable row level security;
alter table public.reports enable row level security;
alter table public.progression enable row level security;
revoke all on public.organizations, public.audit_events, public.user_roles,
    public.patients, public.reports, public.progression from public, anon, authenticated;
revoke all on public.audit_events from service_role;
grant select, insert on public.audit_events to service_role;
grant usage on sequence public.audit_events_event_id_seq to service_role;

create view public.visible_patients with (security_invoker = true) as
select u.user_id as viewer_id, p.*
from public.user_roles u join public.patients p using (org_id)
where u.active and (u.role = 'admin' or
    (u.role = 'doctor' and p.assigned_doctor_id = u.user_id));

create view public.visible_reports with (security_invoker = true) as
select p.viewer_id, r.*
from public.visible_patients p join public.reports r using (org_id, patient_id);

revoke all on public.visible_patients, public.visible_reports from public, anon, authenticated;
grant select on public.visible_patients, public.visible_reports to service_role;

create function public.invalidate_sessions() returns trigger language plpgsql
set search_path = '' as $$
begin
    new.session_version := old.session_version + 1;
    return new;
end $$;
revoke execute on function public.invalidate_sessions() from public, anon, authenticated;
create trigger invalidate_membership_sessions before update of active, role, org_id
on public.user_roles for each row execute function public.invalidate_sessions();
